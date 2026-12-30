// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! An in-memory [`StorageProvider`] whose faults come from a seed.
//!
//! [`FaultStorage`](super::fault_storage::FaultStorage) fails the calls a test arms by hand. A
//! simulated store instead decides every call's outcome itself, from a generator seeded with one
//! number, so a test runs a workload under many seeds and each seed is a different mix of faults.
//! The faults are [`FaultKind`]'s, the answers a real object store gives that the commit,
//! compaction and sweep paths must survive:
//!
//! - **Transient:** the call did nothing and says so.
//! - **Precondition:** a conditional write fails its precondition though its token was current, as
//!   when a peer committed in between.
//! - **Response lost:** the call lands, and the caller gets what issuing it again returns.
//! - **Landed, then failed:** the call lands, and the caller gets a transient failure.
//! - **Dropped create:** a create of a key the store already holds comes back as a dropped
//!   connection instead of a refused precondition.
//! - **Permission denied** and **not found**, as the store answers them.
//!
//! Which faults a call can draw is the [`SimFaults`] menu; how often any fault fires is its rate.
//! [`SimStore::set_faults`] changes them, so a test can build its table before the faults start
//! and check it once they stop.
//! Every call is recorded with the fault it drew ([`SimStore::history`]), which is what a check
//! reads to tell an operation that failed because the store failed it from one that should have
//! succeeded.
//!
//! A store from [`SimStore::new`] answers calls in the order they arrive, so the seed decides the
//! faults but not how concurrent callers interleave. One from [`SimStore::scheduled`] also decides
//! the interleaving of its actors ([`SimStore::actor`]): a call waits until every unfinished actor
//! is waiting on all the calls it has made, then the seed picks the actor whose call goes next.
//! Now and then it stalls an actor about to make a conditional write instead, as a process paused
//! just before it commits would be. Between calls the actors run on their own threads, untouched.
//! A call counts from the moment the store's method is called, so when one operation makes several
//! at once the driver waits for all of them and lets them through in the order made.
//!
//! Three kinds of call are made in an order no seed decides, so a seed can replay differently where
//! they occur:
//! - calls an operation makes after some other wait inside a fan-out, such as a task the engine
//!   spawns per call (a table's term-index uploads) or a CPU wave, which are made in the threads'
//!   order;
//! - a second attempt the engine sends once a call has been out for a while, since time a call
//!   spends waiting for its turn counts toward that;
//! - a call an actor makes once one of several it has in flight finishes, such as a buffered
//!   stream pulling its next upload: the actor reads as parked until its task polls again, and the
//!   driver may pick before then ([`ActorTurns::parked`]).
//!
//! An actor parks only at the store. One that waits on anything else first, such as a call it
//! made and has not awaited, or a lock or a load another actor holds across a store call, never
//! parks, and after [`HANG`] the run is reported hung rather than left to hang.

use std::{
    collections::BTreeMap,
    error::Error as StdError,
    fmt::{Debug, Formatter, Result as FmtResult},
    future::Future,
    mem,
    ops::Range,
    pin::Pin,
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime},
};

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use object_store::{
    Error as ObjectStoreError, MultipartUpload, PutPayload, PutResult, Result as ObjectStoreResult,
    UploadPart,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use tokio::sync::oneshot;

use crate::{
    storage::{ObjectMeta, StorageError, StorageProvider},
    test_helpers::fault_storage::{FaultKind, guard},
};

/// How long the scheduler waits, with calls waiting and no actor making, finishing or queuing a
/// call, before it calls the run hung: it stops scheduling, lets every call through, and
/// [`SimStore::hung`] says so. Well above the writers' longest backoff.
const HANG: Duration = Duration::from_secs(30);

/// The chance that an actor picked to make a conditional write stalls instead: it is passed over
/// for the next [`STALL_PICKS`] picks while another actor has a call waiting, as a process paused
/// just before it commits would be. Without stalls, a writer held between writing its manifest
/// list and swapping the pointer for long enough for its peers to make several calls is too rare
/// for a few seeds to reach.
const STALL_CHANCE: f64 = 0.1;

/// Picks a stalled actor is passed over for.
const STALL_PICKS: usize = 20;

/// Mixed into the seed for the scheduler's generator, so the order it picks and the faults the
/// store draws come from separate streams.
const SCHEDULE_SALT: u64 = 0x5eed_5eed;

/// Name the multipart errors carry, as `object_store` asks of a store.
const STORE_NAME: &str = "simulated";

/// What completing an upload that already landed answers.
const UPLOAD_COMPLETED: &str = "upload already completed";

/// A store call, as the fault menu and the history name it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimOp {
    Head,
    Get,
    GetRange,
    PutAtomic,
    PutOverwrite,
    PutIfMatch,
    /// The completion of a multipart upload, which writes the object.
    PutMultipart,
    Delete,
    List,
}

impl SimOp {
    /// Whether the call writes or deletes, so that it can land before it fails.
    fn writes(self) -> bool {
        matches!(
            self,
            Self::PutAtomic
                | Self::PutOverwrite
                | Self::PutIfMatch
                | Self::PutMultipart
                | Self::Delete
        )
    }
}

/// Whether `fault` can be drawn for `op` on a key the store `holds`:
/// - [`FaultKind::Precondition`] only on a conditional write of a key the store holds, whose token
///   was current, so it models a peer that committed in between (a create-only write of a missing
///   key has no peer to lose to);
/// - [`FaultKind::ResponseLost`] on any write but a create, because the providers settle a create
///   that meets its own object as created;
/// - [`FaultKind::LandedThenFailed`] on any write;
/// - [`FaultKind::DroppedCreate`] only on a create of a key the store holds;
/// - [`FaultKind::NotFound`] only on a read, whether or not the object is there;
/// - the rest on any call.
fn applies(fault: FaultKind, op: SimOp, holds: bool) -> bool {
    match fault {
        FaultKind::Transient | FaultKind::PermissionDenied => true,
        FaultKind::Precondition => op == SimOp::PutIfMatch && holds,
        FaultKind::ResponseLost => op.writes() && op != SimOp::PutAtomic,
        FaultKind::LandedThenFailed => op.writes(),
        FaultKind::DroppedCreate => op == SimOp::PutAtomic && holds,
        FaultKind::NotFound => matches!(op, SimOp::Head | SimOp::Get | SimOp::GetRange),
    }
}

/// Which faults a call can draw, and how often a call draws one.
#[derive(Debug, Clone)]
pub struct SimFaults {
    /// The chance, from 0 to 1, that a call draws a fault, when any applies to it.
    pub rate: f64,
    /// The faults to draw from. A call draws one of those that apply to it, each as likely.
    pub menu: Vec<FaultKind>,
}

impl SimFaults {
    /// No faults: the store answers every call plainly.
    pub fn none() -> Self {
        Self {
            rate: 0.0,
            menu: Vec::new(),
        }
    }

    /// The faults that leave the store's contents as a real store would, at `rate`: every one but
    /// [`FaultKind::PermissionDenied`] and [`FaultKind::NotFound`], which fail an operation without
    /// testing how it recovers.
    pub fn protocol(rate: f64) -> Self {
        Self {
            rate,
            menu: vec![
                FaultKind::Transient,
                FaultKind::Precondition,
                FaultKind::ResponseLost,
                FaultKind::LandedThenFailed,
                FaultKind::DroppedCreate,
            ],
        }
    }
}

/// One call as the store answered it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimCall {
    pub op: SimOp,
    pub uri: String,
    /// The actor that made the call ([`SimStore::actor`]); none for a call on the store itself.
    pub actor: Option<usize>,
    /// The fault the call drew, if any.
    pub fault: Option<FaultKind>,
}

/// A stored object.
#[derive(Debug, Clone)]
struct Object {
    bytes: Bytes,
    etag: String,
    last_modified: SystemTime,
}

impl Object {
    fn meta(&self) -> ObjectMeta {
        ObjectMeta {
            size: self.bytes.len() as u64,
            etag: Some(self.etag.clone()),
            last_modified: self.last_modified,
        }
    }
}

/// The store's contents and everything its seed decides.
struct State {
    objects: BTreeMap<String, Object>,
    /// The last version handed out; each write's etag is the next one.
    version: u64,
    rng: StdRng,
    faults: SimFaults,
    history: Vec<SimCall>,
}

impl State {
    /// Store `bytes` at `uri` as a new version, and return its etag.
    fn write(&mut self, uri: &str, bytes: Bytes) -> String {
        self.version += 1;
        let etag = format!("v{}", self.version);
        self.objects.insert(
            uri.to_owned(),
            Object {
                bytes,
                etag: etag.clone(),
                last_modified: SystemTime::now(),
            },
        );
        etag
    }

    /// Draw the fault, if any, for a call of `op` on `uri`, and record the call.
    fn draw(&mut self, op: SimOp, uri: &str, actor: Option<usize>) -> Option<FaultKind> {
        let holds = self.objects.contains_key(uri);
        let open: Vec<FaultKind> = self
            .faults
            .menu
            .iter()
            .copied()
            .filter(|&fault| applies(fault, op, holds))
            .collect();
        let fault = (!open.is_empty() && self.rng.random_bool(self.faults.rate))
            .then(|| open[self.rng.random_range(0..open.len())]);
        self.record(op, uri, actor, fault);
        fault
    }

    /// Record a call of `op` on `uri` that met `fault`.
    fn record(&mut self, op: SimOp, uri: &str, actor: Option<usize>, fault: Option<FaultKind>) {
        self.history.push(SimCall {
            op,
            uri: uri.to_owned(),
            actor,
            fault,
        });
    }

    /// Record that the call just drawn met no fault after all: its precondition refused it before
    /// the fault could act, so the history shows only faults that changed an answer.
    fn refused_first(&mut self) {
        if let Some(call) = self.history.last_mut() {
            call.fault = None;
        }
    }
}

/// What a store call answers with, boxed as the trait's methods return it.
type Answer<'f, T> = Pin<Box<dyn Future<Output = Result<T, StorageError>> + Send + 'f>>;

/// One actor's place in the schedule.
#[derive(Default)]
struct ActorTurns {
    /// Set when the actor's [`SimActor`] is dropped: the driver stops waiting for it to call.
    finished: bool,
    /// Its calls made and not yet finished, waiting for their turn or not ([`Made`]).
    made: usize,
    /// The number the actor's next call is made with: its calls go through in the order made.
    next_made: u64,
    /// Its calls waiting for their turn, by the number each was made with.
    waiting: BTreeMap<u64, (SimOp, oneshot::Sender<()>)>,
    /// Picks left for which the actor is stalled ([`STALL_CHANCE`]).
    stalled_for: usize,
}

impl ActorTurns {
    /// The waiting call to let through next: the first made, so the order does not depend on
    /// which of an operation's concurrent calls was first polled.
    fn next(&mut self) -> Option<(u64, oneshot::Sender<()>)> {
        self.waiting
            .pop_first()
            .map(|(number, (_, go))| (number, go))
    }

    /// Whether the actor is held at the store: every call it has made is waiting, so nothing it
    /// does can change until the driver lets one through.
    ///
    /// Not quite so when one of several calls in flight has just finished: the rest are waiting,
    /// but the actor's task has yet to poll again, and that poll may make a new call. The store
    /// cannot see a task's next poll, so the driver may pick first, and timing decides that order.
    fn parked(&self) -> bool {
        !self.waiting.is_empty() && self.waiting.len() == self.made
    }
}

/// Every actor's place in the schedule.
#[derive(Default)]
struct Turns {
    actors: Vec<ActorTurns>,
    /// The actor and number of the call let through, from then until it holds the store's state
    /// or is dropped, so the next call let through cannot reach the state first.
    in_flight: Option<(usize, u64)>,
    /// Counts every call made, finished or queued, so the driver can tell a slow run from a hung
    /// one ([`HANG`]).
    changes: u64,
    /// Set when the store is dropped or the run hangs: every call goes through at once.
    stopped: bool,
    /// Set when the run hung ([`SimStore::hung`]).
    hung: bool,
}

impl Turns {
    /// Whether the driver may let a call through: none is in flight, every unfinished actor is
    /// parked, and every call a finished actor has made is waiting, so no actor can make or reach
    /// another call and change the choice.
    fn ready(&self) -> bool {
        self.in_flight.is_none()
            && self.actors.iter().any(|actor| !actor.waiting.is_empty())
            && self.actors.iter().all(|actor| {
                actor.parked() || (actor.finished && actor.waiting.len() == actor.made)
            })
    }
}

/// Lets a [`SimStore`]'s actors' calls through one at a time. A call counts from the moment the
/// engine makes it, before anything polls it ([`Made`]). The driver waits until every unfinished
/// actor is parked, then the seed picks an actor that is not stalled ([`STALL_CHANCE`]), and that
/// actor's earliest-made waiting call goes through, unless it is a conditional write and the
/// seed stalls the actor instead. The order therefore depends on the seed and on what each actor
/// calls, not on when the calls arrive.
#[derive(Default)]
struct Scheduler {
    turns: Mutex<Turns>,
    changed: Condvar,
}

/// A call's turn. It ends when the call holds the store's state, which lets the driver pick the
/// next call.
struct Turn<'a>(Option<&'a Scheduler>);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        if let Some(scheduler) = self.0 {
            guard(&scheduler.turns).in_flight = None;
            scheduler.changed.notify_all();
        }
    }
}

/// A call counted from the moment the engine makes it until it finishes or is dropped: the
/// actor, and the number it was made with. While it lives, its actor is not parked unless the
/// call is waiting.
struct Made(Option<(Arc<Scheduler>, usize, u64)>);

impl Drop for Made {
    fn drop(&mut self) {
        if let Some((scheduler, actor, number)) = &self.0 {
            let mut turns = guard(&scheduler.turns);
            let made = &mut turns.actors[*actor];
            made.made -= 1;
            // A call dropped while it waits gives up its place.
            made.waiting.remove(number);
            // One dropped after it was let through, before it reached the state, gives up its turn.
            if turns.in_flight == Some((*actor, *number)) {
                turns.in_flight = None;
            }
            turns.changes += 1;
            drop(turns);
            scheduler.changed.notify_all();
        }
    }
}

impl Scheduler {
    /// Count a call by `actor` as made. A call with no actor, or on a store with no scheduler,
    /// is not counted and goes at once.
    fn made(scheduler: Option<&Arc<Self>>, actor: Option<usize>) -> Made {
        let (Some(scheduler), Some(actor)) = (scheduler, actor) else {
            return Made(None);
        };
        let mut turns = guard(&scheduler.turns);
        let made = &mut turns.actors[actor];
        made.made += 1;
        let number = made.next_made;
        made.next_made += 1;
        turns.changes += 1;
        Made(Some((Arc::clone(scheduler), actor, number)))
    }

    /// Wait for the turn of the call `made`. On a stopped scheduler it goes at once.
    async fn turn(made: &Made, op: SimOp) -> Turn<'_> {
        let Some((scheduler, actor, number)) = &made.0 else {
            return Turn(None);
        };
        let (go, turn) = oneshot::channel();
        {
            let mut turns = guard(&scheduler.turns);
            if turns.stopped {
                return Turn(None);
            }
            turns.actors[*actor].waiting.insert(*number, (op, go));
            turns.changes += 1;
        }
        scheduler.changed.notify_all();
        match turn.await {
            Ok(()) => Turn(Some(scheduler)),
            // The scheduler stopped and dropped the call's place: it goes ahead unscheduled.
            Err(_) => Turn(None),
        }
    }

    /// Add an actor, numbered in the order added.
    fn add_actor(&self) -> usize {
        let mut turns = guard(&self.turns);
        turns.actors.push(ActorTurns::default());
        turns.actors.len() - 1
    }

    /// Stop waiting for `actor` to call, once its [`SimActor`] is dropped.
    fn finish(&self, actor: usize) {
        guard(&self.turns).actors[actor].finished = true;
        self.changed.notify_all();
    }

    /// The driver: let calls through as [`Scheduler`] says, the actor picked by `rng`, until
    /// stopped. A run that waits [`HANG`] with calls waiting and nothing changing is hung.
    fn drive(&self, mut rng: StdRng) {
        let mut turns = guard(&self.turns);
        let mut deadline = Instant::now() + HANG;
        let mut seen = turns.changes;
        loop {
            if turns.stopped {
                for actor in &mut turns.actors {
                    while let Some((_, go)) = actor.next() {
                        let _ = go.send(());
                    }
                }
                return;
            }
            if !turns.ready() {
                let any_waiting = turns.actors.iter().any(|actor| !actor.waiting.is_empty());
                let now = Instant::now();
                if !any_waiting || turns.changes != seen {
                    seen = turns.changes;
                    deadline = now + HANG;
                } else if now >= deadline {
                    turns.hung = true;
                    turns.stopped = true;
                    continue;
                }
                turns = self
                    .changed
                    .wait_timeout(turns, deadline.saturating_duration_since(now))
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .0;
                continue;
            }
            let waiting: Vec<usize> = (0..turns.actors.len())
                .filter(|&actor| !turns.actors[actor].waiting.is_empty())
                .collect();
            let running: Vec<usize> = waiting
                .iter()
                .copied()
                .filter(|&actor| turns.actors[actor].stalled_for == 0)
                .collect();
            let choices = if running.is_empty() {
                &waiting
            } else {
                &running
            };
            let actor = choices[rng.random_range(0..choices.len())];
            for other in &mut turns.actors {
                other.stalled_for = other.stalled_for.saturating_sub(1);
            }
            let at_swap = turns.actors[actor]
                .waiting
                .first_key_value()
                .is_some_and(|(_, (op, _))| *op == SimOp::PutIfMatch);
            if at_swap && rng.random_bool(STALL_CHANCE) {
                turns.actors[actor].stalled_for = STALL_PICKS;
                continue;
            }
            if let Some((number, go)) = turns.actors[actor].next() {
                // A call whose caller gave up has nothing to let through.
                turns.in_flight = go.send(()).is_ok().then_some((actor, number));
            }
            deadline = Instant::now() + HANG;
        }
    }

    fn stop(&self) {
        guard(&self.turns).stopped = true;
        self.changed.notify_all();
    }
}

/// See the module docs. Build with [`SimStore::new`] or [`SimStore::scheduled`] and pass the `Arc`
/// anywhere an `Arc<dyn StorageProvider>` goes.
pub struct SimStore {
    state: Arc<Mutex<State>>,
    scheduler: Option<Arc<Scheduler>>,
    /// The actor this view of the store calls for ([`SimStore::actor`]); none for the store itself,
    /// whose calls are not scheduled.
    actor: Option<usize>,
    /// The scheduler's driver, joined when the store itself is dropped.
    driver: Option<JoinHandle<()>>,
}

impl Drop for SimStore {
    fn drop(&mut self) {
        if let Some(driver) = self.driver.take() {
            if let Some(scheduler) = &self.scheduler {
                scheduler.stop();
            }
            let _ = driver.join();
        }
    }
}

/// One actor on a scheduled store: hand [`SimActor::storage`] to the handle the actor uses, and
/// drop the actor when it has made its last call.
pub struct SimActor {
    store: Arc<SimStore>,
}

impl SimActor {
    /// The store as this actor calls it.
    pub fn storage(&self) -> Arc<dyn StorageProvider> {
        Arc::clone(&self.store) as Arc<dyn StorageProvider>
    }
}

impl Drop for SimActor {
    fn drop(&mut self) {
        if let (Some(scheduler), Some(actor)) = (&self.store.scheduler, self.store.actor) {
            scheduler.finish(actor);
        }
    }
}

impl Debug for SimStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("SimStore").finish_non_exhaustive()
    }
}

impl SimStore {
    /// An empty store whose faults are drawn from `faults` by a generator seeded with `seed`.
    pub fn new(seed: u64, faults: SimFaults) -> Arc<Self> {
        Arc::new(Self {
            state: Self::state(seed, faults),
            scheduler: None,
            actor: None,
            driver: None,
        })
    }

    /// As [`SimStore::new`], but the calls of its actors ([`SimStore::actor`]) go through one at a
    /// time, in an order the seed picks (see [`Scheduler`]). Add every actor before any of them
    /// calls. Calls on the store itself are not scheduled; make them before the actors start or
    /// after they finish.
    pub fn scheduled(seed: u64, faults: SimFaults) -> Arc<Self> {
        let scheduler = Arc::new(Scheduler::default());
        let driving = Arc::clone(&scheduler);
        let rng = StdRng::seed_from_u64(seed ^ SCHEDULE_SALT);
        let driver = thread::Builder::new()
            .name("sim-store-scheduler".into())
            .spawn(move || driving.drive(rng))
            .expect("spawn the scheduler");
        Arc::new(Self {
            state: Self::state(seed, faults),
            scheduler: Some(scheduler),
            actor: None,
            driver: Some(driver),
        })
    }

    /// A new actor on this store. On a store from [`SimStore::new`] its calls go through as they
    /// arrive.
    pub fn actor(&self) -> SimActor {
        let actor = self
            .scheduler
            .as_ref()
            .map(|scheduler| scheduler.add_actor());
        SimActor {
            store: Arc::new(Self {
                state: Arc::clone(&self.state),
                scheduler: self.scheduler.clone(),
                actor,
                driver: None,
            }),
        }
    }

    /// The store as a caller that is not an actor calls it: on a scheduled store its calls go
    /// through unscheduled.
    pub fn storage(self: &Arc<Self>) -> Arc<dyn StorageProvider> {
        Arc::clone(self) as Arc<dyn StorageProvider>
    }

    /// Whether the scheduler gave up waiting for an actor to call ([`HANG`]) and let every call
    /// through: a run that hung is not one the seed decided.
    pub fn hung(&self) -> bool {
        self.scheduler
            .as_ref()
            .is_some_and(|scheduler| guard(&scheduler.turns).hung)
    }

    fn state(seed: u64, faults: SimFaults) -> Arc<Mutex<State>> {
        Arc::new(Mutex::new(State {
            objects: BTreeMap::new(),
            version: 0,
            rng: StdRng::seed_from_u64(seed),
            faults,
            history: Vec::new(),
        }))
    }

    /// Draw every later call's fault from `faults`, uploads already begun included.
    /// [`SimFaults::none`] stops the faults.
    pub fn set_faults(&self, faults: SimFaults) {
        guard(&self.state).faults = faults;
    }

    /// Every call so far, in the order the store answered them.
    pub fn history(&self) -> Vec<SimCall> {
        guard(&self.state).history.clone()
    }

    /// Count a call on this view of the store as made by its actor ([`Made`]).
    fn made(&self) -> Made {
        Scheduler::made(self.scheduler.as_ref(), self.actor)
    }

    /// The state, once the call has its turn, with the fault for a call of `op` on `uri` drawn and
    /// recorded.
    async fn call<'a>(
        &'a self,
        made: &'a Made,
        op: SimOp,
        uri: &str,
    ) -> (MutexGuard<'a, State>, Option<FaultKind>) {
        let turn = Scheduler::turn(made, op).await;
        let mut state = guard(&self.state);
        drop(turn);
        let fault = state.draw(op, uri, self.actor);
        (state, fault)
    }
}

fn not_found(uri: &str) -> StorageError {
    StorageError::NotFound { uri: uri.into() }
}

fn precondition_failed(uri: &str) -> StorageError {
    StorageError::PreconditionFailed { uri: uri.into() }
}

fn transient(uri: &str, why: &str) -> StorageError {
    let source: Box<dyn StdError + Send + Sync> = format!("simulated: {why}").into();
    StorageError::TransientExhausted {
        uri: uri.into(),
        source,
    }
}

/// The error a fault that refuses a call outright gives, before anything lands. `None` for the
/// faults that land the call first.
fn refusal(fault: FaultKind, uri: &str) -> Option<StorageError> {
    match fault {
        FaultKind::Transient => Some(transient(uri, "transient")),
        FaultKind::Precondition => Some(precondition_failed(uri)),
        FaultKind::DroppedCreate => Some(transient(uri, "connection dropped")),
        FaultKind::PermissionDenied => Some(StorageError::PermissionDenied { uri: uri.into() }),
        FaultKind::NotFound => Some(not_found(uri)),
        FaultKind::ResponseLost | FaultKind::LandedThenFailed => None,
    }
}

/// Answer a write that `fault` lets land: `landed` is its plain result, and `reissue` the result
/// of issuing it again, which a lost reply returns instead.
fn after_landing<T>(
    fault: Option<FaultKind>,
    uri: &str,
    landed: T,
    reissue: impl FnOnce() -> Result<T, StorageError>,
) -> Result<T, StorageError> {
    match fault {
        Some(FaultKind::ResponseLost) => reissue(),
        Some(FaultKind::LandedThenFailed) => Err(transient(uri, "landed, then failed")),
        _ => Ok(landed),
    }
}

/// Answer a read with `read` of the object at `uri`, unless `fault` refuses it.
fn answer_read<T>(
    state: &State,
    fault: Option<FaultKind>,
    uri: &str,
    read: impl FnOnce(&Object) -> Result<T, StorageError>,
) -> Result<T, StorageError> {
    if let Some(error) = fault.and_then(|f| refusal(f, uri)) {
        return Err(error);
    }
    state
        .objects
        .get(uri)
        .map_or_else(|| Err(not_found(uri)), read)
}

#[async_trait]
impl StorageProvider for SimStore {
    fn head<'s, 'u, 'f>(&'s self, uri: &'u str) -> Answer<'f, ObjectMeta>
    where
        's: 'f,
        'u: 'f,
        Self: 'f,
    {
        let made = self.made();
        Box::pin(async move {
            let (state, fault) = self.call(&made, SimOp::Head, uri).await;
            answer_read(&state, fault, uri, |object| Ok(object.meta()))
        })
    }

    fn get<'s, 'u, 'f>(&'s self, uri: &'u str) -> Answer<'f, (Bytes, ObjectMeta)>
    where
        's: 'f,
        'u: 'f,
        Self: 'f,
    {
        let made = self.made();
        Box::pin(async move {
            let (state, fault) = self.call(&made, SimOp::Get, uri).await;
            answer_read(&state, fault, uri, |object| {
                Ok((object.bytes.clone(), object.meta()))
            })
        })
    }

    fn get_range<'s, 'u, 'f>(&'s self, uri: &'u str, range: Range<u64>) -> Answer<'f, Bytes>
    where
        's: 'f,
        'u: 'f,
        Self: 'f,
    {
        let made = self.made();
        Box::pin(async move {
            let (state, fault) = self.call(&made, SimOp::GetRange, uri).await;
            answer_read(&state, fault, uri, |object| {
                let len = object.bytes.len() as u64;
                if range.start > range.end || range.end > len {
                    let source: Box<dyn StdError + Send + Sync> =
                        format!("range {range:?} past the object's {len} bytes").into();
                    return Err(StorageError::Permanent {
                        uri: uri.into(),
                        source,
                    });
                }
                Ok(object.bytes.slice(range.start as usize..range.end as usize))
            })
        })
    }

    fn put_atomic<'s, 'u, 'f>(&'s self, uri: &'u str, bytes: Bytes) -> Answer<'f, Option<String>>
    where
        's: 'f,
        'u: 'f,
        Self: 'f,
    {
        let made = self.made();
        Box::pin(async move {
            let (mut state, fault) = self.call(&made, SimOp::PutAtomic, uri).await;
            if let Some(error) = fault.and_then(|f| refusal(f, uri)) {
                return Err(error);
            }
            if state.objects.contains_key(uri) {
                state.refused_first();
                return Err(precondition_failed(uri));
            }
            let etag = state.write(uri, bytes);
            after_landing(fault, uri, Some(etag), || Err(precondition_failed(uri)))
        })
    }

    fn put_overwrite<'s, 'u, 'f>(&'s self, uri: &'u str, bytes: Bytes) -> Answer<'f, ()>
    where
        's: 'f,
        'u: 'f,
        Self: 'f,
    {
        let made = self.made();
        Box::pin(async move {
            let (mut state, fault) = self.call(&made, SimOp::PutOverwrite, uri).await;
            if let Some(error) = fault.and_then(|f| refusal(f, uri)) {
                return Err(error);
            }
            state.write(uri, bytes.clone());
            after_landing(fault, uri, (), || {
                state.write(uri, bytes);
                Ok(())
            })
        })
    }

    fn put_if_match<'s, 'u, 'e, 'f>(
        &'s self,
        uri: &'u str,
        bytes: Bytes,
        expected_etag: Option<&'e str>,
    ) -> Answer<'f, Option<String>>
    where
        's: 'f,
        'u: 'f,
        'e: 'f,
        Self: 'f,
    {
        let made = self.made();
        Box::pin(async move {
            let (mut state, fault) = self.call(&made, SimOp::PutIfMatch, uri).await;
            if let Some(error) = fault.and_then(|f| refusal(f, uri)) {
                return Err(error);
            }
            let current = state.objects.get(uri).map(|object| object.etag.as_str());
            if current != expected_etag {
                state.refused_first();
                return Err(precondition_failed(uri));
            }
            let etag = state.write(uri, bytes);
            // Issued again, the write carries the token the first issue replaced.
            after_landing(fault, uri, Some(etag), || Err(precondition_failed(uri)))
        })
    }

    async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
        Ok(Box::new(SimUpload {
            store: Arc::clone(&self.state),
            scheduler: self.scheduler.clone(),
            actor: self.actor,
            uri: uri.to_owned(),
            parts: Arc::new(Mutex::new(Vec::new())),
            completed: false,
        }))
    }

    fn delete<'s, 'u, 'f>(&'s self, uri: &'u str) -> Answer<'f, ()>
    where
        's: 'f,
        'u: 'f,
        Self: 'f,
    {
        let made = self.made();
        Box::pin(async move {
            let (mut state, fault) = self.call(&made, SimOp::Delete, uri).await;
            if let Some(error) = fault.and_then(|f| refusal(f, uri)) {
                return Err(error);
            }
            state.objects.remove(uri);
            // Deleting is idempotent, so issuing it again answers as the first issue did.
            after_landing(fault, uri, (), || Ok(()))
        })
    }

    fn list_with_prefix_metadata<'s, 'u, 'f>(
        &'s self,
        prefix: &'u str,
    ) -> Answer<'f, Vec<(String, ObjectMeta)>>
    where
        's: 'f,
        'u: 'f,
        Self: 'f,
    {
        let made = self.made();
        Box::pin(async move {
            let (state, fault) = self.call(&made, SimOp::List, prefix).await;
            if let Some(error) = fault.and_then(|f| refusal(f, prefix)) {
                return Err(error);
            }
            Ok(state
                .objects
                .range(prefix.to_owned()..)
                .take_while(|(key, _)| key.starts_with(prefix))
                .map(|(key, object)| (key.clone(), object.meta()))
                .collect())
        })
    }
}

/// A multipart upload into a [`SimStore`]: the parts are held until completion, which writes the
/// object as one overwrite and draws its fault then.
struct SimUpload {
    store: Arc<Mutex<State>>,
    scheduler: Option<Arc<Scheduler>>,
    actor: Option<usize>,
    uri: String,
    parts: Arc<Mutex<Vec<Bytes>>>,
    /// Whether the upload has landed. A store keeps the object an upload completed, and refuses
    /// to complete it again.
    completed: bool,
}

impl Debug for SimUpload {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("SimUpload")
            .field("uri", &self.uri)
            .finish_non_exhaustive()
    }
}

/// The `object_store` error a multipart fault gives.
fn upload_error(why: &str) -> ObjectStoreError {
    ObjectStoreError::Generic {
        store: STORE_NAME,
        source: format!("simulated: {why}").into(),
    }
}

#[async_trait]
impl MultipartUpload for SimUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        let parts = Arc::clone(&self.parts);
        Box::pin(async move {
            guard(&parts).push(data.into());
            Ok(())
        })
    }

    fn complete<'s, 'f>(
        &'s mut self,
    ) -> Pin<Box<dyn Future<Output = ObjectStoreResult<PutResult>> + Send + 'f>>
    where
        's: 'f,
        Self: 'f,
    {
        let made = Scheduler::made(self.scheduler.as_ref(), self.actor);
        Box::pin(async move {
            let turn = Scheduler::turn(&made, SimOp::PutMultipart).await;
            let mut state = guard(&self.store);
            drop(turn);
            if self.completed {
                state.record(SimOp::PutMultipart, &self.uri, self.actor, None);
                return Err(upload_error(UPLOAD_COMPLETED));
            }
            let fault = state.draw(SimOp::PutMultipart, &self.uri, self.actor);
            // A refused complete lands nothing and keeps the parts, so the caller can complete again.
            if let Some(refused) = fault.and_then(|f| refusal(f, &self.uri)) {
                return Err(upload_error(&refused.to_string()));
            }
            let mut bytes = BytesMut::new();
            for part in mem::take(&mut *guard(&self.parts)) {
                bytes.extend_from_slice(&part);
            }
            let etag = state.write(&self.uri, bytes.freeze());
            self.completed = true;
            match fault {
                Some(FaultKind::LandedThenFailed) => Err(upload_error("landed, then failed")),
                // Completing again finds the upload already completed. A store that settles that
                // answer to success would be kinder; the sim keeps the error, so a caller is tested
                // against it.
                Some(FaultKind::ResponseLost) => Err(upload_error(UPLOAD_COMPLETED)),
                _ => Ok(PutResult {
                    e_tag: Some(etag),
                    version: None,
                    extensions: Default::default(),
                }),
            }
        })
    }

    async fn abort(&mut self) -> ObjectStoreResult<()> {
        guard(&self.parts).clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use futures::{future::join_all, poll};
    use object_store::PutPayload;
    use tokio::time::{sleep, timeout};

    use super::*;
    use crate::test_helpers::cas_conformance::cas_conformance;

    /// Seed for the tests that need one fixed.
    const SEED: u64 = 7;

    /// Calls a determinism test makes.
    const CALLS: usize = 200;

    /// Actors the scheduling tests run at once.
    const ACTORS: usize = 4;

    /// Rounds of calls each of those actors makes, one after another.
    const ROUNDS_PER_ACTOR: usize = 4;

    /// Calls each actor makes at once in a round.
    const CALLS_PER_ROUND: usize = 3;

    /// Times the scheduling test reruns a seed, each to the same order.
    const REPLAYS: usize = 20;

    /// Fault rate of the determinism test: high, so its calls draw many faults.
    const DETERMINISM_FAULT_RATE: f64 = 0.3;

    /// How long a call may take to go through on a scheduled store before a test calls it
    /// stuck: far under [`HANG`], so a stuck scheduler fails the test rather than recovering.
    const GOES_WITHIN: Duration = Duration::from_secs(5);

    /// How often a test looks at the scheduler while waiting for it to let a call through.
    const LOOK_EVERY: Duration = Duration::from_millis(1);

    /// A store that draws `fault` on every call it applies to.
    fn always(fault: FaultKind) -> Arc<SimStore> {
        SimStore::new(
            SEED,
            SimFaults {
                rate: 1.0,
                menu: vec![fault],
            },
        )
    }

    /// The object at `uri`, read with faults off.
    fn stored(store: &SimStore, uri: &str) -> Option<Bytes> {
        let state = guard(&store.state);
        state.objects.get(uri).map(|object| object.bytes.clone())
    }

    #[tokio::test]
    async fn without_faults_it_keeps_the_cas_contract() {
        let store = SimStore::new(SEED, SimFaults::none());
        cas_conformance(store.as_ref(), "pointer", true).await;
        assert!(store.history().iter().all(|call| call.fault.is_none()));
    }

    #[tokio::test]
    async fn a_seed_draws_the_same_faults_for_the_same_calls() {
        let run = |seed| async move {
            let store = SimStore::new(seed, SimFaults::protocol(DETERMINISM_FAULT_RATE));
            for i in 0..CALLS {
                let uri = format!("k{}", i % 7);
                let _ = store.put_overwrite(&uri, Bytes::from_static(b"x")).await;
                let _ = store.put_atomic(&uri, Bytes::from_static(b"y")).await;
                let _ = store.list_with_prefix("k").await;
            }
            store.history()
        };
        assert_eq!(run(SEED).await, run(SEED).await);
        assert_ne!(run(SEED).await, run(SEED + 1).await);
    }

    #[tokio::test]
    async fn a_refused_call_changes_nothing() {
        for fault in [FaultKind::Transient, FaultKind::PermissionDenied] {
            let store = always(fault);
            assert!(
                store
                    .put_overwrite("k", Bytes::from_static(b"x"))
                    .await
                    .is_err()
            );
            assert_eq!(stored(&store, "k"), None, "{fault:?}");
        }
    }

    #[tokio::test]
    async fn a_lost_race_fails_a_current_token_and_writes_nothing() {
        let store = always(FaultKind::Precondition);
        let etag = guard(&store.state).write("p", Bytes::from_static(b"1"));
        let raced = store
            .put_if_match("p", Bytes::from_static(b"2"), Some(&etag))
            .await;
        assert!(matches!(
            raced,
            Err(StorageError::PreconditionFailed { .. })
        ));
        assert_eq!(stored(&store, "p"), Some(Bytes::from_static(b"1")));
    }

    #[tokio::test]
    async fn a_lost_reply_lands_the_write_and_answers_as_its_reissue() {
        let store = always(FaultKind::ResponseLost);
        let etag = guard(&store.state).write("p", Bytes::from_static(b"1"));
        let answered = store
            .put_if_match("p", Bytes::from_static(b"2"), Some(&etag))
            .await;
        assert!(matches!(
            answered,
            Err(StorageError::PreconditionFailed { .. })
        ));
        assert_eq!(stored(&store, "p"), Some(Bytes::from_static(b"2")));
    }

    #[tokio::test]
    async fn a_write_that_lands_then_fails_is_stored() {
        let store = always(FaultKind::LandedThenFailed);
        let answered = store.put_atomic("k", Bytes::from_static(b"x")).await;
        assert!(matches!(
            answered,
            Err(StorageError::TransientExhausted { .. })
        ));
        assert_eq!(stored(&store, "k"), Some(Bytes::from_static(b"x")));
    }

    #[tokio::test]
    async fn a_create_of_a_held_key_can_drop_the_connection() {
        let store = always(FaultKind::DroppedCreate);
        assert!(
            store
                .put_atomic("k", Bytes::from_static(b"x"))
                .await
                .is_ok(),
            "a create of a free key does not draw it"
        );
        let again = store.put_atomic("k", Bytes::from_static(b"x")).await;
        assert!(matches!(
            again,
            Err(StorageError::TransientExhausted { .. })
        ));
    }

    #[tokio::test]
    async fn a_multipart_upload_writes_its_parts_at_completion() {
        let store = always(FaultKind::LandedThenFailed);
        let mut upload = store.put_multipart("big").await.expect("begin");
        upload
            .put_part(PutPayload::from_static(b"ab"))
            .await
            .expect("part");
        upload
            .put_part(PutPayload::from_static(b"cd"))
            .await
            .expect("part");
        assert_eq!(
            stored(&store, "big"),
            None,
            "nothing lands before completion"
        );
        assert!(upload.complete().await.is_err());
        assert_eq!(stored(&store, "big"), Some(Bytes::from_static(b"abcd")));
        assert!(
            upload.complete().await.is_err(),
            "a landed upload does not complete twice"
        );
        assert_eq!(
            stored(&store, "big"),
            Some(Bytes::from_static(b"abcd")),
            "completing again writes nothing over the landed object"
        );
        assert_eq!(
            store.history().last().map(|call| call.fault),
            Some(None),
            "completing again meets no fault"
        );
    }

    #[tokio::test]
    async fn a_fault_a_precondition_refuses_first_is_not_recorded() {
        let store = always(FaultKind::LandedThenFailed);
        assert!(
            store
                .put_atomic("k", Bytes::from_static(b"x"))
                .await
                .is_err()
        );
        let held = store.put_atomic("k", Bytes::from_static(b"y")).await;
        assert!(matches!(held, Err(StorageError::PreconditionFailed { .. })));
        let stale = store
            .put_if_match("k", Bytes::from_static(b"z"), Some("stale"))
            .await;
        assert!(matches!(
            stale,
            Err(StorageError::PreconditionFailed { .. })
        ));
        let faults: Vec<_> = store.history().iter().map(|call| call.fault).collect();
        assert_eq!(faults, [Some(FaultKind::LandedThenFailed), None, None]);
        assert_eq!(stored(&store, "k"), Some(Bytes::from_static(b"x")));
    }

    #[tokio::test]
    async fn a_refused_completion_keeps_its_parts() {
        let store = always(FaultKind::Transient);
        let mut upload = store.put_multipart("big").await.expect("begin");
        upload
            .put_part(PutPayload::from_static(b"ab"))
            .await
            .expect("part");
        assert!(upload.complete().await.is_err());
        assert_eq!(
            stored(&store, "big"),
            None,
            "a refused completion lands nothing"
        );
        store.set_faults(SimFaults::none());
        upload.complete().await.expect("complete again");
        assert_eq!(stored(&store, "big"), Some(Bytes::from_static(b"ab")));
    }

    #[tokio::test]
    async fn once_faults_stop_no_call_draws_one() {
        let store = always(FaultKind::Transient);
        let mut upload = store.put_multipart("big").await.expect("begin");
        store.set_faults(SimFaults::none());
        store
            .put_overwrite("k", Bytes::from_static(b"x"))
            .await
            .expect("plain write");
        upload
            .complete()
            .await
            .expect("an upload begun under faults completes plainly once they stop");
        assert!(store.history().iter().all(|call| call.fault.is_none()));
    }

    #[tokio::test]
    async fn a_listing_names_exactly_the_keys_under_its_prefix() {
        let store = SimStore::new(SEED, SimFaults::none());
        for key in ["a/1", "a/2", "ab", "b/1"] {
            store
                .put_atomic(key, Bytes::from_static(b"x"))
                .await
                .expect("create");
        }
        assert_eq!(
            store.list_with_prefix("a/").await.expect("list"),
            vec!["a/1".to_owned(), "a/2".to_owned()]
        );
    }

    /// The keys `ACTORS` actors create on a store scheduled by `seed`, in the order the store
    /// answered them. Each actor makes its creates in rounds of several at once, as an operation
    /// that fans out does.
    async fn scheduled_order(seed: u64) -> Vec<String> {
        let store = SimStore::scheduled(seed, SimFaults::none());
        let actors: Vec<SimActor> = (0..ACTORS).map(|_| store.actor()).collect();
        let calls: Vec<_> = actors
            .into_iter()
            .enumerate()
            .map(|(a, actor)| {
                tokio::spawn(async move {
                    let storage = actor.storage();
                    for round in 0..ROUNDS_PER_ACTOR {
                        let keys: Vec<String> = (0..CALLS_PER_ROUND)
                            .map(|c| format!("a{a}r{round}c{c}"))
                            .collect();
                        let creates = keys
                            .iter()
                            .map(|key| storage.put_atomic(key, Bytes::from_static(b"x")));
                        for created in join_all(creates).await {
                            created.expect("create");
                        }
                    }
                })
            })
            .collect();
        for call in calls {
            call.await.expect("actor");
        }
        assert!(!store.hung());
        store.history().into_iter().map(|call| call.uri).collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_scheduled_store_answers_its_actors_in_an_order_the_seed_decides() {
        let order = scheduled_order(SEED).await;
        assert_eq!(order.len(), ACTORS * ROUNDS_PER_ACTOR * CALLS_PER_ROUND);
        for _ in 0..REPLAYS {
            assert_eq!(scheduled_order(SEED).await, order);
        }
        assert_ne!(scheduled_order(SEED + 1).await, order);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_scheduled_actor_keeps_the_cas_contract() {
        let store = SimStore::scheduled(SEED, SimFaults::none());
        let actor = store.actor();
        cas_conformance(actor.storage().as_ref(), "pointer", true).await;
    }

    /// A call dropped after the driver let it through, before it reached the store, as the loser
    /// of a hedge is, must give its turn back, or no later call ever goes.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_call_dropped_after_its_turn_came_gives_the_turn_back() {
        let store = SimStore::scheduled(SEED, SimFaults::none());
        let scheduler = Arc::clone(store.scheduler.as_ref().expect("scheduled"));
        let actor = store.actor();
        let storage = actor.storage();
        let mut dropped = storage.put_atomic("dropped", Bytes::from_static(b"x"));
        assert!(poll!(&mut dropped).is_pending(), "it waits for its turn");
        timeout(GOES_WITHIN, async {
            while guard(&scheduler.turns).in_flight.is_none() {
                sleep(LOOK_EVERY).await;
            }
        })
        .await
        .expect("the driver lets the call through");
        drop(dropped);
        timeout(
            GOES_WITHIN,
            storage.put_atomic("next", Bytes::from_static(b"x")),
        )
        .await
        .expect("the next call goes")
        .expect("create");
        assert!(!store.hung());
    }
}
