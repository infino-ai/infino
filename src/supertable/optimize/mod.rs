// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Optimizing an index: the phases a caller asks for with `optimize()`.
//!
//! Compaction is the one phase this module owns outright; it lives in
//! [`compact`]. Every other phase (the hidden-cell drain, the
//! centroid-router refresh, the term-index upkeep, gc) is a maintenance
//! operation with callers of its own, sequenced here rather than
//! implemented here.

pub(crate) mod compact;

use std::time::Instant;

use compact::max_merge_input_bytes;

#[cfg(feature = "detailed-tracing")]
use crate::utils::trace::OpOrigin;
use crate::{
    config::OptimizeOptions,
    supertable::{
        Supertable,
        error::{BuildError, GcError, OptimizeError},
        idempotency::IdempotencyToken,
        wal::gc::GcError as WalGcError,
    },
};

impl Supertable {
    /// Merge small or underfilled superfiles into larger ones, then run a
    /// best-effort gc sweep (orphaned superfiles/manifests + dead tombstone
    /// sidecars) and a best-effort WAL sweep (completed mutation state and
    /// arrow sidecars). Pass [`OptimizeOptions::default`] for engine
    /// defaults. Requires durable storage.
    #[doc(alias = "compact")]
    // Shares every step below with the detached background sweeps, so the
    // span tags it `optimize`: same code, but a caller is blocked on it and
    // the latency is theirs.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(
            skip_all,
            fields(role = self.role().as_str(), origin = OpOrigin::Optimize.as_str())
        )
    )]
    pub fn optimize(&self, opts: &OptimizeOptions) -> Result<(), OptimizeError> {
        self.optimize_idempotent(opts, None)
    }

    /// [`Self::optimize`] guarded by the caller's sequence or fence token:
    /// refused with [`OptimizeError::Fenced`] when the table holds a later
    /// number for its scope, so a replaced writer compacts nothing. It
    /// records nothing. A fence token is held by the handle (see
    /// `IdempotencyToken::Fence`), so every commit of the compaction is
    /// refused once another writer goes past it, mid-run included.
    pub(crate) fn optimize_idempotent(
        &self,
        opts: &OptimizeOptions,
        token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), OptimizeError> {
        if let Some(token) = token {
            self.check_maintenance_token(token)?;
        }
        self.optimize_unguarded(opts)
    }

    /// Refuse maintenance under `token` when the table's newest manifest
    /// holds a later number for its scope.
    fn check_maintenance_token(&self, token: IdempotencyToken<'_>) -> Result<(), OptimizeError> {
        let (scope, seq) = match token {
            IdempotencyToken::Sequence { scope, seq } | IdempotencyToken::Fence { scope, seq } => {
                (scope, seq)
            }
            IdempotencyToken::Key(_) => {
                return Err(OptimizeError::Unsupported(
                    "optimize takes a sequence or fence token; a key names one write".into(),
                ));
            }
        };
        if let Some((scope, seq)) = token.fence() {
            self.inner().options.hold_fence(scope, seq);
        }
        self.block_on_query(self.refresh())
            .map_err(|e| OptimizeError::Refresh(e.to_string()))?;
        if self.inner().manifest.load().idempotency_superseded(token) {
            return Err(OptimizeError::Fenced(format!(
                "scope {scope:?} is past seq {seq} on this table: another writer took the scope \
                 over, so this one's optimize is refused"
            )));
        }
        Ok(())
    }

    fn optimize_unguarded(&self, opts: &OptimizeOptions) -> Result<(), OptimizeError> {
        // Optimize phase timers ([optphase]); gated, off by default. A measuring
        // stick for compaction scaling — see DiagnosticsSettings.
        let phase_timers = crate::config::global().diagnostics.optimize_phase_timers;
        let mut __t = Instant::now();
        // The edge columns are checked against the schema first: a wrong
        // spec is the caller's error, and it fails here with nothing
        // committed rather than after the compaction below.
        #[cfg(feature = "graph-index")]
        if let Some(spec) = &opts.adjacency
            && opts.steps.check_adjacency_spec
        {
            self.check_adjacency_spec(spec)
                .map_err(OptimizeError::from)?;
        }

        self.ensure_fresh_strong()
            .map_err(|e| OptimizeError::Refresh(e.to_string()))?;

        if opts.steps.drain_hidden_cells {
            match self.drain_hidden_vector_cells_sync() {
                Ok(()) => {}
                // A drain whose table's disk budget has no room for its temp
                // files keeps what it has spilled and goes on in a later
                // pass. The steps below do not need it. A drain stopped by a
                // full disk is an error, like any other.
                Err(BuildError::ScratchFull(reason)) => {
                    tracing::warn!("{reason}; optimize goes on without this drain");
                }
                Err(e) => return Err(OptimizeError::from(e)),
            }
            if phase_timers {
                tracing::info!(secs = __t.elapsed().as_secs_f64(), "[optphase] drain");
                __t = Instant::now();
            }
        }

        if opts.steps.compact {
            self.compact(&opts.compaction)?;
            if phase_timers {
                tracing::info!(
                    secs = __t.elapsed().as_secs_f64(),
                    "[optphase] compact_total"
                );
                __t = Instant::now();
            }
        }

        if opts.steps.router_cache_warmup {
            // Centroids have settled at the final generation (drain + compaction);
            // pre-build the centroid-router graph so the next centroid-graph query
            // loads it instead of building on the hot path. Best-effort.
            self.refresh_centroid_router_cache();

            if phase_timers {
                tracing::info!(
                    secs = __t.elapsed().as_secs_f64(),
                    "[optphase] router_cache"
                );
            }
        }
        // Index the superfiles the term index does not list, a batch at a
        // time, and fold its layers in runs its scratch disk and the host's
        // memory hold, as each pass measures them; a compaction merge's
        // input bounds a fold when the disk cannot be read. Runs before gc
        // so the sweep keeps the roots it publishes.
        if opts.steps.refresh_term_index {
            self.refresh_term_index_sync(max_merge_input_bytes(&opts.compaction))
                .map_err(OptimizeError::from)?;
        }

        // The knowledge graph's adjacency over an edge table, rebuilt only
        // when the rows, the deletes or the edge columns changed; before gc
        // for the same reason. Best-effort like the hnsw build above: the
        // compaction is committed by now, and the walks keep serving the
        // prior generation until a later pass republishes, so a failed
        // publish is logged rather than failing an optimize that is done.
        #[cfg(feature = "graph-index")]
        if let Some(spec) = &opts.adjacency
            && opts.steps.refresh_adjacency_spec
            && let Err(e) = self.refresh_adjacency_sync(spec)
        {
            tracing::warn!(
                "adjacency refresh failed: {e}; the walks keep the prior generation until a \
                 later optimize republishes"
            );
        }

        if opts.steps.gc {
            match self.gc(opts.gc.safety_gap) {
                Ok(_) | Err(GcError::NoStorage) => {}
                Err(e) => return Err(OptimizeError::Gc(e)),
            }
        }
        if opts.steps.gc_sweep_once {
            match self.run_gc_sweep_once_blocking() {
                Ok(_) | Err(WalGcError::NoStorageAttached) => {}
                Err(e) => return Err(OptimizeError::WalGc(e)),
            }
        }
        Ok(())
    }
}
