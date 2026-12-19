// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Norms for one bare common term read only for the blocks whose documents
//! can reach the floor, instead of the column's whole length array.
//!
//! A common term over a large superfile has far fewer postings than the
//! file has documents, and a ranked search scores only the blocks whose
//! bound reaches the k-th best: the rest of the array is read for nothing.
//! The term's skip table bounds every block without reading a length, so
//! the blocks that can reach a floor are known from the postings alone. A
//! file with no floor yet takes one of its own: the k-th best exact score
//! among its highest-bound blocks, which are documents of the table and so
//! a lower bound on the table's k-th best.
//!
//! Its own `impl FtsReader` block, split from the reader `core`.

use bytes::Bytes;
use rayon::ThreadPool;

use super::{
    bounds::BoundDecoder,
    core::{CANDIDATE_MAX_RANGES, FtsReader, GlobalTermIdf, ScoringView},
    cursor::TermMeta,
    metadata::{ColumnNorms, build_lut},
    search::{FetchedTermMemo, FetchedTermSlot, decode_term_block, seed_blocks_for},
};
use crate::{
    runtime_bridge::run_on_pool_unless_blocking,
    superfile::{
        error::FtsError,
        fts::{bm25, posting::BLOCK_LEN},
    },
};

/// Each of the two bucket reads (the seed blocks', then the other blocks
/// that can reach the floor) spans at most this fraction of the column's
/// bucket array, as a divisor: past it, the whole array in one request costs
/// about as much.
const BLOCK_NORMS_MAX_SHARE: usize = 8;

/// The work label of the two CPU steps on the reader pool.
const BLOCK_NORMS_TASK: &str = "block norms";

/// One long-form term's blocks bounded at the query's scoring, with the
/// documents of its highest-bound blocks decoded.
struct BlockPlan {
    postings: Bytes,
    meta: TermMeta,
    wide_blocks: bool,
    /// Each block's upper bound, as the single-term walk decodes it.
    bounds: Vec<f32>,
    /// The seed blocks, ascending.
    seeds: Vec<usize>,
    /// The seed blocks' `(doc, tf)`, ascending by doc.
    seed_docs: Vec<(u32, u32)>,
}

impl BlockPlan {
    /// Bound every block of the term in `postings` and, when it has at
    /// least `want` documents, decode its highest-bound blocks until they
    /// hold `want` documents and number at least what the single-term walk
    /// seeds a top `k` with. `None` for a short-form term, which the walk
    /// scores from its own documents' buckets.
    fn new(
        postings: Bytes,
        positions: bool,
        wide_blocks: bool,
        bounds: impl Fn(&TermMeta) -> BoundDecoder,
        k: usize,
        want: usize,
    ) -> Result<Option<Self>, FtsError> {
        let meta = TermMeta::parse(&postings, 0, positions)?;
        if meta.short {
            return Ok(None);
        }
        let decoder = bounds(&meta);
        let bounds: Vec<f32> = (0..meta.num_blocks)
            .map(|i| decoder.bound(meta.skip_entry(&postings, i).1))
            .collect();
        let mut seeds = Vec::new();
        let mut seed_docs = Vec::new();
        if meta.df >= want as u64 {
            let mut order: Vec<usize> = (0..meta.num_blocks).collect();
            order.sort_unstable_by(|&a, &b| bounds[b].total_cmp(&bounds[a]));
            let min_blocks = seed_blocks_for(k);
            for i in order {
                if seed_docs.len() >= want && seeds.len() >= min_blocks {
                    break;
                }
                decode_into(&postings, &meta, wide_blocks, i, &mut seed_docs);
                seeds.push(i);
            }
            seeds.sort_unstable();
            seed_docs.sort_unstable_by_key(|&(doc, _)| doc);
        }
        Ok(Some(Self {
            postings,
            meta,
            wide_blocks,
            bounds,
            seeds,
            seed_docs,
        }))
    }

    /// The documents, ascending, of every block other than the seeds whose
    /// bound reaches `floor`. A block whose bound is equal to it is kept: a
    /// document tied with the floor must still be scored at its own length.
    fn docs_reaching(&self, floor: f32) -> Vec<u32> {
        let mut docs = Vec::new();
        for (i, &bound) in self.bounds.iter().enumerate() {
            if bound >= floor && self.seeds.binary_search(&i).is_err() {
                decode_into(&self.postings, &self.meta, self.wide_blocks, i, &mut docs);
            }
        }
        docs.into_iter().map(|(doc, _)| doc).collect()
    }
}

/// Append block `i`'s `(doc, tf)` of the long-form term `meta` describes
/// in `postings` to `out`.
fn decode_into(
    postings: &[u8],
    meta: &TermMeta,
    wide_blocks: bool,
    i: usize,
    out: &mut Vec<(u32, u32)>,
) {
    let (mut ids, mut tfs) = ([0u32; BLOCK_LEN], [0u32; BLOCK_LEN]);
    let range = meta.block_range_in_term(postings, i, None);
    let n = decode_term_block(meta, postings, i, range, wide_blocks, &mut ids, &mut tfs);
    out.extend(ids[..n].iter().copied().zip(tfs[..n].iter().copied()));
}

impl FtsReader {
    /// Norms for one query of the one bare `term` in `column` (`k` hits)
    /// built from the length buckets of the documents that can reach the
    /// floor alone; every other document reads the longest bucket.
    ///
    /// The term's blocks are bounded at the query's scoring from its
    /// skip table, `prefetched` holding its postings. With at least
    /// `k + deleted` postings here, the highest-bound blocks are read and
    /// scored exactly as the walk scores them, and their `k + deleted`-th
    /// best score is a floor: those are documents of the table, of which
    /// at most `deleted` (the file's deleted rows) are gone, so the table's
    /// k-th best is no lower. The floor is the larger of that and `floor`
    /// (the fan-out's, which no answer falls below). Every block whose bound
    /// reaches it has its documents' buckets read. A document of any other
    /// block scores below the floor at its own length and lower still at the
    /// longest, so it is in no answer either way.
    ///
    /// `None` when the norms are already in memory, the column cannot be
    /// read by bucket, the term has no table idf, is not a long-form term in
    /// `prefetched`, there is no floor to prune by, or a read would take too
    /// many requests or too large a share of the array: the caller then
    /// scores with the column's own norms. Reads stay on the calling
    /// runtime; bounding and decoding run on `pool` (rayon's global pool
    /// when `None`) behind a oneshot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn block_norms(
        &self,
        column: &str,
        term: &str,
        idf: &GlobalTermIdf,
        scoring: &ScoringView<'_>,
        k: usize,
        deleted: u64,
        floor: f32,
        prefetched: &FetchedTermMemo,
        pool: Option<&ThreadPool>,
    ) -> Result<Option<ColumnNorms>, FtsError> {
        let column_id = self.resolve_column_id(column)?;
        let col = &self.columns[column_id as usize];
        if k == 0 || col.norms_loaded() {
            return Ok(None);
        }
        let (Some(buckets), Some(stored)) = (col.bucket_bytes(), col.stored_norms.as_deref())
        else {
            return Ok(None);
        };
        let Some(&idf_weight) = idf.get(term) else {
            return Ok(None);
        };
        let Some(Some(FetchedTermSlot::Pfor {
            bytes,
            short: false,
            ..
        })) = prefetched.lookup(term)
        else {
            return Ok(None);
        };
        let (params, avgdl) = scoring.target(col);
        // The walk's bound scale, without the norms its own reading needs.
        let Some(bound_scale) = col.unread_bound_scale(params, avgdl) else {
            return Ok(None);
        };
        let Ok(deleted) = usize::try_from(deleted) else {
            return Ok(None);
        };
        let want = k.saturating_add(deleted);
        let max_bytes = buckets.len() / BLOCK_NORMS_MAX_SHARE;
        let n_scored = stored.stats.n_scored_docs;
        let (positions, wide_blocks) = (col.positions, self.wide_blocks());
        let plan = run_on_pool_unless_blocking(pool, BLOCK_NORMS_TASK, move || {
            BlockPlan::new(
                bytes,
                positions,
                wide_blocks,
                // The walk's decoder: its idf against this file's own.
                |meta| {
                    let local_idf = bm25::idf(n_scored, meta.df);
                    BoundDecoder::with_bound_scale(bound_scale, idf_weight, local_idf)
                },
                k,
                want,
            )
        })
        .await
        .map_err(|_| FtsError::TaskDropped(BLOCK_NORMS_TASK))??;
        let Some(plan) = plan else {
            return Ok(None);
        };

        let mut floor = floor;
        let mut seed_pairs = Vec::new();
        if !plan.seed_docs.is_empty() {
            let docs: Vec<u32> = plan.seed_docs.iter().map(|&(doc, _)| doc).collect();
            let Some(pairs) = self
                .read_buckets_within(col, buckets.clone(), &docs, CANDIDATE_MAX_RANGES, max_bytes)
                .await?
            else {
                return Ok(None);
            };
            // Scored as the walk scores: the same idf, the same decode table
            // over the same buckets, the same arithmetic.
            let lut = build_lut(avgdl, params);
            let mut scores: Vec<f32> = plan
                .seed_docs
                .iter()
                .zip(&pairs)
                .map(|(&(_, tf), &(_, bucket))| {
                    bm25::score_with_dl_norm_k1(idf_weight, tf, lut[usize::from(bucket)])
                })
                .collect();
            // Fewer than the header's count would be a malformed term.
            if scores.len() < want {
                return Ok(None);
            }
            let (_, &mut kth, _) = scores.select_nth_unstable_by(want - 1, |a, b| b.total_cmp(a));
            floor = floor.max(kth);
            seed_pairs = pairs;
        }
        if !floor.is_finite() {
            return Ok(None);
        }
        let rest =
            run_on_pool_unless_blocking(pool, BLOCK_NORMS_TASK, move || plan.docs_reaching(floor))
                .await
                .map_err(|_| FtsError::TaskDropped(BLOCK_NORMS_TASK))?;
        let Some(rest_pairs) = self
            .read_buckets_within(col, buckets, &rest, CANDIDATE_MAX_RANGES, max_bytes)
            .await?
        else {
            return Ok(None);
        };
        Ok(self.longest_but(col, stored, seed_pairs.into_iter().chain(rest_pairs)))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        ops::Range,
        sync::{
            Arc, OnceLock,
            atomic::{AtomicU64, Ordering},
        },
    };

    use async_trait::async_trait;
    use roaring::RoaringBitmap;

    use super::{
        super::{
            core::{CandidateNorms, ClauseLists, QueryIdf},
            metadata::OpenOptions,
            test_util::{AsyncOnlySource, xorshift},
        },
        *,
    };
    use crate::superfile::{
        LazyByteSource, LazyByteSourceError,
        fts::builder::FtsBuilder,
        id_space::{Admitted, FtsDocId},
    };

    /// Documents in [`block_corpus`].
    const BLOCK_CORPUS_DOCS: u32 = 200_000;
    /// One document in this many holds a cluster of strong matches: short,
    /// with the common term repeated.
    const STRONG_EVERY: u32 = 5_000;
    /// Documents at the start of each cluster.
    const STRONG_RUN: u32 = 400;
    /// The table idf the common term is weighted with.
    const COMMON_IDF: f32 = 0.7;
    /// The odd documents below this hold the term `mid`: a few blocks, the
    /// strong ones (in the first cluster) in the first.
    const MID_DOCS: u32 = 6000;
    /// The rank of `mid`'s score taken as the floor given.
    const MID_FLOOR_RANK: usize = 50;
    /// The table idf `mid` is weighted with.
    const MID_IDF: f32 = 4.0;
    /// The hit counts ranked: one, a few, many.
    const KS: [usize; 3] = [1, 10, 100];
    /// Every this many-th match of the first cluster (the lowest ids of a
    /// tie), and every this many-th document overall, is deleted in the
    /// deletes pass.
    const DELETE_EVERY_STRONG: u32 = 3;
    const DELETE_EVERY: u32 = 10_007;
    /// What scoring by block may read of the bucket array, as a divisor of
    /// its length: far less than the whole.
    const READ_AT_MOST_SHARE: u64 = 4;

    /// A positionless `body` corpus in which `common` is in every
    /// document, at tf 1 in a long document except in clusters of short
    /// documents where it repeats (ties among them included), and `mid`
    /// is in the odd documents of the first few thousand.
    fn block_corpus() -> (Bytes, &'static str) {
        const FILLER: [&str; 4] = ["red", "green", "blue", "gray"];
        let mut next = xorshift(0x5eed_b10c);
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for doc in 0..BLOCK_CORPUS_DOCS {
            let mut words: Vec<&str> = Vec::new();
            match doc % STRONG_EVERY < STRONG_RUN {
                true => words.extend(vec!["common"; 2 + (next() % 3) as usize]),
                false => words.push("common"),
            }
            let filler = match doc % STRONG_EVERY < STRONG_RUN {
                true => next() % 3,
                false => 20 + next() % 20,
            };
            words.extend((0..filler).map(|_| FILLER[(next() % 4) as usize]));
            if doc % 2 == 1 && doc < MID_DOCS {
                words.push("mid");
            }
            b.add_doc(0, doc, &words.join(" ")).expect("add doc");
        }
        (
            Bytes::from(b.finish().expect("finish")),
            r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"positions":false}]"#,
        )
    }

    /// [`AsyncOnlySource`] counting the bytes it serves from `watched`.
    struct MeteredSource {
        inner: AsyncOnlySource,
        watched: OnceLock<Range<u64>>,
        bytes: AtomicU64,
    }

    #[async_trait]
    impl LazyByteSource for MeteredSource {
        fn size(&self) -> u64 {
            self.inner.size()
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            if let Some(watched) = self.watched.get() {
                let overlap = (start + len)
                    .min(watched.end)
                    .saturating_sub(start.max(watched.start));
                self.bytes.fetch_add(overlap, Ordering::Relaxed);
            }
            self.inner.range(start, len).await
        }

        fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
            None
        }
    }

    /// A lazy reader over `blob` reading single buckets, metering what it
    /// reads of the bucket array.
    async fn metered_reader(blob: &Bytes, json: &str) -> (FtsReader, Arc<MeteredSource>) {
        let src = Arc::new(MeteredSource {
            inner: AsyncOnlySource(blob.clone()),
            watched: OnceLock::new(),
            bytes: AtomicU64::new(0),
        });
        let dyn_src: Arc<dyn LazyByteSource> = src.clone();
        let r = FtsReader::open_lazy(dyn_src, json, OpenOptions { verify_crc: false })
            .await
            .expect("open_lazy");
        let buckets = r.columns[0].bucket_bytes().expect("stored buckets");
        src.watched
            .set(buckets.start as u64..buckets.end as u64)
            .expect("set once");
        (r, src)
    }

    /// The top `k` of the lone `term` on `r` at `floor` among `allow`.
    async fn ranked(
        r: &FtsReader,
        term: &str,
        idf: &GlobalTermIdf,
        k: usize,
        floor: f32,
        allow: Option<&RoaringBitmap>,
    ) -> Vec<(FtsDocId, f32)> {
        let terms = [term];
        let lists = ClauseLists {
            shoulds: &terms,
            idf: QueryIdf::Table(idf),
            allow: allow.map(|set| Admitted::BlobIds(Arc::new(set.clone()))),
            ..ClauseLists::default()
        };
        let prep = r
            .prepare_clauses("body", lists, k, floor)
            .await
            .expect("prepare");
        r.run_prepared_in_blob_ids(prep).expect("run")
    }

    /// Scores of a lone common term through block norms, with no floor
    /// given or a floor given, with and without deleted rows, equal the
    /// whole length array's for every `k` — the hits, their scores and
    /// which of a tie are kept — while reading a small part of the bucket
    /// array and never the array itself. A `k` past the term's documents
    /// with no floor reads nothing and steps aside.
    #[tokio::test]
    async fn block_norms_rank_as_the_whole_length_array_does() {
        let (blob, json) = block_corpus();
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        let idf: GlobalTermIdf = [("common", COMMON_IDF), ("mid", MID_IDF)]
            .into_iter()
            .map(|(t, w)| (t.to_string(), w))
            .collect();
        let no_view = ScoringView {
            norms: None,
            params: None,
            avgdl: None,
        };
        let deleted: RoaringBitmap = (0..BLOCK_CORPUS_DOCS)
            .filter(|doc| {
                doc % DELETE_EVERY == 0 || (*doc < STRONG_RUN && doc % DELETE_EVERY_STRONG == 0)
            })
            .collect();
        let mut live = RoaringBitmap::new();
        live.insert_range(0..BLOCK_CORPUS_DOCS);
        live -= &deleted;
        for (deletes, allow) in [(0, None), (deleted.len(), Some(&live))] {
            for k in KS {
                let whole = ranked(&eager, "common", &idf, k, f32::NEG_INFINITY, allow).await;
                assert_eq!(whole.len(), k, "the corpus fills the top {k}");
                // No floor yet, as at the start of a fan-out, and one another
                // superfile has published below the k-th best.
                for given in [f32::NEG_INFINITY, whole[k - 1].1 * 0.5] {
                    let (lazy, src) = metered_reader(&blob, json).await;
                    let memo = lazy
                        .fetch_scored_terms("body", &["common"])
                        .await
                        .expect("memo");
                    let norms = lazy
                        .block_norms(
                            "body", "common", &idf, &no_view, k, deletes, given, &memo, None,
                        )
                        .await
                        .expect("block norms")
                        .unwrap_or_else(|| panic!("k {k}, deletes {deletes}: built by block"));
                    let view = lazy
                        .with_scoring(&ScoringView {
                            norms: Some(CandidateNorms {
                                column: "body",
                                norms: &norms,
                            }),
                            ..no_view
                        })
                        .expect("a view over the block norms");
                    assert_eq!(
                        ranked(&view, "common", &idf, k, given, allow).await,
                        whole,
                        "k {k}, deletes {deletes}, floor {given}"
                    );
                    assert!(!lazy.columns[0].norms_loaded(), "the array was never read");
                    let array = lazy.columns[0].bucket_bytes().expect("buckets").len() as u64;
                    let read = src.bytes.load(Ordering::Relaxed);
                    assert!(
                        read * READ_AT_MOST_SHARE < array,
                        "k {k}, deletes {deletes}: read {read} of {array} bucket bytes"
                    );
                }
            }
        }

        // `mid` has fewer documents than this `k`: with no floor there is
        // nothing to prune by, and with one the blocks that reach it serve.
        let k = (MID_DOCS / 2 + 1) as usize;
        let (lazy, src) = metered_reader(&blob, json).await;
        let memo = lazy
            .fetch_scored_terms("body", &["mid"])
            .await
            .expect("memo");
        let none = lazy
            .block_norms(
                "body",
                "mid",
                &idf,
                &no_view,
                k,
                0,
                f32::NEG_INFINITY,
                &memo,
                None,
            )
            .await
            .expect("block norms");
        assert!(none.is_none(), "no floor and too few documents to take one");
        assert_eq!(src.bytes.load(Ordering::Relaxed), 0, "nothing read");
        let all = ranked(&eager, "mid", &idf, k, f32::NEG_INFINITY, None).await;
        let floor = all[MID_FLOOR_RANK].1;
        let whole = ranked(&eager, "mid", &idf, k, floor, None).await;
        let norms = lazy
            .block_norms("body", "mid", &idf, &no_view, k, 0, floor, &memo, None)
            .await
            .expect("block norms")
            .expect("a floor to prune by");
        let view = lazy
            .with_scoring(&ScoringView {
                norms: Some(CandidateNorms {
                    column: "body",
                    norms: &norms,
                }),
                ..no_view
            })
            .expect("a view over the block norms");
        assert_eq!(ranked(&view, "mid", &idf, k, floor, None).await, whole);
    }
}
