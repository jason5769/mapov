//! Seeding and chaining: turns reads into extension jobs for mapov.
//!
//! See `AGENTS.md` §4.1 for this crate's responsibility and allowed dependencies.
//!
//! For each read, [`Seeder::candidates`]:
//!
//! 1. computes the read's minimizers with the index's parameters (the shared definition in
//!    [`mapov_index::minimizer`]);
//! 2. looks each one up, skipping minimizers with more than [`SeedParams::max_occ`]
//!    occurrences (low-complexity and high-copy repeats carry no placement information);
//! 3. turns every hit into an **anchor** on a strand-oriented diagonal: the read (or its
//!    reverse complement, when read and reference k-mers have opposite orientation) is
//!    expected to start at `ref_pos - query_pos` on the contig;
//! 4. **chains** anchors by clustering on that diagonal: per contig and strand, sorted
//!    anchors whose diagonals differ by at most [`SeedParams::max_diag_gap`] join one
//!    chain (indels shift the diagonal by their length);
//! 5. scores each chain by the number of read bases its anchors cover, and returns the
//!    best [`SeedParams::max_candidates`] chains as [`Candidate`]s: a target window on
//!    the contig plus a band covering the chain's diagonals.
//!
//! The order of candidates is fully determined (score, then contig, strand, position),
//! which keeps the final output deterministic (`AGENTS.md` §2.1). Returning more than
//! one candidate also gives the finalizer a second-best score for MAPQ.

#![forbid(unsafe_code)]

use mapov_core::{AlignMode, Band, ContigId, ExtensionJob, JobError, PackedSeqView, Strand};
use mapov_index::{IndexError, Minimizer, MinimizerScratch, ReferenceIndex, minimizers};

/// Errors from seeding.
#[derive(Debug, thiserror::Error)]
pub enum SeedError {
    /// The index is corrupt.
    #[error(transparent)]
    Index(#[from] IndexError),
    /// A candidate cannot be turned into a job (window outside the contig, too long).
    #[error("invalid candidate: {0}")]
    Candidate(String),
    /// Building the job failed.
    #[error(transparent)]
    Job(#[from] JobError),
}

/// Seeding and chaining parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SeedParams {
    /// Minimizers occurring more often than this in the reference are ignored.
    pub max_occ: usize,
    /// Anchors join a chain if their diagonals differ by at most this (≈ longest indel
    /// a chain can span).
    pub max_diag_gap: u64,
    /// Minimum read bases covered by a chain's anchors.
    pub min_chain_score: u32,
    /// Maximum candidates returned per read.
    pub max_candidates: usize,
    /// Extra band half-width (and window padding) beyond the chain's own diagonals, so
    /// indels between or outside anchors can still be aligned.
    pub band_pad: u32,
}

impl Default for SeedParams {
    /// Tuned for Illumina-style short reads against small references (Milestone 1);
    /// to be revisited with ground-truth measurements (task 2.8).
    fn default() -> Self {
        Self {
            max_occ: 200,
            max_diag_gap: 40,
            min_chain_score: 25,
            max_candidates: 5,
            band_pad: 16,
        }
    }
}

/// A candidate placement of a read, ready to become an extension job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Candidate {
    /// Contig.
    pub contig: ContigId,
    /// Strand: for [`Strand::Reverse`] the job's query is the read's reverse complement.
    pub strand: Strand,
    /// Target window start on the contig (0-based, inclusive).
    pub target_start: u64,
    /// Target window end (exclusive).
    pub target_end: u64,
    /// Band in job coordinates (`j - i` relative to the window start).
    pub band: Band,
    /// Read bases covered by the chain's anchors.
    pub chain_score: u32,
    /// Number of anchors in the chain.
    pub anchors: u32,
}

impl Candidate {
    /// The extension job for this candidate. `oriented_query` must be the read for
    /// [`Strand::Forward`] and its reverse complement for [`Strand::Reverse`].
    pub fn job<'a>(
        &self,
        oriented_query: PackedSeqView<'a>,
        index: &'a ReferenceIndex,
    ) -> Result<ExtensionJob<'a>, SeedError> {
        let contig = index
            .contig_seq(self.contig)
            .ok_or_else(|| SeedError::Candidate(format!("unknown contig {:?}", self.contig)))?;
        let target = contig
            .slice(self.target_start as usize..self.target_end as usize)
            .map_err(|e| SeedError::Candidate(e.to_string()))?;
        Ok(ExtensionJob::new(
            oriented_query,
            target,
            AlignMode::Local,
            Some(self.band),
        )?)
    }
}

/// One seed hit, in strand-oriented read coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Anchor {
    contig: u32,
    reverse: bool,
    /// Expected read start on the contig (`ref_pos - query_pos`).
    diag: i64,
    /// k-mer start in the oriented read.
    query_pos: u32,
}

/// Turns reads into candidates. Holds per-thread scratch buffers.
pub struct Seeder<'i> {
    index: &'i ReferenceIndex,
    params: SeedParams,
    scratch: MinimizerScratch,
    mins: Vec<Minimizer>,
    anchors: Vec<Anchor>,
    qpos: Vec<u32>,
}

impl<'i> Seeder<'i> {
    /// A seeder over `index`.
    pub fn new(index: &'i ReferenceIndex, params: SeedParams) -> Self {
        Self {
            index,
            params,
            scratch: MinimizerScratch::default(),
            mins: Vec::new(),
            anchors: Vec::new(),
            qpos: Vec::new(),
        }
    }

    /// The parameters.
    pub fn params(&self) -> &SeedParams {
        &self.params
    }

    /// Writes the read's candidates to `out` (cleared first), best first.
    pub fn candidates(
        &mut self,
        read: PackedSeqView<'_>,
        out: &mut Vec<Candidate>,
    ) -> Result<(), SeedError> {
        out.clear();
        let k = u64::from(self.index.params().k());
        let len = read.len() as u64;
        self.mins.clear();
        minimizers(read, self.index.params(), &mut self.scratch, &mut self.mins);

        self.anchors.clear();
        for m in &self.mins {
            let hits = self.index.lookup(m.hash)?;
            if hits.len() > self.params.max_occ {
                continue;
            }
            for hit in hits.iter() {
                let hit = hit?;
                let reverse = hit.reverse != m.reverse;
                // Position of the k-mer in the oriented read; m.pos + k <= len.
                let q = if reverse { len - k - m.pos } else { m.pos };
                self.anchors.push(Anchor {
                    contig: hit.contig.0,
                    reverse,
                    diag: hit.pos as i64 - q as i64,
                    query_pos: q as u32,
                });
            }
        }
        self.anchors.sort_unstable();

        let mut start = 0;
        while start < self.anchors.len() {
            let first = self.anchors[start];
            let mut end = start + 1;
            while end < self.anchors.len() {
                let (prev, a) = (self.anchors[end - 1], self.anchors[end]);
                if a.contig != first.contig
                    || a.reverse != first.reverse
                    || a.diag.abs_diff(prev.diag) > self.params.max_diag_gap
                {
                    break;
                }
                end += 1;
            }
            if let Some(c) = self.chain(start..end, len, k) {
                out.push(c);
            }
            start = end;
        }

        out.sort_unstable_by(|a, b| {
            b.chain_score
                .cmp(&a.chain_score)
                .then(a.contig.cmp(&b.contig))
                .then(a.strand.cmp(&b.strand))
                .then(a.target_start.cmp(&b.target_start))
        });
        out.truncate(self.params.max_candidates);
        Ok(())
    }

    /// Scores one chain (`anchors[range]`) and builds its candidate.
    fn chain(&mut self, range: std::ops::Range<usize>, len: u64, k: u64) -> Option<Candidate> {
        let chain = &self.anchors[range];
        let first = chain.first()?;
        // Read bases covered by the union of [q, q + k).
        self.qpos.clear();
        self.qpos.extend(chain.iter().map(|a| a.query_pos));
        self.qpos.sort_unstable();
        let (mut covered, mut reach) = (0u64, 0u64);
        for &q in &self.qpos {
            let (s, e) = (u64::from(q).max(reach), u64::from(q) + k);
            if e > s {
                covered += e - s;
                reach = e;
            }
        }
        let score = covered as u32;
        if score < self.params.min_chain_score {
            return None;
        }

        // Sorted by diagonal within the chain.
        let (dmin, dmax) = (first.diag, chain.last()?.diag);
        let contig = ContigId(first.contig);
        let contig_len = self.index.contig_len(contig)? as i64;
        let pad = i64::from(self.params.band_pad);
        let target_start = (dmin - pad).clamp(0, contig_len);
        let target_end = (dmax + len as i64 + pad).clamp(0, contig_len);
        if target_end <= target_start {
            return None;
        }
        let spread = dmax - dmin;
        // Centre rounded down; the half-width covers both extreme diagonals plus pad.
        let centre = dmin + spread / 2;
        let half_width = u32::try_from((spread - spread / 2) + pad).ok()?;
        Some(Candidate {
            contig,
            strand: if first.reverse {
                Strand::Reverse
            } else {
                Strand::Forward
            },
            target_start: target_start as u64,
            target_end: target_end as u64,
            band: Band {
                diagonal: centre - target_start,
                half_width,
            },
            chain_score: score,
            anchors: chain.len() as u32,
        })
    }
}
