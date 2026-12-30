//! The scalar CPU strategy: the reference implementation and test oracle
//! (`AGENTS.md` §2.1). Exact `i32` arithmetic, so it never saturates.

use mapov_core::{
    ExtensionHit, ExtensionJob, ExtensionOutcome, ExtensionStrategy, NtCode, Requirements,
    ScoringScheme, StrategyError, StrategyRequirements,
};

use crate::dp_fill::{NoDirs, Rows, fill};

/// Name used in logs, the calibration cache and `--strategy`.
pub const SCALAR_NAME: &str = "cpu-scalar-i32";

/// Scalar banded Gotoh extension on the CPU.
pub struct ScalarStrategy {
    scoring: ScoringScheme,
    scratch: Scratch,
}

/// Per-instance buffers, reused across jobs.
#[derive(Default)]
pub(crate) struct Scratch {
    pub(crate) rows: Rows,
    pub(crate) q: Vec<NtCode>,
    pub(crate) t: Vec<NtCode>,
}

impl ScalarStrategy {
    /// Creates the strategy for a scoring scheme.
    pub fn new(scoring: ScoringScheme) -> Self {
        Self {
            scoring,
            scratch: Scratch::default(),
        }
    }

    /// Extends a single job.
    pub fn extend_one(&mut self, job: &ExtensionJob<'_>) -> ExtensionHit {
        extend_with(&self.scoring, &mut self.scratch, job)
    }
}

pub(crate) fn extend_with(
    sc: &ScoringScheme,
    s: &mut Scratch,
    job: &ExtensionJob<'_>,
) -> ExtensionHit {
    job.query().unpack_codes_into(&mut s.q);
    job.target().unpack_codes_into(&mut s.t);
    let (score, query_end, target_end) = fill(
        &s.q,
        &s.t,
        job.mode(),
        job.band(),
        sc,
        &mut s.rows,
        &mut NoDirs,
    );
    ExtensionHit {
        score,
        query_end,
        target_end,
    }
}

impl ExtensionStrategy for ScalarStrategy {
    fn name(&self) -> &str {
        SCALAR_NAME
    }

    fn extend_batch(
        &mut self,
        jobs: &[ExtensionJob<'_>],
        out: &mut Vec<ExtensionOutcome>,
    ) -> Result<(), StrategyError> {
        out.reserve(jobs.len());
        for job in jobs {
            out.push(ExtensionOutcome::Hit(self.extend_one(job)));
        }
        Ok(())
    }
}

impl StrategyRequirements for ScalarStrategy {
    fn requirements(&self) -> Requirements {
        Requirements::Cpu {
            avx2: false,
            neon: false,
        }
    }
}
