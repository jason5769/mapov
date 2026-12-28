//! Level A equivalence check (`AGENTS.md` §2.1, §6.2): any [`ExtensionStrategy`] against
//! the CPU reference, with a 100% pass rule.
//!
//! One harness for every strategy and every caller: the Level A test suites of each
//! strategy crate, and the on-device self-test run during strategy calibration (§4.4).
//! It lives in the library, not in a test file, for that second use.
//!
//! # What is compared
//!
//! For every job:
//!
//! 1. **Outcome**: a [`ExtensionOutcome::Hit`] must equal the reference hit exactly
//!    (score, query end, target end).
//! 2. **Saturation**: [`ExtensionOutcome::Saturated`] is accepted only under
//!    [`Saturation::AboveLimit`] and only for a job whose score *could* exceed that limit
//!    ([`ScoringScheme::max_score`]). A wrapped or clamped score is a wrong hit and fails
//!    under rule 1, so a strategy can never silently overflow.
//! 3. **Final alignment**: the finalizer turns a hit into a CIGAR by traceback seeded
//!    with that hit ([`Tracer::align`]). That traceback must succeed and end exactly at
//!    the hit with the hit's score. Skipped only for jobs above [`MAX_TRACEBACK_CELLS`],
//!    which the finalizer cannot trace for any strategy.
//!
//! Current strategies return score and end coordinates only, so the CIGAR a read gets
//! is always derived by this same traceback: once rule 1 holds, it is identical to the
//! reference CIGAR by construction. A strategy that produces CIGARs itself will need its
//! CIGARs compared here too (no such strategy exists yet).
//!
//! The first difference is returned as a [`Mismatch`] whose `Display` prints the whole
//! offending input, so every failure can be reproduced and added to the fixed fixtures.

use std::fmt;

use mapov_core::{
    ExtensionHit, ExtensionJob, ExtensionOutcome, ExtensionStrategy, PackedSeqView, ScoringScheme,
    cigar_to_string,
};

use crate::scalar::ScalarStrategy;
use crate::traceback::{AlignedSegment, MAX_TRACEBACK_CELLS, TracebackError, Tracer};

/// Which saturation behaviour a strategy may show.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Saturation {
    /// Exact arithmetic: every outcome must be a hit.
    Never,
    /// Scores are representable up to this bound: a job may be reported as saturated
    /// iff its maximum possible score exceeds it (e.g. `i16::MAX` for 16-bit kernels).
    AboveLimit(i64),
}

/// What differed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MismatchKind {
    /// The strategy returned an error for the batch.
    StrategyFailed(String),
    /// The strategy returned the wrong number of outcomes.
    OutcomeCount {
        /// Outcomes returned.
        got: usize,
        /// Jobs given.
        want: usize,
    },
    /// A hit differs from the reference hit.
    Hit {
        /// The strategy's hit.
        got: ExtensionHit,
        /// The reference hit.
        want: ExtensionHit,
    },
    /// Saturation reported where it is not allowed.
    UnexpectedSaturation {
        /// The reference hit the strategy should have returned.
        want: ExtensionHit,
    },
    /// Traceback from the strategy's hit failed or does not end at the hit.
    Alignment {
        /// From the strategy's hit (or why it could not be derived).
        got: Result<String, String>,
        /// What was expected.
        want: String,
    },
}

/// The first difference found, with everything needed to reproduce it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mismatch {
    /// Strategy name.
    pub strategy: String,
    /// Index of the job in the batch (`None` for batch-level failures).
    pub job: Option<usize>,
    /// Caller's description of the job (fixture name, seed, …).
    pub label: String,
    /// What differed.
    pub kind: MismatchKind,
    /// The offending input: scoring, mode, band, query and target.
    pub input: String,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Level A mismatch, strategy '{}'", self.strategy)?;
        if let Some(j) = self.job {
            write!(f, ", job {j}")?;
        }
        writeln!(f, " ({})", self.label)?;
        match &self.kind {
            MismatchKind::StrategyFailed(e) => writeln!(f, "  strategy failed: {e}")?,
            MismatchKind::OutcomeCount { got, want } => {
                writeln!(f, "  {got} outcomes for {want} jobs")?;
            }
            MismatchKind::Hit { got, want } => {
                writeln!(f, "  strategy  {got:?}\n  reference {want:?}")?;
            }
            MismatchKind::UnexpectedSaturation { want } => {
                writeln!(
                    f,
                    "  strategy  Saturated (not allowed)\n  reference {want:?}"
                )?;
            }
            MismatchKind::Alignment { got, want } => {
                let got = match got {
                    Ok(s) => s.clone(),
                    Err(e) => format!("traceback failed: {e}"),
                };
                writeln!(f, "  traced alignment {got}\n  expected         {want}")?;
            }
        }
        write!(f, "{}", self.input)
    }
}

impl std::error::Error for Mismatch {}

/// Counts from a passing check.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Jobs checked.
    pub jobs: usize,
    /// Outcomes that were hits (all equal to the reference).
    pub hits: usize,
    /// Outcomes that were (allowed) saturations.
    pub saturated: usize,
    /// Final alignments traced from the strategy's hits and checked.
    pub alignments: usize,
}

impl std::ops::AddAssign for Report {
    fn add_assign(&mut self, o: Self) {
        self.jobs += o.jobs;
        self.hits += o.hits;
        self.saturated += o.saturated;
        self.alignments += o.alignments;
    }
}

/// Compares strategies against the CPU reference for one scoring scheme.
pub struct EquivalenceChecker {
    scoring: ScoringScheme,
    oracle: ScalarStrategy,
    tracer: Tracer,
}

impl EquivalenceChecker {
    /// A checker for `scoring`; the strategy under test must use the same scheme.
    pub fn new(scoring: ScoringScheme) -> Self {
        Self {
            scoring,
            oracle: ScalarStrategy::new(scoring),
            tracer: Tracer::new(scoring),
        }
    }

    /// The scoring scheme.
    pub fn scoring(&self) -> &ScoringScheme {
        &self.scoring
    }

    /// Runs `jobs` as one batch through `strategy` and the reference and compares every
    /// outcome. `label(k)` describes job `k` in a failure report.
    pub fn check(
        &mut self,
        strategy: &mut dyn ExtensionStrategy,
        jobs: &[ExtensionJob<'_>],
        saturation: Saturation,
        label: impl Fn(usize) -> String,
    ) -> Result<Report, Box<Mismatch>> {
        let name = strategy.name().to_owned();
        let batch_fail = |kind: MismatchKind| {
            Box::new(Mismatch {
                strategy: name.clone(),
                job: None,
                label: format!("batch of {} jobs", jobs.len()),
                kind,
                input: String::new(),
            })
        };
        let mut got = Vec::with_capacity(jobs.len());
        strategy
            .extend_batch(jobs, &mut got)
            .map_err(|e| batch_fail(MismatchKind::StrategyFailed(e.to_string())))?;
        if got.len() != jobs.len() {
            return Err(batch_fail(MismatchKind::OutcomeCount {
                got: got.len(),
                want: jobs.len(),
            }));
        }

        let mut report = Report {
            jobs: jobs.len(),
            ..Report::default()
        };
        for (k, (job, outcome)) in jobs.iter().zip(&got).enumerate() {
            let want = self.oracle.extend_one(job);
            let fail = |kind: MismatchKind| {
                Box::new(Mismatch {
                    strategy: name.clone(),
                    job: Some(k),
                    label: label(k),
                    kind,
                    input: describe_input(&self.scoring, job),
                })
            };
            let hit = match *outcome {
                ExtensionOutcome::Hit(hit) => hit,
                ExtensionOutcome::Saturated => {
                    let max = self.scoring.max_score(job.query().len());
                    match saturation {
                        Saturation::AboveLimit(limit) if max > limit => {
                            report.saturated += 1;
                            continue;
                        }
                        _ => return Err(fail(MismatchKind::UnexpectedSaturation { want })),
                    }
                }
            };
            if hit != want {
                return Err(fail(MismatchKind::Hit { got: hit, want }));
            }
            report.hits += 1;

            let q_len = job.query().len() as u32;
            match self.tracer.align(job, Some(&hit)) {
                Ok(seg)
                    if seg.score == hit.score
                        && seg.query_end == hit.query_end
                        && seg.target_end == hit.target_end =>
                {
                    report.alignments += 1;
                }
                // The finalizer cannot trace such a job for any strategy.
                Err(TracebackError::TooLarge { .. }) => {}
                other => {
                    return Err(fail(MismatchKind::Alignment {
                        got: other
                            .map(|s| describe_segment(&s, q_len))
                            .map_err(|e| e.to_string()),
                        want: format!(
                            "an alignment with score {} ending at query {} target {}",
                            hit.score, hit.query_end, hit.target_end
                        ),
                    }));
                }
            }
        }
        Ok(report)
    }
}

/// Upper bound of a job's traceback cells, as [`Tracer::align`] computes it.
pub fn traceback_cells(job: &ExtensionJob<'_>) -> u64 {
    let (m, n) = (job.query().len() as u64, job.target().len() as u64);
    let width = job
        .band()
        .map_or(n, |b| n.min(2 * u64::from(b.half_width) + 1));
    m * width
}

/// Whether the finalizer can trace `job` (and so whether rule 3 applies to it).
pub fn is_traceable(job: &ExtensionJob<'_>) -> bool {
    traceback_cells(job) <= MAX_TRACEBACK_CELLS
}

fn describe_segment(s: &AlignedSegment, query_len: u32) -> String {
    let cigar = s.cigar_with_clips(query_len);
    let cigar = if cigar.is_empty() {
        "*".to_owned()
    } else {
        cigar_to_string(&cigar)
    };
    format!(
        "score {} query {}..{} target {}..{} cigar {cigar} nm {}",
        s.score, s.query_start, s.query_end, s.target_start, s.target_end, s.edit_distance
    )
}

/// Sequences up to this length are printed in full; longer ones as head … tail (they
/// come from fixtures or seeded generators, which reproduce them exactly anyway).
const PRINT_FULL: usize = 2000;
const PRINT_ENDS: usize = 200;

fn seq_text(v: PackedSeqView<'_>) -> String {
    let ascii = v.to_ascii();
    let s = String::from_utf8_lossy(&ascii);
    if ascii.len() <= PRINT_FULL {
        s.into_owned()
    } else {
        format!(
            "{} … [{} bases omitted] … {}",
            &s[..PRINT_ENDS],
            ascii.len() - 2 * PRINT_ENDS,
            &s[ascii.len() - PRINT_ENDS..]
        )
    }
}

/// The complete input of a job, as printed in failure reports.
pub fn describe_input(scoring: &ScoringScheme, job: &ExtensionJob<'_>) -> String {
    format!(
        "  scoring {scoring:?}\n  mode {:?} band {:?}\n  query  ({} bp) {}\n  target ({} bp) {}\n",
        job.mode(),
        job.band(),
        job.query().len(),
        seq_text(job.query()),
        job.target().len(),
        seq_text(job.target()),
    )
}
