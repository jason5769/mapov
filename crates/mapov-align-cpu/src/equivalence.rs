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

// ------------------------------------------------------------------ built-in self-test

/// An owned job, so a fixture can be built once and borrowed as [`ExtensionJob`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedJob {
    /// Short description, printed on failure.
    pub label: String,
    /// Query.
    pub query: mapov_core::PackedSeq,
    /// Target window.
    pub target: mapov_core::PackedSeq,
    /// Mode.
    pub mode: mapov_core::AlignMode,
    /// Band.
    pub band: Option<mapov_core::Band>,
}

impl OwnedJob {
    /// The job borrowing this fixture's sequences.
    pub fn job(&self) -> Result<ExtensionJob<'_>, mapov_core::JobError> {
        ExtensionJob::new(self.query.view(), self.target.view(), self.mode, self.band)
    }
}

/// `(name, query codes, target codes, band)` of a hand-written self-test case.
type FixedCase<'a> = (&'a str, Vec<u8>, Vec<u8>, Option<mapov_core::Band>);

/// Length of the self-test job whose score exceeds `i16::MAX` for every scoring scheme
/// (match score >= 1), so narrow strategies must report saturation for it.
pub const SELF_TEST_LONG_LEN: usize = 33_000;

/// The built-in on-device self-test fixture (`AGENTS.md` §4.4 step 3a, §6.2): the Level A
/// edge cases in miniature plus seeded random jobs. Deterministic and generated, so it
/// ships inside the binary without data files; small enough to run at every
/// calibration (well under a second on the CPU reference).
pub fn self_test_fixture() -> Vec<OwnedJob> {
    use mapov_core::{AlignMode, Band, CODE_N, PackedSeq};

    // SplitMix64, as in the fixture generator: identical on every platform.
    let mut state: u64 = 0x6d61_706f_7673_656c; // "mapovsel"
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let random = |len: usize, next: &mut dyn FnMut() -> u64| -> Vec<u8> {
        (0..len).map(|_| (next() % 4) as u8).collect()
    };
    let band = |half_width| {
        Some(Band {
            diagonal: 0,
            half_width,
        })
    };

    let base = random(150, &mut next);
    let with = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut v = base.clone();
        f(&mut v);
        v
    };
    let homopolymer: Vec<u8> = (0..60)
        .map(|i| {
            if (20..40).contains(&i) {
                0
            } else {
                (i % 3 + 1) as u8
            }
        })
        .collect();
    let mut fixed: Vec<FixedCase<'_>> = vec![
        ("identical", base.clone(), base.clone(), None),
        (
            "mismatch",
            base.clone(),
            with(&|v| v[75] = (v[75] + 1) % 4),
            None,
        ),
        (
            "insertion",
            with(&|v| v.insert(75, 2)),
            base.clone(),
            band(16),
        ),
        (
            "deletion",
            with(&|v| {
                v.remove(75);
            }),
            base.clone(),
            band(16),
        ),
        (
            "query_n",
            with(&|v| {
                v[10] = CODE_N;
                v[140] = CODE_N;
            }),
            base.clone(),
            band(8),
        ),
        ("target_n", base.clone(), with(&|v| v[30] = CODE_N), None),
        ("all_n", vec![CODE_N; 150], base.clone(), None),
        ("empty_query", Vec::new(), base.clone(), None),
        ("empty_target", base.clone(), Vec::new(), None),
        ("both_empty", Vec::new(), Vec::new(), None),
        ("one_base", vec![base[0]], base.clone(), None),
        (
            "homopolymer_gap",
            {
                let mut h = homopolymer.clone();
                h.remove(25);
                h
            },
            homopolymer,
            None,
        ),
        (
            "deletion_wider_than_band",
            with(&|v| {
                v.drain(60..80);
            }),
            base.clone(),
            band(8),
        ),
        (
            "off_centre_band",
            base[10..].to_vec(),
            base.clone(),
            Some(Band {
                diagonal: 10,
                half_width: 3,
            }),
        ),
        (
            "band_misses_matrix",
            base.clone(),
            base.clone(),
            Some(Band {
                diagonal: 1000,
                half_width: 2,
            }),
        ),
    ];
    let long = random(SELF_TEST_LONG_LEN, &mut next);
    fixed.push(("score_above_i16", long.clone(), long, band(4)));

    let mut jobs = Vec::new();
    let mut push = |label: String, q: &[u8], t: &[u8], mode, band| {
        // Codes are 0..=4 by construction, so packing cannot fail.
        if let (Ok(query), Ok(target)) = (PackedSeq::from_codes(q), PackedSeq::from_codes(t)) {
            jobs.push(OwnedJob {
                label,
                query,
                target,
                mode,
                band,
            });
        }
    };
    for (name, q, t, b) in &fixed {
        for mode in [AlignMode::Local, AlignMode::SemiGlobal] {
            push(format!("self-test {name} {mode:?}"), q, t, mode, *b);
        }
    }
    for k in 0..200 {
        let m = (next() % 200) as usize;
        let q = random(m, &mut next);
        let mut t = random((next() % 16) as usize, &mut next);
        for &c in &q {
            match next() % 40 {
                0 => {}
                1 => t.extend([c, (next() % 4) as u8]),
                2 => t.push((next() % 4) as u8),
                3 => t.push(CODE_N),
                _ => t.push(c),
            }
        }
        t.extend(random((next() % 16) as usize, &mut next));
        let mode = if next() % 2 == 0 {
            AlignMode::Local
        } else {
            AlignMode::SemiGlobal
        };
        let b = match next() % 3 {
            0 => None,
            _ => Some(Band {
                diagonal: (next() % 9) as i64 - 4,
                half_width: (next() % 32) as u32,
            }),
        };
        push(format!("self-test random {k}"), &q, &t, mode, b);
    }
    jobs
}

/// Runs the built-in self-test on `strategy` (which must use `scoring`): the validation
/// step of strategy calibration. Any difference from the reference disables the strategy.
pub fn self_test(
    strategy: &mut dyn ExtensionStrategy,
    scoring: ScoringScheme,
    saturation: Saturation,
) -> Result<Report, Box<Mismatch>> {
    let fixture = self_test_fixture();
    let mut jobs = Vec::with_capacity(fixture.len());
    for f in &fixture {
        // Fixture lengths are far below MAX_JOB_LEN.
        if let Ok(j) = f.job() {
            jobs.push(j);
        }
    }
    EquivalenceChecker::new(scoring).check(strategy, &jobs, saturation, |k| {
        fixture.get(k).map_or_else(String::new, |f| f.label.clone())
    })
}
