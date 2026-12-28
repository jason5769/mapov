//! Tests of the Level A harness itself: it must catch every kind of difference,
//! including a silently wrapped 16-bit score (`AGENTS.md` §6.2), and print the input.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use mapov_align_cpu::{EquivalenceChecker, MismatchKind, Saturation, ScalarStrategy};
use mapov_core::{
    AlignMode, ExtensionJob, ExtensionOutcome, ExtensionStrategy, PackedSeq, ScoringScheme,
    StrategyError,
};

/// How a fake strategy distorts the reference result.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// A 16-bit kernel that wraps on overflow (the bug Level A must catch).
    WrapI16,
    /// A 16-bit kernel that reports saturation correctly.
    ReportI16,
    /// Reports saturation for every job.
    AlwaysSaturated,
    /// Off by one in the target end of job 1.
    TargetEndOffByOne,
    /// Drops the last outcome.
    MissingOutcome,
    /// Fails the batch.
    Error,
}

struct Fake {
    inner: ScalarStrategy,
    scoring: ScoringScheme,
    fault: Fault,
}

impl ExtensionStrategy for Fake {
    fn name(&self) -> &str {
        "fake"
    }

    fn extend_batch(
        &mut self,
        jobs: &[ExtensionJob<'_>],
        out: &mut Vec<ExtensionOutcome>,
    ) -> Result<(), StrategyError> {
        if self.fault == Fault::Error {
            return Err(StrategyError::Device {
                strategy: "fake".into(),
                message: "device lost".into(),
            });
        }
        for (k, job) in jobs.iter().enumerate() {
            let mut hit = self.inner.extend_one(job);
            let too_big = self.scoring.max_score(job.query().len()) > i64::from(i16::MAX);
            out.push(match self.fault {
                Fault::WrapI16 => {
                    hit.score = i32::from(hit.score as i16);
                    ExtensionOutcome::Hit(hit)
                }
                Fault::ReportI16 if too_big => ExtensionOutcome::Saturated,
                Fault::AlwaysSaturated => ExtensionOutcome::Saturated,
                Fault::TargetEndOffByOne if k == 1 => {
                    hit.target_end += 1;
                    ExtensionOutcome::Hit(hit)
                }
                _ => ExtensionOutcome::Hit(hit),
            });
        }
        if self.fault == Fault::MissingOutcome {
            out.pop();
        }
        Ok(())
    }
}

fn fake(fault: Fault) -> Fake {
    let scoring = ScoringScheme::default();
    Fake {
        inner: ScalarStrategy::new(scoring),
        scoring,
        fault,
    }
}

/// Short jobs plus one identical 40,000 bp pair whose score (40,000) exceeds `i16::MAX`.
fn seqs() -> Vec<(PackedSeq, PackedSeq)> {
    let short = |s: &[u8]| PackedSeq::from_ascii(s).unwrap();
    let long: Vec<u8> = (0..40_000u32)
        .map(|i| b"ACGT"[(i * 7 % 13 % 4) as usize])
        .collect();
    vec![
        (short(b"ACGTACGTTTGA"), short(b"GGACGTACGTTTGACC")),
        (short(b"ACGTNCGTTTGA"), short(b"ACGTACGATTGA")),
        (short(b""), short(b"ACGT")),
        (short(&long), short(&long)),
    ]
}

fn jobs(s: &[(PackedSeq, PackedSeq)]) -> Vec<ExtensionJob<'_>> {
    s.iter()
        .map(|(q, t)| {
            let band = (q.len() > 1000).then_some(mapov_core::Band {
                diagonal: 0,
                half_width: 8,
            });
            ExtensionJob::new(q.view(), t.view(), AlignMode::Local, band).unwrap()
        })
        .collect()
}

fn check(fault: Fault, saturation: Saturation) -> Result<mapov_align_cpu::Report, String> {
    let s = seqs();
    let jobs = jobs(&s);
    let mut checker = EquivalenceChecker::new(ScoringScheme::default());
    checker
        .check(&mut fake(fault), &jobs, saturation, |k| {
            format!("harness job {k}")
        })
        .map_err(|m| m.to_string())
}

#[test]
fn exact_strategy_passes() {
    let r = check(Fault::None, Saturation::Never).unwrap();
    assert_eq!((r.jobs, r.hits, r.saturated, r.alignments), (4, 4, 0, 4));
}

#[test]
fn silently_wrapped_int16_score_fails() {
    let err = check(Fault::WrapI16, Saturation::AboveLimit(i64::from(i16::MAX))).unwrap_err();
    assert!(err.contains("job 3"), "{err}");
    assert!(err.contains("score: -25536"), "wrapped score shown: {err}");
    assert!(err.contains("score: 40000"), "reference score shown: {err}");
}

#[test]
fn reported_int16_saturation_passes_only_where_allowed() {
    let r = check(
        Fault::ReportI16,
        Saturation::AboveLimit(i64::from(i16::MAX)),
    )
    .unwrap();
    assert_eq!((r.hits, r.saturated), (3, 1));
    // An exact strategy may never saturate.
    let err = check(Fault::ReportI16, Saturation::Never).unwrap_err();
    assert!(err.contains("Saturated (not allowed)"), "{err}");
    // Nor may a narrow one on a job that fits its range.
    let err = check(
        Fault::AlwaysSaturated,
        Saturation::AboveLimit(i64::from(i16::MAX)),
    )
    .unwrap_err();
    assert!(err.contains("job 0"), "{err}");
}

#[test]
fn wrong_coordinate_fails_and_prints_the_input() {
    let err = check(Fault::TargetEndOffByOne, Saturation::Never).unwrap_err();
    assert!(err.contains("job 1 (harness job 1)"), "{err}");
    assert!(err.contains("query  (12 bp) ACGTNCGTTTGA"), "{err}");
    assert!(err.contains("target (12 bp) ACGTACGATTGA"), "{err}");
    assert!(err.contains("mode Local"), "{err}");
}

#[test]
fn long_sequences_are_abbreviated_in_reports() {
    let s = seqs();
    let all = jobs(&s);
    let mut checker = EquivalenceChecker::new(ScoringScheme::default());
    let err = checker
        .check(
            &mut fake(Fault::AlwaysSaturated),
            &all[3..],
            Saturation::Never,
            |_| "long".into(),
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("(40000 bp)") && err.contains("bases omitted"),
        "{err}"
    );
}

#[test]
fn batch_level_failures_are_reported() {
    let err = check(Fault::MissingOutcome, Saturation::Never).unwrap_err();
    assert!(err.contains("3 outcomes for 4 jobs"), "{err}");
    let s = seqs();
    let jobs = jobs(&s);
    let m = EquivalenceChecker::new(ScoringScheme::default())
        .check(&mut fake(Fault::Error), &jobs, Saturation::Never, |_| {
            String::new()
        })
        .unwrap_err();
    assert!(matches!(m.kind, MismatchKind::StrategyFailed(ref e) if e.contains("device lost")));
}
