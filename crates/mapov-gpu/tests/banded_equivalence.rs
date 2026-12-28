//! Strategy-specific tests of `gpu-banded-i32` (task 1.12): batch splitting, the buffer
//! ring, multi-dispatch jobs and capacity errors. Results are checked with the Level A
//! harness; the Level A suite proper is `tests/level_a.rs`.
//!
//! Skipped with a message when no usable Vulkan device exists (`AGENTS.md` §6.1).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stderr)]

mod common;

use common::{Rng, assert_equivalent, backend, schemes};
use mapov_align_cpu::EquivalenceChecker;
use mapov_core::{
    AlignMode, Band, ExtensionJob, ExtensionStrategy, PackedSeq, ScoringScheme, StrategyError,
};
use mapov_gpu::{BandedConfig, GpuBandedI32, MemoryMode};

const SEED: u64 = 0x6d61_706f_7667_7075; // "mapovgpu"

/// Small capacities so one batch spans many sub-batches, cycles the ring, and splits
/// jobs over several dispatches.
fn tight_config() -> BandedConfig {
    BandedConfig {
        max_jobs: 37,
        code_bytes: 8 << 10,
        scratch_bytes: 32 << 10,
        // Most unbanded jobs (up to 300 x 320 cells) still need several dispatches.
        cells_per_dispatch: 20_000,
        ring_depth: 2,
    }
}

fn random_band(rng: &mut Rng, m: usize, n: usize) -> Option<Band> {
    match rng.below(6) {
        0 => None,
        1 => Some(Band {
            // Anywhere, including bands that miss the matrix entirely.
            diagonal: rng.below(2 * (m + n) as u64 + 40) as i64 - (m as i64 + 20),
            half_width: rng.below(20) as u32,
        }),
        2 => Some(Band {
            diagonal: if rng.below(2) == 0 {
                i64::MIN
            } else {
                i64::MAX
            },
            half_width: rng.below(2) as u32 * u32::MAX,
        }),
        _ => Some(Band {
            diagonal: rng.below(9) as i64 - 4,
            half_width: rng.below(40) as u32,
        }),
    }
}

#[test]
fn sub_batches_ring_and_dispatch_splitting() {
    for memory in [MemoryMode::Auto, MemoryMode::Staged] {
        for (name, sc) in schemes() {
            if memory == MemoryMode::Staged && name != "default" {
                continue;
            }
            let Some(b) = backend(memory) else { return };
            let mut gpu = GpuBandedI32::new(b, sc, tight_config()).unwrap();
            let mut checker = EquivalenceChecker::new(sc);
            let mut rng = Rng(SEED ^ name.len() as u64);
            let mut seqs = Vec::new();
            for _ in 0..600 {
                let m = match rng.below(10) {
                    0 => rng.below(3) as usize,
                    _ => rng.below(300) as usize,
                };
                let q = rng.codes(m);
                let t = if rng.below(4) == 0 {
                    let len = rng.below(320) as usize;
                    rng.codes(len)
                } else {
                    let (l, r) = (rng.below(20) as usize, rng.below(20) as usize);
                    let mut t = rng.codes(l);
                    t.extend(rng.mutate(&q));
                    t.extend(rng.codes(r));
                    t
                };
                let mode = if rng.below(2) == 0 {
                    AlignMode::Local
                } else {
                    AlignMode::SemiGlobal
                };
                let band = random_band(&mut rng, q.len(), t.len());
                seqs.push((
                    PackedSeq::from_codes(&q).unwrap(),
                    PackedSeq::from_codes(&t).unwrap(),
                    mode,
                    band,
                ));
            }
            let jobs: Vec<_> = seqs
                .iter()
                .map(|(q, t, mode, band)| {
                    ExtensionJob::new(q.view(), t.view(), *mode, *band).unwrap()
                })
                .collect();
            assert_equivalent(&mut checker, &mut gpu, &jobs, |k| {
                format!("random job {k} (seed {SEED:#x}), scheme {name}, {memory:?}")
            });
            // The strategy is reusable: a second batch through the same ring.
            assert_equivalent(&mut checker, &mut gpu, &jobs[..100], |k| {
                format!("rerun job {k}")
            });
        }
    }
}

#[test]
fn long_unbanded_job_is_split_over_dispatches() {
    let Some(b) = backend(MemoryMode::Auto) else {
        return;
    };
    let sc = ScoringScheme::default();
    let mut gpu = GpuBandedI32::new(b, sc, BandedConfig::default()).unwrap();
    let mut checker = EquivalenceChecker::new(sc);
    let mut rng = Rng(SEED);
    let q = rng.codes(2500);
    let t = rng.mutate(&q);
    let (q, t) = (
        PackedSeq::from_codes(&q).unwrap(),
        PackedSeq::from_codes(&t).unwrap(),
    );
    // ~6.25 M cells: about 24 dispatches at the default 2^18 cells per dispatch.
    let jobs: Vec<_> = [AlignMode::Local, AlignMode::SemiGlobal]
        .map(|mode| ExtensionJob::new(q.view(), t.view(), mode, None).unwrap())
        .to_vec();
    assert_equivalent(&mut checker, &mut gpu, &jobs, |k| format!("long job {k}"));
}

#[test]
fn oversized_job_is_rejected_and_strategy_stays_usable() {
    let Some(b) = backend(MemoryMode::Auto) else {
        return;
    };
    let sc = ScoringScheme::default();
    let mut gpu = GpuBandedI32::new(b, sc, tight_config()).unwrap();
    let mut checker = EquivalenceChecker::new(sc);
    let small = PackedSeq::from_ascii(b"ACGTACGTAC").unwrap();
    let big = PackedSeq::from_codes(&vec![0; 10_000]).unwrap();
    let jobs = [
        ExtensionJob::new(small.view(), small.view(), AlignMode::Local, None).unwrap(),
        ExtensionJob::new(big.view(), big.view(), AlignMode::Local, None).unwrap(),
    ];
    let mut out = Vec::new();
    match gpu.extend_batch(&jobs, &mut out) {
        Err(StrategyError::Unsupported { job: 1, .. }) => {}
        other => panic!("expected Unsupported for job 1, got {other:?}"),
    }
    assert!(out.is_empty(), "no partial output on error");
    assert_equivalent(&mut checker, &mut gpu, &jobs[..1], |k| {
        format!("after error, job {k}")
    });
}
