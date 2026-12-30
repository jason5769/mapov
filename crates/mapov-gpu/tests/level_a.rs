//! Level A equivalence suite for the GPU strategies (`AGENTS.md` §6.2, task 1.13).
//!
//! Pass rule: 100% identical to the CPU reference, checked by
//! [`mapov_align_cpu::EquivalenceChecker`] (outcome, saturation rule, traced alignment).
//! Any difference fails and prints the offending input. Three sources of jobs:
//!
//! 1. **Fixed edge-case fixtures** (`tests/data/pairs/`): N and all-N reads,
//!    homopolymer and dinucleotide gaps (tie-breaking), reads at target start/end,
//!    reverse complement, indels wider than the band, empty and 1 bp queries, and the
//!    int16-limit pairs whose scores cross `i16::MAX` (the exact `i32` kernel must
//!    return them as hits with the full score, never wrapped).
//! 2. **Pipeline-shaped jobs**: the fixture reads seeded against the fixture reference,
//!    both strands, exactly as the mapper builds them (plus semi-global variants).
//! 3. **Seeded `proptest`** batches of random jobs. The seed is fixed, so a failure is
//!    reproducible; shrinking reports a minimal batch. Add every failure found here to
//!    the fixture generator (`xtask/src/fixtures.rs`) as a fixed case.
//!
//! Skipped with a message when no usable Vulkan device exists (§6.1).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stderr)]

mod common;

use std::cell::RefCell;
use std::collections::BTreeMap;

use common::{assert_equivalent, backend, repo, schemes};
use mapov_align_cpu::{EquivalenceChecker, ScalarStrategy};
use mapov_core::{AlignMode, Band, ExtensionJob, PackedSeq, Read, Strand};
use mapov_gpu::{BandedConfig, GpuBandedI32, MemoryMode};
use mapov_index::{MinimizerParams, ReferenceIndex};
use mapov_io::{SeqReader, read_reference};
use mapov_seed::{SeedParams, Seeder};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngAlgorithm, TestCaseError, TestRng, TestRunner};

// ---------------------------------------------------------------- 1. edge-case fixtures

/// Pairs in `edge_pairs.tsv` order: `(id, query, target)`.
fn load_pairs() -> Vec<(String, Read, Read)> {
    let take = |f: &str| -> BTreeMap<String, Read> {
        SeqReader::open(&repo(&format!("tests/data/pairs/{f}")))
            .unwrap()
            .map(|r| {
                let r = r.unwrap();
                (r.name().to_owned(), r)
            })
            .collect()
    };
    let mut queries = take("edge_queries.fa");
    let mut targets = take("edge_targets.fa");
    let meta = std::fs::read_to_string(repo("tests/data/pairs/edge_pairs.tsv")).unwrap();
    let pairs: Vec<_> = meta
        .lines()
        .skip(1)
        .filter(|l| !l.is_empty())
        .map(|l| {
            let id = l.split('\t').next().unwrap().to_owned();
            (
                id.clone(),
                queries.remove(&id).unwrap(),
                targets.remove(&id).unwrap(),
            )
        })
        .collect();
    assert!(
        queries.is_empty() && targets.is_empty(),
        "unmatched records"
    );
    pairs
}

/// The bands of the golden file (`mapov-align-cpu/tests/level_a_pairs.rs`) plus an
/// off-centre one. The int16 pairs (up to 32,768 bp) run with one band only: their full
/// matrices are too slow for a per-commit test.
fn bands(id: &str) -> Vec<Option<Band>> {
    let band = |diagonal, half_width| {
        Some(Band {
            diagonal,
            half_width,
        })
    };
    if id.starts_with("int16_") {
        vec![band(0, 16)]
    } else {
        vec![None, band(0, 16), band(0, 32), band(0, 64), band(7, 3)]
    }
}

#[test]
fn gpu_banded_i32_matches_reference_on_edge_fixtures() {
    let pairs = load_pairs();
    assert_eq!(pairs.len(), 32);
    for memory in [MemoryMode::Auto, MemoryMode::Staged] {
        for (name, sc) in schemes() {
            // Staging changes how buffers move, not the arithmetic: one scheme suffices.
            if memory == MemoryMode::Staged && name != "default" {
                continue;
            }
            let Some(b) = backend(memory) else { return };
            let mut gpu = GpuBandedI32::new(b, sc, BandedConfig::default()).unwrap();
            let mut checker = EquivalenceChecker::new(sc);
            let mut jobs = Vec::new();
            let mut labels = Vec::new();
            for (id, q, t) in &pairs {
                for mode in [AlignMode::Local, AlignMode::SemiGlobal] {
                    for band in bands(id) {
                        jobs.push(
                            ExtensionJob::new(q.seq().view(), t.seq().view(), mode, band).unwrap(),
                        );
                        labels.push(format!("fixture pair {id}, scheme {name}, {memory:?}"));
                    }
                }
            }
            let report = assert_equivalent(&mut checker, &mut gpu, &jobs, |k| labels[k].clone());
            assert_eq!(report.hits, jobs.len(), "exact kernel: every outcome a hit");
        }
    }
}

/// The int16-limit cases are only meaningful if their scores really cross `i16::MAX`.
#[test]
fn int16_limit_fixtures_exceed_i16() {
    let pairs = load_pairs();
    let (_, sc) = schemes()[0];
    let mut oracle = ScalarStrategy::new(sc);
    let mut crossed = 0;
    for (id, q, t) in pairs.iter().filter(|p| p.0.starts_with("int16_")) {
        let job = ExtensionJob::new(
            q.seq().view(),
            t.seq().view(),
            AlignMode::Local,
            bands(id)[0],
        )
        .unwrap();
        if oracle.extend_one(&job).score > i32::from(i16::MAX) {
            crossed += 1;
        }
    }
    assert!(
        crossed >= 1,
        "no int16-limit fixture crosses i16::MAX with the default scheme"
    );
}

// ---------------------------------------------------------------- 2. pipeline-shaped jobs

/// `(name, read, reverse complement)` for every fixture read.
fn fixture_reads() -> Vec<(String, PackedSeq, PackedSeq)> {
    ["reads/edge_reads.fq", "reads/sim_se150.fq"]
        .iter()
        .flat_map(|f| SeqReader::open(&repo(&format!("tests/data/{f}"))).unwrap())
        .map(|r| {
            let r = r.unwrap();
            let rc = r.seq().reverse_complement();
            (r.name().to_owned(), r.seq().clone(), rc)
        })
        .collect()
}

#[test]
fn gpu_banded_i32_matches_reference_on_seeded_fixture_reads() {
    let contigs = read_reference(&repo("tests/data/ref/tiny_ref.fa")).unwrap();
    let index = ReferenceIndex::build(&contigs, MinimizerParams::default()).unwrap();
    let reads = fixture_reads();
    let mut seeder = Seeder::new(&index, SeedParams::default());
    let mut jobs = Vec::new();
    let mut labels = Vec::new();
    let mut cands = Vec::new();
    for (name, fwd, rc) in &reads {
        seeder.candidates(fwd.view(), &mut cands).unwrap();
        for c in &cands {
            let q = match c.strand {
                Strand::Forward => fwd.view(),
                Strand::Reverse => rc.view(),
            };
            let job = c.job(q, &index).unwrap();
            let semi =
                ExtensionJob::new(job.query(), job.target(), AlignMode::SemiGlobal, job.band())
                    .unwrap();
            let label = format!(
                "read {name} {:?} window {}..{}",
                c.strand, c.target_start, c.target_end
            );
            jobs.extend([job, semi]);
            labels.extend([label.clone(), format!("{label} (semi-global)")]);
        }
    }
    assert!(
        jobs.len() > 800,
        "seeding produced only {} jobs",
        jobs.len()
    );
    for (name, sc) in schemes().into_iter().take(2) {
        let Some(b) = backend(MemoryMode::Auto) else {
            return;
        };
        let mut gpu = GpuBandedI32::new(b, sc, BandedConfig::default()).unwrap();
        let mut checker = EquivalenceChecker::new(sc);
        assert_equivalent(&mut checker, &mut gpu, &jobs, |k| {
            format!("{}, scheme {name}", labels[k])
        });
    }
}

// ---------------------------------------------------------------- 3. seeded proptest

/// Fixed seed: every run explores the same cases, so a failure always reproduces.
const PROPTEST_SEED: [u8; 32] = *b"mapov level A proptest seed v1..";

/// One generated job, as codes (0..=3 bases, 4 = N).
#[derive(Clone, Debug)]
struct GenJob {
    query: Vec<u8>,
    target: Vec<u8>,
    local: bool,
    band: Option<(i64, u32)>,
}

fn codes(max_len: usize) -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(prop_oneof![19 => 0u8..4, 1 => Just(4u8)], 0..=max_len)
}

/// A target related to `query`: flanks around a copy with substitutions, indels and Ns.
fn related_target(query: Vec<u8>) -> impl Strategy<Value = Vec<u8>> {
    let len = query.len();
    (
        codes(24),
        prop::collection::vec((0u8..40, 0u8..4), len),
        codes(24),
    )
        .prop_map(move |(left, edits, right)| {
            let mut t = left;
            for (&c, &(op, base)) in query.iter().zip(&edits) {
                match op {
                    0 => {}                   // deletion
                    1 => t.extend([c, base]), // insertion
                    2 => t.push(base),        // substitution
                    3 => t.push(4),           // ambiguous base
                    _ => t.push(c),
                }
            }
            t.extend(right);
            t
        })
}

fn band() -> impl Strategy<Value = Option<(i64, u32)>> {
    prop_oneof![
        2 => Just(None),
        5 => (-12i64..=12, 0u32..48).prop_map(Some),
        1 => (-400i64..400, 0u32..24).prop_map(Some),
        // Extreme values must behave exactly like the CPU reference too.
        1 => (any::<i64>(), any::<u32>()).prop_map(Some),
    ]
}

fn gen_job() -> impl Strategy<Value = GenJob> {
    codes(220)
        .prop_flat_map(|q| {
            let target = prop_oneof![3 => related_target(q.clone()), 1 => codes(240)];
            (Just(q), target, any::<bool>(), band())
        })
        .prop_map(|(query, target, local, band)| GenJob {
            query,
            target,
            local,
            band,
        })
}

#[test]
fn gpu_banded_i32_matches_reference_on_seeded_proptest() {
    for (name, sc, cases) in [
        ("default", schemes()[0].1, 256),
        ("match2", schemes()[1].1, 96),
        ("extreme", schemes()[2].1, 96),
    ] {
        let Some(b) = backend(MemoryMode::Auto) else {
            return;
        };
        // Small capacities so generated batches also cross sub-batch boundaries.
        let config = BandedConfig {
            max_jobs: 7,
            ..BandedConfig::default()
        };
        let gpu = RefCell::new(GpuBandedI32::new(b, sc, config).unwrap());
        let checker = RefCell::new(EquivalenceChecker::new(sc));
        let runner_config = Config {
            cases,
            failure_persistence: None,
            rng_algorithm: RngAlgorithm::ChaCha,
            ..Config::default()
        };
        let mut runner = TestRunner::new_with_rng(
            runner_config,
            TestRng::from_seed(RngAlgorithm::ChaCha, &PROPTEST_SEED),
        );
        let result = runner.run(&prop::collection::vec(gen_job(), 1..=24), |batch| {
            let seqs: Vec<_> = batch
                .iter()
                .map(|g| {
                    (
                        PackedSeq::from_codes(&g.query).unwrap(),
                        PackedSeq::from_codes(&g.target).unwrap(),
                    )
                })
                .collect();
            let jobs: Vec<_> = seqs
                .iter()
                .zip(&batch)
                .map(|((q, t), g)| {
                    let mode = if g.local {
                        AlignMode::Local
                    } else {
                        AlignMode::SemiGlobal
                    };
                    let band = g.band.map(|(diagonal, half_width)| Band {
                        diagonal,
                        half_width,
                    });
                    ExtensionJob::new(q.view(), t.view(), mode, band).unwrap()
                })
                .collect();
            checker
                .borrow_mut()
                .check(
                    &mut *gpu.borrow_mut(),
                    &jobs,
                    mapov_align_cpu::Saturation::Never,
                    |k| format!("proptest job {k}, scheme {name}"),
                )
                .map(|_| ())
                .map_err(|m| TestCaseError::fail(m.to_string()))
        });
        if let Err(e) = result {
            panic!(
                "proptest failed (scheme {name}, seed {:?}); add the case to the fixtures:\n{e}",
                std::str::from_utf8(&PROPTEST_SEED).unwrap()
            );
        }
    }
}

/// The built-in on-device self-test (the validate step of calibration, §4.4) passes for
/// the real kernel, in both memory modes and for every scheme; this is what `mapov map`
/// runs before trusting a GPU.
#[test]
fn gpu_banded_i32_passes_the_builtin_self_test() {
    for memory in [MemoryMode::Unified, MemoryMode::Staged] {
        for (name, sc) in schemes() {
            let Some(b) = backend(memory) else { continue };
            let mut gpu = GpuBandedI32::new(b, sc, BandedConfig::default()).unwrap();
            let r = mapov_align_cpu::self_test(&mut gpu, sc, mapov_align_cpu::Saturation::Never)
                .unwrap_or_else(|m| panic!("{memory:?} {name}: {m}"));
            assert_eq!(r.hits, r.jobs);
        }
    }
}
