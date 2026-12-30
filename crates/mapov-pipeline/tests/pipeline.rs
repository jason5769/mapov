//! Pipeline behaviour: determinism across threads and chunk sizes, input order, bounded
//! memory, accelerator fallbacks, and clean error propagation (`AGENTS.md` §2, §4.2).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use mapov_align_cpu::{ScalarStrategy, Tracer, estimate_mapq};
use mapov_core::{
    Alignment, ExtensionJob, ExtensionOutcome, ExtensionStrategy, Read, RecordWriter,
    ScoringScheme, StrategyError,
};
use mapov_index::{MinimizerParams, ReferenceIndex};
use mapov_io::{InputError, ProgramInfo, SamWriter, SeqReader, read_reference};
use mapov_pipeline::{Engines, PipelineConfig, PipelineError, run};

fn data(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data")
        .join(rel)
}

fn index() -> ReferenceIndex {
    let contigs = read_reference(&data("ref/tiny_ref.fa")).unwrap();
    ReferenceIndex::build(&contigs, MinimizerParams::default()).unwrap()
}

fn reads() -> Vec<Read> {
    ["reads/sim_se150.fq", "reads/edge_reads.fq"]
        .iter()
        .flat_map(|f| SeqReader::open(&data(f)).unwrap())
        .map(Result::unwrap)
        .collect()
}

fn engines(accelerator: Option<Box<dyn ExtensionStrategy>>) -> Engines {
    let sc = ScoringScheme::default();
    Engines {
        cpu: Box::new(move || Box::new(ScalarStrategy::new(sc))),
        accelerator,
        traceback: Box::new(move || Box::new(Tracer::new(sc))),
        mapq: Box::new(move |best, second| estimate_mapq(best, second, &sc)),
    }
}

/// Runs the pipeline into SAM bytes.
fn sam(
    index: &ReferenceIndex,
    reads: Vec<Read>,
    config: &PipelineConfig,
    accelerator: Option<Box<dyn ExtensionStrategy>>,
) -> Result<(Vec<u8>, mapov_pipeline::PipelineStats), PipelineError> {
    let program = ProgramInfo {
        version: "test".into(),
        command_line: None,
    };
    let mut w = SamWriter::new(Vec::new(), index.contigs(), &program).unwrap();
    let stats = run(
        index,
        reads.into_iter().map(Ok::<_, InputError>),
        &mut w,
        config,
        engines(accelerator),
    )?;
    Ok((w.into_inner(), stats))
}

fn config(threads: usize, chunk_reads: usize) -> PipelineConfig {
    PipelineConfig {
        threads,
        chunk_reads,
        ..PipelineConfig::default()
    }
}

#[test]
fn output_is_identical_for_any_threads_and_chunk_size() {
    let index = index();
    let (reference, stats) = sam(&index, reads(), &config(1, 4096), None).unwrap();
    assert_eq!(stats.reads, 438, "420 simulated + 18 edge reads");
    assert!(stats.mapped >= 400, "{stats:?}");
    for (threads, chunk) in [(4, 4096), (4, 7), (3, 1), (8, 50)] {
        let (out, s) = sam(&index, reads(), &config(threads, chunk), None).unwrap();
        assert!(out == reference, "threads {threads} chunk {chunk} differ");
        assert_eq!(
            (s.reads, s.mapped, s.jobs),
            (stats.reads, stats.mapped, stats.jobs)
        );
    }
}

#[test]
fn records_follow_input_order() {
    let index = index();
    let input = reads();
    let names: Vec<String> = input.iter().map(|r| r.name().to_owned()).collect();
    let (out, _) = sam(&index, input, &config(4, 3), None).unwrap();
    let written: Vec<String> = String::from_utf8(out)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('@'))
        .map(|l| l.split('\t').next().unwrap().to_owned())
        .collect();
    assert_eq!(written, names);
}

/// Counts reads handed out by the input and written by the writer, and remembers the
/// largest gap between them: everything in between is held in memory somewhere.
#[derive(Default)]
struct Gauge {
    produced: AtomicU64,
    written: AtomicU64,
    peak: AtomicU64,
}

struct CountingWriter(Arc<Gauge>);

impl RecordWriter for CountingWriter {
    type Error = std::io::Error;
    fn write_record(&mut self, _: &Read, _: Option<&Alignment>) -> Result<(), Self::Error> {
        let g = &self.0;
        let written = g.written.fetch_add(1, Ordering::SeqCst) + 1;
        let held = g.produced.load(Ordering::SeqCst).saturating_sub(written);
        g.peak.fetch_max(held, Ordering::SeqCst);
        Ok(())
    }
    fn finish(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[test]
fn memory_is_bounded_by_configuration_not_input_size() {
    let index = index();
    let pool = reads();
    let cfg = PipelineConfig {
        threads: 3,
        chunk_reads: 16,
        chunks_in_flight: Some(4),
        ..PipelineConfig::default()
    };
    // Bound: the chunks holding tickets, plus the one the reader is filling.
    let bound = (cfg.chunks_in_flight.unwrap() as u64 + 1) * cfg.chunk_reads as u64;
    let mut peaks = Vec::new();
    for total in [500u64, 5_000] {
        let gauge = Arc::new(Gauge::default());
        let g = Arc::clone(&gauge);
        let pool = pool.clone();
        let input = (0..total).map(move |i| {
            g.produced.fetch_add(1, Ordering::SeqCst);
            Ok::<_, InputError>(pool[(i % pool.len() as u64) as usize].clone())
        });
        let mut w = CountingWriter(Arc::clone(&gauge));
        let stats = run(&index, input, &mut w, &cfg, engines(None)).unwrap();
        assert_eq!(stats.reads, total);
        let peak = gauge.peak.load(Ordering::SeqCst);
        assert!(peak <= bound, "{total} reads: {peak} held > bound {bound}");
        peaks.push(peak);
    }
    // Ten times the input must not mean more reads in memory.
    assert!(peaks[1] <= bound && peaks[0] <= bound, "{peaks:?}");
}

/// A fake accelerator wrapping the CPU reference with a fault.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    SaturateEveryThird,
    DeviceFailure,
    UnsupportedBatch,
    WrongScore,
}

struct FakeAccelerator {
    inner: ScalarStrategy,
    fault: Fault,
}

impl ExtensionStrategy for FakeAccelerator {
    fn name(&self) -> &str {
        "fake-accelerator"
    }
    fn extend_batch(
        &mut self,
        jobs: &[ExtensionJob<'_>],
        out: &mut Vec<ExtensionOutcome>,
    ) -> Result<(), StrategyError> {
        match self.fault {
            Fault::DeviceFailure => Err(StrategyError::Device {
                strategy: "fake-accelerator".into(),
                message: "device lost".into(),
            }),
            Fault::UnsupportedBatch => Err(StrategyError::Unsupported {
                strategy: "fake-accelerator".into(),
                job: 0,
                reason: "too long".into(),
            }),
            Fault::SaturateEveryThird | Fault::WrongScore => {
                for (k, job) in jobs.iter().enumerate() {
                    let mut hit = self.inner.extend_one(job);
                    out.push(match self.fault {
                        Fault::SaturateEveryThird if k % 3 == 0 => ExtensionOutcome::Saturated,
                        Fault::WrongScore => {
                            hit.score += 1;
                            ExtensionOutcome::Hit(hit)
                        }
                        _ => ExtensionOutcome::Hit(hit),
                    });
                }
                Ok(())
            }
        }
    }
}

fn fake(fault: Fault) -> Option<Box<dyn ExtensionStrategy>> {
    Some(Box::new(FakeAccelerator {
        inner: ScalarStrategy::new(ScoringScheme::default()),
        fault,
    }))
}

#[test]
fn accelerator_fallbacks_keep_output_identical() {
    let index = index();
    let (reference, _) = sam(&index, reads(), &config(2, 64), None).unwrap();

    let (out, s) = sam(
        &index,
        reads(),
        &config(2, 64),
        fake(Fault::SaturateEveryThird),
    )
    .unwrap();
    assert!(out == reference);
    assert!(s.reruns > 0 && s.accelerator_jobs == s.jobs, "{s:?}");
    assert!(!s.accelerator_disabled);

    let (out, s) = sam(&index, reads(), &config(2, 64), fake(Fault::DeviceFailure)).unwrap();
    assert!(out == reference);
    assert!(
        s.accelerator_disabled && s.accelerator_jobs == 0 && s.cpu_jobs == s.jobs,
        "{s:?}"
    );

    let (out, s) = sam(
        &index,
        reads(),
        &config(2, 64),
        fake(Fault::UnsupportedBatch),
    )
    .unwrap();
    assert!(out == reference);
    assert!(!s.accelerator_disabled && s.cpu_jobs == s.jobs, "{s:?}");
}

#[test]
fn a_wrong_accelerator_result_is_caught_by_traceback() {
    let index = index();
    let err = sam(&index, reads(), &config(2, 64), fake(Fault::WrongScore)).unwrap_err();
    assert!(
        matches!(&err, PipelineError::Traceback { message, .. } if message.contains("differs from the CPU reference")),
        "{err}"
    );
}

#[test]
fn input_errors_stop_the_run_without_hanging() {
    let index = index();
    let pool = reads();
    for threads in [1, 4] {
        let input = (0..2_000usize).map(|i| {
            if i == 1_234 {
                Err(std::io::Error::other("disk on fire"))
            } else {
                Ok(pool[i % pool.len()].clone())
            }
        });
        let mut w = CountingWriter(Arc::default());
        let cfg = config(threads, 10);
        let err = run(&index, input, &mut w, &cfg, engines(None)).unwrap_err();
        assert!(
            matches!(&err, PipelineError::Input(e) if e.to_string() == "disk on fire"),
            "{err}"
        );
    }
}

struct FailingWriter(u32);

impl RecordWriter for FailingWriter {
    type Error = std::io::Error;
    fn write_record(&mut self, _: &Read, _: Option<&Alignment>) -> Result<(), Self::Error> {
        self.0 += 1;
        if self.0 == 100 {
            return Err(std::io::Error::other("disk full"));
        }
        Ok(())
    }
    fn finish(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[test]
fn writer_errors_stop_the_run_without_hanging() {
    let index = index();
    let pool = reads();
    let input = (0..5_000usize).map(|i| Ok::<_, InputError>(pool[i % pool.len()].clone()));
    let err = run(
        &index,
        input,
        &mut FailingWriter(0),
        &config(4, 8),
        engines(None),
    )
    .unwrap_err();
    assert!(
        matches!(&err, PipelineError::Output(e) if e.to_string() == "disk full"),
        "{err}"
    );
}

#[test]
fn invalid_configuration_is_rejected() {
    let index = index();
    for cfg in [config(0, 10), config(1, 0)] {
        let mut w = CountingWriter(Arc::default());
        let err = run(
            &index,
            std::iter::empty::<Result<Read, InputError>>(),
            &mut w,
            &cfg,
            engines(None),
        )
        .unwrap_err();
        assert!(matches!(err, PipelineError::Config(_)));
    }
}

#[test]
fn empty_input_writes_nothing() {
    let index = index();
    let (out, s) = sam(&index, Vec::new(), &config(2, 10), None).unwrap();
    assert_eq!(s.reads, 0);
    assert!(
        String::from_utf8(out)
            .unwrap()
            .lines()
            .all(|l| l.starts_with('@'))
    );
}
