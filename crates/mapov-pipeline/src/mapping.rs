//! The mapping pipeline (`AGENTS.md` §4.2): reader → workers (seed, extend, finalize) →
//! ordered writer, connected by bounded channels.
//!
//! ```text
//!  reader thread ──chunks──▶ worker threads ──records──▶ writer (calling thread)
//!        ▲                    seed → extend → traceback → MAPQ          │
//!        └──────────────────── tickets (chunks in flight) ◀─────────────┘
//! ```
//!
//! * **Bounded memory** (§2.2): reads move in chunks of [`PipelineConfig::chunk_reads`].
//!   The reader needs a ticket per chunk and the writer returns it only after writing
//!   that chunk, so at most [`PipelineConfig::chunks_in_flight`] chunks exist at once,
//!   wherever they are (channels, workers, or the writer's reorder buffer), however
//!   large the input and however unevenly workers progress.
//! * **Ordered, deterministic output** (§2.1): chunks are numbered by the reader and
//!   written strictly in that order. Every extension strategy returns identical results
//!   (Level A), and per-read decisions depend only on that read's candidates, so the
//!   output is byte-identical for any thread count, chunk size or device.
//! * **CPU always works** (§4.2): each worker owns a CPU strategy. An accelerator (GPU)
//!   strategy, if any, is shared by the workers; a saturated job is re-run on the CPU,
//!   a batch it cannot run goes to the CPU, and a device failure disables it for the
//!   rest of the run with a warning.
//!
//! The pipeline depends only on traits ([`ExtensionStrategy`], [`Traceback`],
//! [`RecordWriter`]); concrete types are injected by `mapov-cli` (DIP, §3).

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex, MutexGuard};

use mapov_core::{
    Alignment, ContigId, ExtensionJob, ExtensionOutcome, ExtensionStrategy, JobError, PackedSeq,
    Read, RecordWriter, RefPos, Strand, StrategyError, Traceback,
};
use mapov_index::ReferenceIndex;
use mapov_seed::{Candidate, SeedError, SeedParams, Seeder};

/// Pipeline parameters. Defaults suit short reads on a small reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineConfig {
    /// Worker threads (`>= 1`).
    pub threads: usize,
    /// Reads per chunk, the unit of work and of ordering (`>= 1`). Larger chunks give
    /// the accelerator bigger batches; memory grows with `chunk_reads × chunks_in_flight`.
    pub chunk_reads: usize,
    /// Most chunks alive at once; `None` = `2 × threads + 2`.
    pub chunks_in_flight: Option<usize>,
    /// Seeding and chaining.
    pub seed: SeedParams,
    /// Minimum alignment score for a read to be reported as mapped (`>= 1`; BWA-MEM's
    /// `-T` default is 30).
    pub min_score: i32,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            threads: 1,
            chunk_reads: 4096,
            chunks_in_flight: None,
            seed: SeedParams::default(),
            min_score: 30,
        }
    }
}

impl PipelineConfig {
    fn validate(&self) -> Result<usize, PipelineError> {
        if self.threads == 0 || self.chunk_reads == 0 || self.min_score < 1 {
            return Err(PipelineError::Config(format!(
                "threads, chunk_reads and min_score must be >= 1 (got {}, {}, {})",
                self.threads, self.chunk_reads, self.min_score
            )));
        }
        let in_flight = self.chunks_in_flight.unwrap_or(2 * self.threads + 2).max(1);
        Ok(in_flight)
    }
}

/// Builds one CPU strategy per worker.
pub type StrategyFactory = Box<dyn Fn() -> Box<dyn ExtensionStrategy> + Send + Sync>;
/// Builds one traceback engine per worker.
pub type TracebackFactory = Box<dyn Fn() -> Box<dyn Traceback> + Send + Sync>;
/// MAPQ from the best and second-best scores of a read.
pub type MapqFn = Box<dyn Fn(i32, Option<i32>) -> u8 + Send + Sync>;

/// The concrete components, chosen by the composition root.
pub struct Engines {
    /// Exact CPU strategy, one instance per worker; also the fallback for the
    /// accelerator.
    pub cpu: StrategyFactory,
    /// Optional shared accelerator strategy (a GPU), validated beforehand (§4.4).
    pub accelerator: Option<Box<dyn ExtensionStrategy>>,
    /// Traceback for the finalizer.
    pub traceback: TracebackFactory,
    /// MAPQ model.
    pub mapq: MapqFn,
}

/// What a run did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PipelineStats {
    /// Reads written.
    pub reads: u64,
    /// Reads written as mapped.
    pub mapped: u64,
    /// Extension jobs run.
    pub jobs: u64,
    /// Jobs computed by the accelerator.
    pub accelerator_jobs: u64,
    /// Jobs computed by CPU strategies (including re-runs).
    pub cpu_jobs: u64,
    /// Jobs the accelerator reported as saturated, re-run on the CPU.
    pub reruns: u64,
    /// Whether the accelerator was disabled after a device failure.
    pub accelerator_disabled: bool,
}

/// Errors that stop a run.
#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    /// The read source failed (I/O or malformed input).
    #[error("{0}")]
    Input(Box<dyn std::error::Error + Send + Sync>),
    /// The writer failed.
    #[error("{0}")]
    Output(Box<dyn std::error::Error + Send + Sync>),
    /// Seeding failed (corrupt index).
    #[error(transparent)]
    Seed(#[from] SeedError),
    /// The CPU strategy failed.
    #[error(transparent)]
    Strategy(#[from] StrategyError),
    /// Traceback rejected a result or failed.
    #[error("read '{read}': traceback failed: {message}")]
    Traceback {
        /// Read name.
        read: String,
        /// Cause.
        message: String,
    },
    /// Invalid parameters.
    #[error("invalid pipeline configuration: {0}")]
    Config(String),
    /// A worker panicked or a stage stopped unexpectedly (a bug).
    #[error("internal pipeline error: {0}")]
    Internal(String),
}

/// State shared by all workers.
struct Shared {
    accelerator: Option<Mutex<Box<dyn ExtensionStrategy>>>,
    accelerator_ok: AtomicBool,
    mapq: MapqFn,
    min_score: i32,
    jobs: AtomicU64,
    accelerator_jobs: AtomicU64,
    cpu_jobs: AtomicU64,
    reruns: AtomicU64,
}

impl Shared {
    fn disable_accelerator(&self, why: &str) {
        if self.accelerator_ok.swap(false, Ordering::SeqCst) {
            tracing::warn!("accelerator disabled, continuing on the CPU: {why}");
        }
    }
}

/// Per-thread state of a worker.
struct Worker<'i> {
    index: &'i ReferenceIndex,
    seeder: Seeder<'i>,
    cpu: Box<dyn ExtensionStrategy>,
    traceback: Box<dyn Traceback>,
    shared: &'i Shared,
    candidates: Vec<Candidate>,
}

/// Same placement = same contig, strand and alignment end on the contig. Overlapping
/// candidate windows of one locus must not count as a second placement (MAPQ).
type Placement = (ContigId, Strand, u64);

impl Worker<'_> {
    /// Maps one chunk; returns its records in input order.
    fn process(
        &mut self,
        reads: Vec<Read>,
    ) -> Result<Vec<(Read, Option<Alignment>)>, PipelineError> {
        // Seed every read; keep reverse complements only where needed.
        let mut cands: Vec<Vec<Candidate>> = Vec::with_capacity(reads.len());
        let mut rcs: Vec<Option<PackedSeq>> = Vec::with_capacity(reads.len());
        for read in &reads {
            self.seeder
                .candidates(read.seq().view(), &mut self.candidates)?;
            let rc = self
                .candidates
                .iter()
                .any(|c| c.strand == Strand::Reverse)
                .then(|| read.seq().reverse_complement());
            cands.push(self.candidates.clone());
            rcs.push(rc);
        }

        // One extension batch for the whole chunk (large batches suit accelerators).
        let mut jobs: Vec<ExtensionJob<'_>> = Vec::new();
        let mut owner: Vec<(usize, usize)> = Vec::new();
        for (r, read) in reads.iter().enumerate() {
            for (k, c) in cands[r].iter().enumerate() {
                let query = match (c.strand, &rcs[r]) {
                    (Strand::Forward, _) => read.seq().view(),
                    (Strand::Reverse, Some(rc)) => rc.view(),
                    (Strand::Reverse, None) => {
                        return Err(PipelineError::Internal("missing reverse complement".into()));
                    }
                };
                match c.job(query, self.index) {
                    Ok(job) => {
                        jobs.push(job);
                        owner.push((r, k));
                    }
                    Err(SeedError::Job(JobError::TooLong { len, .. })) => {
                        tracing::warn!(
                            "read '{}': {len} bases exceed the extension job limit; left unmapped",
                            read.name()
                        );
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        }
        let outcomes = self.extend(&jobs)?;

        // Per read: best candidate (first wins ties: candidates come in deterministic
        // order), second-best score at a different placement, then traceback.
        let mut alignments: Vec<Option<Alignment>> = vec![None; reads.len()];
        let mut i = 0;
        while i < owner.len() {
            let r = owner[i].0;
            let mut end = i;
            while end < owner.len() && owner[end].0 == r {
                end += 1;
            }
            let mut scored: Vec<(i32, Placement, usize)> = Vec::with_capacity(end - i);
            for j in i..end {
                let ExtensionOutcome::Hit(hit) = outcomes[j] else {
                    return Err(PipelineError::Internal(
                        "saturated outcome after CPU re-run".into(),
                    ));
                };
                let c = &cands[r][owner[j].1];
                scored.push((
                    hit.score,
                    (
                        c.contig,
                        c.strand,
                        c.target_start + u64::from(hit.target_end),
                    ),
                    j,
                ));
            }
            let mut best = scored[0];
            for s in &scored[1..] {
                if s.0 > best.0 {
                    best = *s;
                }
            }
            let second = scored.iter().filter(|s| s.1 != best.1).map(|s| s.0).max();
            if best.0 >= self.shared.min_score {
                let j = best.2;
                let ExtensionOutcome::Hit(hit) = outcomes[j] else {
                    return Err(PipelineError::Internal("unreachable outcome".into()));
                };
                let read = &reads[r];
                let seg =
                    self.traceback
                        .trace(&jobs[j], &hit)
                        .map_err(|e| PipelineError::Traceback {
                            read: read.name().to_owned(),
                            message: e.to_string(),
                        })?;
                let c = &cands[r][owner[j].1];
                // Read lengths are bounded by MAX_JOB_LEN (2^20) once a job exists.
                alignments[r] = Some(Alignment {
                    contig: c.contig,
                    pos: RefPos(c.target_start + u64::from(seg.target_start)),
                    strand: c.strand,
                    mapq: (self.shared.mapq)(best.0, second),
                    cigar: seg.cigar_with_clips(read.len() as u32),
                    score: seg.score,
                    edit_distance: seg.edit_distance,
                });
            }
            i = end;
        }
        drop(jobs);
        Ok(reads.into_iter().zip(alignments).collect())
    }

    /// Runs a batch on the accelerator if it is usable, else on this worker's CPU
    /// strategy; saturated accelerator results are re-run on the CPU.
    fn extend(
        &mut self,
        jobs: &[ExtensionJob<'_>],
    ) -> Result<Vec<ExtensionOutcome>, PipelineError> {
        let shared = self.shared;
        let n = jobs.len() as u64;
        shared.jobs.fetch_add(n, Ordering::Relaxed);
        let mut out = Vec::with_capacity(jobs.len());
        if jobs.is_empty() {
            return Ok(out);
        }
        let mut done = false;
        if let Some(acc) = &shared.accelerator
            && shared.accelerator_ok.load(Ordering::SeqCst)
        {
            match lock(acc) {
                Some(mut strategy) => match strategy.extend_batch(jobs, &mut out) {
                    Ok(()) if out.len() == jobs.len() => done = true,
                    Ok(()) => shared.disable_accelerator("wrong number of results"),
                    // One job exceeds what it can run: this batch goes to the CPU.
                    Err(e @ StrategyError::Unsupported { .. }) => {
                        tracing::debug!("{e}; batch runs on the CPU");
                    }
                    Err(e) => shared.disable_accelerator(&e.to_string()),
                },
                None => shared.disable_accelerator("a worker panicked while using it"),
            }
        }
        if done {
            shared.accelerator_jobs.fetch_add(n, Ordering::Relaxed);
            let mut single = Vec::with_capacity(1);
            for (k, outcome) in out.iter_mut().enumerate() {
                if *outcome == ExtensionOutcome::Saturated {
                    single.clear();
                    self.cpu.extend_batch(&jobs[k..=k], &mut single)?;
                    *outcome = single.first().copied().ok_or_else(|| {
                        PipelineError::Internal("CPU strategy returned no result".into())
                    })?;
                    shared.reruns.fetch_add(1, Ordering::Relaxed);
                    shared.cpu_jobs.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            out.clear();
            self.cpu.extend_batch(jobs, &mut out)?;
            shared.cpu_jobs.fetch_add(n, Ordering::Relaxed);
        }
        if out.len() != jobs.len() || out.contains(&ExtensionOutcome::Saturated) {
            return Err(PipelineError::Internal(format!(
                "strategy '{}' must return one exact result per job",
                self.cpu.name()
            )));
        }
        Ok(out)
    }
}

fn lock<T: ?Sized>(m: &Mutex<Box<T>>) -> Option<MutexGuard<'_, Box<T>>> {
    m.lock().ok()
}

/// Messages to the writer.
enum Message {
    Chunk(u64, Vec<(Read, Option<Alignment>)>),
    /// The reader finished after this many chunks.
    InputDone(u64),
    Failed(PipelineError),
}

fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

/// Maps every read from `reads` against `index` and writes one record per read to
/// `writer`, in input order. Returns after the writer is finished.
pub fn run<I, E, W>(
    index: &ReferenceIndex,
    reads: I,
    writer: &mut W,
    config: &PipelineConfig,
    engines: Engines,
) -> Result<PipelineStats, PipelineError>
where
    I: Iterator<Item = Result<Read, E>> + Send,
    E: std::error::Error + Send + Sync + 'static,
    W: RecordWriter,
{
    let in_flight = config.validate()?;
    let Engines {
        cpu,
        accelerator,
        traceback,
        mapq,
    } = engines;
    let shared = Shared {
        accelerator: accelerator.map(Mutex::new),
        accelerator_ok: AtomicBool::new(true),
        mapq,
        min_score: config.min_score,
        jobs: AtomicU64::new(0),
        accelerator_jobs: AtomicU64::new(0),
        cpu_jobs: AtomicU64::new(0),
        reruns: AtomicU64::new(0),
    };

    let (ticket_tx, ticket_rx) = sync_channel::<()>(in_flight);
    for _ in 0..in_flight {
        // Capacity is `in_flight`, so these never block or fail.
        let _ = ticket_tx.send(());
    }
    let (work_tx, work_rx) = sync_channel::<(u64, Vec<Read>)>(config.threads);
    // Owned by the workers only: when the last one exits, the receiver is dropped and a
    // reader blocked on a full work channel gets an error instead of waiting forever.
    let work_rx = Arc::new(Mutex::new(work_rx));
    let (msg_tx, msg_rx) = sync_channel::<Message>(in_flight + config.threads);
    let chunk_reads = config.chunk_reads;

    std::thread::scope(|s| {
        // Reader.
        let reader_tx = msg_tx.clone();
        s.spawn(move || {
            let mut reads = reads;
            let mut seq = 0u64;
            loop {
                if ticket_rx.recv().is_err() {
                    return; // writer stopped
                }
                let mut chunk = Vec::with_capacity(chunk_reads);
                let mut finished = false;
                while chunk.len() < chunk_reads {
                    match catch_unwind(AssertUnwindSafe(|| reads.next())) {
                        Ok(Some(Ok(read))) => chunk.push(read),
                        Ok(Some(Err(e))) => {
                            let _ =
                                reader_tx.send(Message::Failed(PipelineError::Input(Box::new(e))));
                            return;
                        }
                        Ok(None) => {
                            finished = true;
                            break;
                        }
                        Err(p) => {
                            let _ = reader_tx.send(Message::Failed(PipelineError::Internal(
                                format!("reader panicked: {}", panic_message(&*p)),
                            )));
                            return;
                        }
                    }
                }
                if !chunk.is_empty() {
                    if work_tx.send((seq, chunk)).is_err() {
                        return;
                    }
                    seq += 1;
                }
                if finished {
                    let _ = reader_tx.send(Message::InputDone(seq));
                    return;
                }
            }
        });

        // Workers.
        for _ in 0..config.threads {
            let tx = msg_tx.clone();
            let work_rx = Arc::clone(&work_rx);
            let (shared, cpu, traceback) = (&shared, &cpu, &traceback);
            let seed = config.seed;
            s.spawn(move || {
                let mut worker = Worker {
                    index,
                    seeder: Seeder::new(index, seed),
                    cpu: cpu(),
                    traceback: traceback(),
                    shared,
                    candidates: Vec::new(),
                };
                loop {
                    let next = match work_rx.lock() {
                        Ok(rx) => rx.recv(),
                        Err(_) => return,
                    };
                    let Ok((seq, chunk)) = next else { return };
                    let msg = match catch_unwind(AssertUnwindSafe(|| worker.process(chunk))) {
                        Ok(Ok(records)) => Message::Chunk(seq, records),
                        Ok(Err(e)) => Message::Failed(e),
                        Err(p) => Message::Failed(PipelineError::Internal(format!(
                            "worker panicked: {}",
                            panic_message(&*p)
                        ))),
                    };
                    let failed = matches!(msg, Message::Failed(_));
                    if tx.send(msg).is_err() || failed {
                        return;
                    }
                }
            });
        }
        drop(msg_tx);
        drop(work_rx);

        // Writer (this thread): restore input order.
        let mut stats = PipelineStats::default();
        let result = (|| {
            let mut pending: BTreeMap<u64, Vec<(Read, Option<Alignment>)>> = BTreeMap::new();
            let mut next = 0u64;
            let mut total = None;
            while total != Some(next) {
                match msg_rx.recv() {
                    Ok(Message::Chunk(seq, records)) => {
                        pending.insert(seq, records);
                    }
                    Ok(Message::InputDone(n)) => total = Some(n),
                    Ok(Message::Failed(e)) => return Err(e),
                    Err(_) => {
                        return Err(PipelineError::Internal(
                            "a pipeline stage stopped early".into(),
                        ));
                    }
                }
                while let Some(records) = pending.remove(&next) {
                    for (read, alignment) in &records {
                        writer
                            .write_record(read, alignment.as_ref())
                            .map_err(|e| PipelineError::Output(Box::new(e)))?;
                        stats.reads += 1;
                        stats.mapped += u64::from(alignment.is_some());
                    }
                    next += 1;
                    // Returning the ticket lets the reader start another chunk.
                    let _ = ticket_tx.send(());
                }
            }
            writer
                .finish()
                .map_err(|e| PipelineError::Output(Box::new(e)))
        })();
        // Unblock and stop the other stages (on error; no-op after success).
        drop(msg_rx);
        drop(ticket_tx);
        result.map(|()| stats)
    })
    .map(|mut stats| {
        stats.jobs = shared.jobs.load(Ordering::Relaxed);
        stats.accelerator_jobs = shared.accelerator_jobs.load(Ordering::Relaxed);
        stats.cpu_jobs = shared.cpu_jobs.load(Ordering::Relaxed);
        stats.reruns = shared.reruns.load(Ordering::Relaxed);
        stats.accelerator_disabled =
            shared.accelerator.is_some() && !shared.accelerator_ok.load(Ordering::SeqCst);
        stats
    })
}
