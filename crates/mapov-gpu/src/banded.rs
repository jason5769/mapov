//! First GPU extension strategy (task 1.12): banded Gotoh, exact `i32`, one GPU
//! invocation per job ("inter-task"). Kernel: `shaders/banded_i32.comp`.
//!
//! Written against [`GpuBackend`] only (DIP): it runs unchanged on any backend.
//!
//! # Batch flow
//!
//! `extend_batch` cuts the jobs into **sub-batches** that fit the fixed buffer capacities
//! of [`BandedConfig`], so device memory is bounded by configuration, never by input
//! size (`AGENTS.md` §2.2). Each sub-batch takes a buffer set from a [`BufferRing`]: the
//! CPU packs sub-batch N+1 while the GPU computes sub-batch N (§4.3).
//!
//! A sub-batch whose longest job exceeds [`BandedConfig::cells_per_dispatch`] cells per
//! invocation is run as several dispatches over consecutive row ranges (§4.5, driver
//! timeouts); the DP row state stays on the device in a scratch buffer between them.
//!
//! # Exactness
//!
//! Scores are `i32` with the same `NEG_INF` normalization as the CPU reference, so this
//! strategy never saturates: every outcome is [`ExtensionOutcome::Hit`], identical to
//! `cpu-scalar-i32` (§2.1, enforced by `tests/banded_equivalence.rs`).

use std::ops::Range;

use mapov_core::{
    ExtensionHit, ExtensionJob, ExtensionOutcome, ExtensionStrategy, NtCode, Requirements,
    ScoringScheme, StrategyError, StrategyRequirements,
};

use crate::backend::{Access, GpuBackend, GpuError, HostBuffer, KernelDesc, Submission};
use crate::ring::BufferRing;
use crate::shaders::BANDED_I32;

/// Name used in logs, the calibration cache and `--strategy`.
pub const BANDED_I32_NAME: &str = "gpu-banded-i32";

/// Invocations per workgroup; every Vulkan 1.1 device supports at least 128.
const WORKGROUP: u32 = 64;
/// `u32` words per job record (`struct Job` in the shader).
const JOB_WORDS: usize = 8;
const JOB_BYTES: usize = JOB_WORDS * 4;
/// One `ivec4` per job.
const RESULT_BYTES: usize = 16;
/// `job_count`, `row_begin`, `row_end`.
const PUSH_BYTES: u32 = 12;
/// Binding order of the kernel: jobs, codes, results, scratch.
const BINDINGS: [Access; 4] = [
    Access::Read,
    Access::Read,
    Access::ReadWrite,
    Access::Scratch,
];
const MODE_LOCAL: u32 = 0;
const MODE_SEMI_GLOBAL: u32 = 1;

/// Capacities of one buffer set. Device memory used is about
/// `ring_depth × (code_bytes + scratch_bytes + max_jobs × 48)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BandedConfig {
    /// Most jobs per sub-batch.
    pub max_jobs: u32,
    /// Bytes for query and target codes per sub-batch (one byte per base). A job needs
    /// `query_len + target_len`.
    pub code_bytes: usize,
    /// Bytes of DP row state per sub-batch. A job needs `8 × (target_len + 1)`.
    pub scratch_bytes: usize,
    /// Upper bound on DP cells one invocation computes in a single dispatch.
    pub cells_per_dispatch: u64,
    /// Buffer sets in the ring (2–3: one being filled while another is computed).
    pub ring_depth: usize,
}

impl Default for BandedConfig {
    /// About 41 MiB of buffers. Every job allowed by `MAX_JOB_LEN` (2^20 bases) fits a
    /// sub-batch on its own (2 MiB codes, 8 MiB scratch).
    fn default() -> Self {
        Self {
            max_jobs: 8192,
            code_bytes: 4 << 20,
            scratch_bytes: 16 << 20,
            // A few milliseconds per dispatch on integrated GPUs; far below the ~2 s
            // timeouts drivers enforce.
            cells_per_dispatch: 1 << 18,
            ring_depth: 2,
        }
    }
}

/// One job's record, as the kernel reads it.
#[derive(Clone, Copy, Debug)]
struct JobRecord {
    q_off: u32,
    m: u32,
    t_off: u32,
    n: u32,
    mode: u32,
    low_d: i32,
    high_d: i32,
    scratch: u32,
}

impl JobRecord {
    /// Widest in-band row, for splitting long jobs over dispatches.
    fn row_width(&self) -> u64 {
        let band = i64::from(self.high_d) - i64::from(self.low_d) + 1;
        band.clamp(1, i64::from(self.n).max(1)) as u64
    }
}

/// The band as a range of diagonals `j - i`, clipped to `-m-1 ..= n+1`.
///
/// Clipping keeps the values in 32 bits without changing which cells are in band: every
/// interior cell has `-m <= j - i <= n`, so a bound beyond that range acts exactly like
/// the clipped one in [`mapov_core::Band::columns`]. Unbanded jobs use `-m ..= n`,
/// which yields columns `1..=n` on every row.
fn diagonal_range(job: &ExtensionJob<'_>) -> (i32, i32) {
    // Lengths are <= MAX_JOB_LEN (2^20), checked when the job was built.
    let m = job.query().len() as i64;
    let n = job.target().len() as i64;
    let (lo, hi) = match job.band() {
        None => (-m, n),
        Some(b) => {
            let w = i64::from(b.half_width);
            (b.diagonal.saturating_sub(w), b.diagonal.saturating_add(w))
        }
    };
    // In -(2^20 + 1) ..= 2^20 + 1 after clamping: lossless.
    let clip = |d: i64| d.clamp(-m - 1, n + 1) as i32;
    (clip(lo), clip(hi))
}

/// Banded extension on a GPU, exact `i32`.
pub struct GpuBandedI32<B: GpuBackend> {
    backend: B,
    kernel: B::Kernel,
    ring: BufferRing<B, Range<usize>>,
    config: BandedConfig,
    /// Reused per-job unpacking buffer.
    codes: Vec<NtCode>,
    /// Results of the current `extend_batch`, by job index.
    hits: Vec<Option<ExtensionHit>>,
    records: Vec<JobRecord>,
}

impl<B: GpuBackend> std::fmt::Debug for GpuBandedI32<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBandedI32")
            .field("device", &self.backend.info().caps.name)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<B: GpuBackend> GpuBandedI32<B> {
    /// Builds the kernel for `scoring` (baked into specialization constants, §4.5) and
    /// allocates the ring.
    pub fn new(backend: B, scoring: ScoringScheme, config: BandedConfig) -> Result<Self, GpuError> {
        if config.max_jobs == 0 || config.ring_depth == 0 || config.cells_per_dispatch == 0 {
            return Err(GpuError::Unsupported(format!(
                "invalid banded strategy configuration {config:?}"
            )));
        }
        // Offsets inside the buffers are u32 in the kernel.
        if u32::try_from(config.code_bytes).is_err()
            || u32::try_from(config.scratch_bytes / 4).is_err()
        {
            return Err(GpuError::Unsupported(format!(
                "buffer capacities too large for 32-bit offsets: {config:?}"
            )));
        }
        // Scoring parameters are validated to 0..=127 by ScoringScheme.
        let spec = [
            WORKGROUP,
            scoring.match_score().unsigned_abs(),
            scoring.mismatch_penalty().unsigned_abs(),
            scoring.gap_open().unsigned_abs(),
            scoring.gap_extend().unsigned_abs(),
            scoring.ambiguous_penalty().unsigned_abs(),
        ];
        let kernel = backend.kernel(&KernelDesc {
            shader: &BANDED_I32,
            spec_constants: &spec,
            bindings: &BINDINGS,
            push_constant_bytes: PUSH_BYTES,
        })?;
        let sets = (0..config.ring_depth)
            .map(|_| alloc_set(&backend, &config))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            backend,
            kernel,
            ring: BufferRing::new(sets),
            config,
            codes: Vec::new(),
            hits: Vec::new(),
            records: Vec::new(),
        })
    }

    /// The backend (e.g. for its [`crate::DeviceInfo`]).
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The configuration.
    pub fn config(&self) -> &BandedConfig {
        &self.config
    }

    /// Plans the sub-batch starting at `start`: fills `self.records` and returns its end.
    fn plan(&mut self, jobs: &[ExtensionJob<'_>], start: usize) -> Result<usize, StrategyError> {
        self.records.clear();
        let (mut code, mut scratch_words) = (0usize, 0usize);
        let scratch_cap = self.config.scratch_bytes / 4;
        for (k, job) in jobs.iter().enumerate().skip(start) {
            let (m, n) = (job.query().len(), job.target().len());
            let need_code = m + n;
            let need_scratch = 2 * (n + 1);
            let fits = self.records.len() < self.config.max_jobs as usize
                && code + need_code <= self.config.code_bytes
                && scratch_words + need_scratch <= scratch_cap;
            if !fits {
                if self.records.is_empty() {
                    return Err(StrategyError::Unsupported {
                        strategy: BANDED_I32_NAME.into(),
                        job: k,
                        reason: format!(
                            "needs {need_code} code bytes and {} scratch bytes; capacity is \
                             {} and {}",
                            4 * need_scratch,
                            self.config.code_bytes,
                            self.config.scratch_bytes
                        ),
                    });
                }
                return Ok(k);
            }
            let (low_d, high_d) = diagonal_range(job);
            // Offsets are below the capacities, which fit u32 (checked in `new`); lengths
            // are <= MAX_JOB_LEN.
            self.records.push(JobRecord {
                q_off: code as u32,
                m: m as u32,
                t_off: (code + m) as u32,
                n: n as u32,
                mode: match job.mode() {
                    mapov_core::AlignMode::Local => MODE_LOCAL,
                    mapov_core::AlignMode::SemiGlobal => MODE_SEMI_GLOBAL,
                },
                low_d,
                high_d,
                scratch: scratch_words as u32,
            });
            code += need_code;
            scratch_words += need_scratch;
        }
        Ok(jobs.len())
    }

    /// Packs and submits the planned sub-batch `range`; its last dispatch stays in
    /// flight in the ring.
    fn run(&mut self, jobs: &[ExtensionJob<'_>], range: Range<usize>) -> Result<(), GpuError> {
        let hits = &mut self.hits;
        let set = self.ring.acquire(|r, bufs| harvest(hits, r, bufs))?;
        let mut set = match set {
            Some(s) => s,
            // Sets are lost only when a submission failed; replace the lost one.
            None => alloc_set(&self.backend, &self.config)?,
        };

        // Pack job records and codes.
        {
            let table = set[0].bytes_mut();
            for (rec, chunk) in self.records.iter().zip(table.chunks_exact_mut(JOB_BYTES)) {
                let words = [
                    rec.q_off,
                    rec.m,
                    rec.t_off,
                    rec.n,
                    rec.mode,
                    rec.low_d as u32,
                    rec.high_d as u32,
                    rec.scratch,
                ];
                for (w, dst) in words.iter().zip(chunk.chunks_exact_mut(4)) {
                    dst.copy_from_slice(&w.to_le_bytes());
                }
            }
        }
        {
            let codes = set[1].bytes_mut();
            for (rec, job) in self.records.iter().zip(&jobs[range.clone()]) {
                job.query().unpack_codes_into(&mut self.codes);
                let q = rec.q_off as usize;
                codes[q..q + self.codes.len()].copy_from_slice(&self.codes);
                job.target().unpack_codes_into(&mut self.codes);
                let t = rec.t_off as usize;
                codes[t..t + self.codes.len()].copy_from_slice(&self.codes);
            }
        }

        let count = self.records.len() as u32;
        let groups = count.div_ceil(WORKGROUP);
        let max_m = self.records.iter().map(|r| r.m).max().unwrap_or(0);
        let width = self
            .records
            .iter()
            .map(JobRecord::row_width)
            .max()
            .unwrap_or(1);
        let rows_per_dispatch =
            u32::try_from((self.config.cells_per_dispatch / width).max(1)).unwrap_or(u32::MAX);

        // Rows row_begin+1 ..= row_end per dispatch; one dispatch even if max_m == 0, to
        // write the empty-alignment results.
        let mut row_begin = 0u32;
        loop {
            let row_end = row_begin.saturating_add(rows_per_dispatch).min(max_m);
            let mut push = [0u8; PUSH_BYTES as usize];
            for (dst, w) in push.chunks_exact_mut(4).zip([count, row_begin, row_end]) {
                dst.copy_from_slice(&w.to_le_bytes());
            }
            let sub = self.backend.submit(&self.kernel, set, &push, groups)?;
            if row_end >= max_m {
                self.ring.push(range, sub);
                return Ok(());
            }
            set = sub.wait()?;
            row_begin = row_end;
        }
    }

    fn extend_inner(&mut self, jobs: &[ExtensionJob<'_>]) -> Result<(), StrategyError> {
        let mut start = 0;
        while start < jobs.len() {
            let end = self.plan(jobs, start)?;
            self.run(jobs, start..end).map_err(device_err)?;
            start = end;
        }
        let hits = &mut self.hits;
        self.ring
            .drain(|r, bufs| harvest(hits, r, bufs))
            .map_err(device_err)
    }
}

/// One set of the ring, in [`BINDINGS`] order.
fn alloc_set<B: GpuBackend>(backend: &B, c: &BandedConfig) -> Result<Vec<B::Buffer>, GpuError> {
    let jobs = c.max_jobs as usize;
    Ok(vec![
        backend.alloc(jobs * JOB_BYTES)?,
        backend.alloc(c.code_bytes)?,
        backend.alloc(jobs * RESULT_BYTES)?,
        backend.alloc(c.scratch_bytes)?,
    ])
}

/// Copies a finished sub-batch's results into `hits`.
fn harvest<Buf: HostBuffer>(
    hits: &mut [Option<ExtensionHit>],
    range: Range<usize>,
    bufs: &mut [Buf],
) -> Result<(), GpuError> {
    let results = bufs
        .get(2)
        .ok_or_else(|| GpuError::Unsupported("result buffer missing".into()))?
        .bytes();
    let word = |b: &[u8], k: usize| i32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
    for (slot, r) in hits[range]
        .iter_mut()
        .zip(results.chunks_exact(RESULT_BYTES))
    {
        let (score, q, t) = (word(r, 0), word(r, 4), word(r, 8));
        // The kernel writes coordinates <= MAX_JOB_LEN; anything else is a driver fault.
        let (Ok(query_end), Ok(target_end)) = (u32::try_from(q), u32::try_from(t)) else {
            return Err(GpuError::Unsupported(format!(
                "kernel returned invalid end coordinates ({q}, {t})"
            )));
        };
        *slot = Some(ExtensionHit {
            score,
            query_end,
            target_end,
        });
    }
    Ok(())
}

fn device_err(e: GpuError) -> StrategyError {
    StrategyError::Device {
        strategy: BANDED_I32_NAME.into(),
        message: e.to_string(),
    }
}

impl<B: GpuBackend> ExtensionStrategy for GpuBandedI32<B> {
    fn name(&self) -> &str {
        BANDED_I32_NAME
    }

    fn extend_batch(
        &mut self,
        jobs: &[ExtensionJob<'_>],
        out: &mut Vec<ExtensionOutcome>,
    ) -> Result<(), StrategyError> {
        self.hits.clear();
        self.hits.resize(jobs.len(), None);
        if let Err(e) = self.extend_inner(jobs) {
            // Leave no submission behind whose tag refers to this batch.
            let _ = self.ring.drain(|_, _| Ok::<(), GpuError>(()));
            return Err(e);
        }
        out.reserve(jobs.len());
        for (k, hit) in self.hits.iter().enumerate() {
            match hit {
                Some(h) => out.push(ExtensionOutcome::Hit(*h)),
                None => {
                    return Err(StrategyError::Device {
                        strategy: BANDED_I32_NAME.into(),
                        message: format!("no result for job {k}"),
                    });
                }
            }
        }
        Ok(())
    }
}

/// What `gpu-banded-i32` needs: it is the baseline GPU kernel of the fallback chain
/// (§4.4), so no subgroups and no 8/16-bit types. Available without building the
/// strategy, so devices can be filtered first.
pub fn banded_i32_requirements() -> Requirements {
    Requirements::Gpu {
        subgroup_size: None,
        subgroup_arithmetic: false,
        int16: false,
        int8: false,
        min_workgroup_invocations: WORKGROUP,
        min_shared_memory: 0,
    }
}

impl<B: GpuBackend> StrategyRequirements for GpuBandedI32<B> {
    fn requirements(&self) -> Requirements {
        banded_i32_requirements()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mapov_core::{AlignMode, Band, PackedSeq};

    fn range(m: usize, n: usize, band: Option<Band>) -> (i32, i32) {
        let q = PackedSeq::from_codes(&vec![0; m]).unwrap();
        let t = PackedSeq::from_codes(&vec![0; n]).unwrap();
        diagonal_range(&ExtensionJob::new(q.view(), t.view(), AlignMode::Local, band).unwrap())
    }

    /// The clipped range must select exactly the columns `Band::columns` selects.
    #[test]
    fn clipped_diagonals_select_the_same_columns() {
        let cases = [
            (10, 12, None),
            (10, 0, None),
            (0, 10, None),
            (
                10,
                12,
                Some(Band {
                    diagonal: 2,
                    half_width: 1,
                }),
            ),
            (
                10,
                12,
                Some(Band {
                    diagonal: -5,
                    half_width: 2,
                }),
            ),
            (
                10,
                12,
                Some(Band {
                    diagonal: 100,
                    half_width: 3,
                }),
            ),
            (
                10,
                12,
                Some(Band {
                    diagonal: -100,
                    half_width: 3,
                }),
            ),
            (
                10,
                12,
                Some(Band {
                    diagonal: i64::MAX,
                    half_width: u32::MAX,
                }),
            ),
            (
                10,
                12,
                Some(Band {
                    diagonal: i64::MIN,
                    half_width: u32::MAX,
                }),
            ),
            (
                10,
                12,
                Some(Band {
                    diagonal: 0,
                    half_width: u32::MAX,
                }),
            ),
        ];
        for (m, n, band) in cases {
            let (lo_d, hi_d) = range(m, n, band);
            for i in 1..=m {
                let gpu = {
                    let lo = (i as i64 + i64::from(lo_d)).max(1);
                    let hi = (i as i64 + i64::from(hi_d)).min(n as i64);
                    (lo <= hi).then_some((lo as usize, hi as usize))
                };
                let cpu = match band {
                    Some(b) => b.columns(i, n),
                    None => (n >= 1).then_some((1, n)),
                };
                assert_eq!(gpu, cpu, "m={m} n={n} {band:?} row {i}");
            }
        }
    }
}
