//! Extension jobs, their results, and the strategy traits the pipeline depends on
//! (`AGENTS.md` §3, §4.4).
//!
//! Two narrow traits instead of one wide one (ISP): [`ExtensionStrategy`] does the work,
//! [`StrategyRequirements`] lets device selection filter strategies before calibration.
//! CPU strategies are not forced to describe GPU features they do not use.

use crate::dp::{AlignMode, Band, MAX_JOB_LEN};
use crate::packed::PackedSeqView;

/// Errors constructing an [`ExtensionJob`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JobError {
    /// Query or target exceeds [`MAX_JOB_LEN`].
    #[error("{what} length {len} exceeds the maximum job length {MAX_JOB_LEN}")]
    TooLong {
        /// `"query"` or `"target"`.
        what: &'static str,
        /// Offending length.
        len: usize,
    },
}

/// One pairwise extension problem: align `query` against a candidate `target` window.
///
/// Jobs borrow their sequences (from the read batch and the reference index); each
/// strategy copies them into its own layout (e.g. a GPU batch buffer).
#[derive(Clone, Copy, Debug)]
pub struct ExtensionJob<'a> {
    query: PackedSeqView<'a>,
    target: PackedSeqView<'a>,
    mode: AlignMode,
    band: Option<Band>,
}

impl<'a> ExtensionJob<'a> {
    /// Creates a job; `band: None` computes the full matrix.
    pub fn new(
        query: PackedSeqView<'a>,
        target: PackedSeqView<'a>,
        mode: AlignMode,
        band: Option<Band>,
    ) -> Result<Self, JobError> {
        for (what, len) in [("query", query.len()), ("target", target.len())] {
            if len > MAX_JOB_LEN {
                return Err(JobError::TooLong { what, len });
            }
        }
        Ok(Self {
            query,
            target,
            mode,
            band,
        })
    }

    /// The query (read, already reverse-complemented for reverse-strand candidates).
    pub fn query(&self) -> PackedSeqView<'a> {
        self.query
    }

    /// The target window of the reference.
    pub fn target(&self) -> PackedSeqView<'a> {
        self.target
    }

    /// Alignment mode.
    pub fn mode(&self) -> AlignMode {
        self.mode
    }

    /// Band, or `None` for the full matrix.
    pub fn band(&self) -> Option<Band> {
        self.band
    }
}

/// Best end cell of an extension (see [`crate::dp`] for how it is chosen).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExtensionHit {
    /// Alignment score.
    pub score: i32,
    /// Query bases consumed up to the end cell (DP row `i`; exclusive 0-based end).
    pub query_end: u32,
    /// Target bases consumed up to the end cell (DP column `j`; exclusive 0-based end).
    pub target_end: u32,
}

/// Result of one job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExtensionOutcome {
    /// The exact best end cell.
    Hit(ExtensionHit),
    /// The strategy's arithmetic cannot represent this job's scores. Never a wrong or
    /// clamped value: the scheduler re-runs the job on a wider strategy.
    Saturated,
}

/// Errors from running a batch (device lost, out of memory, …), as opposed to
/// per-job outcomes.
#[derive(Debug, thiserror::Error)]
pub enum StrategyError {
    /// The strategy's device failed; the scheduler may fall back to another strategy.
    #[error("strategy '{strategy}' failed: {message}")]
    Device {
        /// Strategy name.
        strategy: String,
        /// Human-readable cause.
        message: String,
    },
    /// The batch contains a job this strategy cannot run (e.g. longer than its kernel
    /// supports). Selection should have prevented this.
    #[error("strategy '{strategy}' cannot run job {job}: {reason}")]
    Unsupported {
        /// Strategy name.
        strategy: String,
        /// Index of the job in the batch.
        job: usize,
        /// Why.
        reason: String,
    },
}

/// Computes extension results for batches of jobs.
///
/// Substitutability (LSP, `AGENTS.md` §2.1): for the same jobs and scoring scheme every
/// implementation returns identical outcomes, except that a narrow strategy may return
/// [`ExtensionOutcome::Saturated`] where a wider one returns a hit.
///
/// The scoring scheme is fixed at construction. `&mut self` because strategies own
/// scratch space and device buffers; the pipeline gives each worker its own instance or
/// serializes access.
pub trait ExtensionStrategy: Send {
    /// Stable identifier, used in logs, the calibration cache and `--strategy`.
    fn name(&self) -> &str;

    /// Runs `jobs`, appending exactly one outcome per job to `out`, in job order.
    fn extend_batch(
        &mut self,
        jobs: &[ExtensionJob<'_>],
        out: &mut Vec<ExtensionOutcome>,
    ) -> Result<(), StrategyError>;
}

/// Kind of processor a strategy runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// Host CPU.
    Cpu,
    /// GPU sharing memory with the host (mobile, Apple Silicon, APUs).
    IntegratedGpu,
    /// GPU with its own memory.
    DiscreteGpu,
    /// Virtualized or software GPU, or a type the driver does not report.
    OtherGpu,
}

/// CPU features relevant to strategy selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CpuCapabilities {
    /// x86-64 AVX2.
    pub avx2: bool,
    /// AArch64 NEON.
    pub neon: bool,
}

/// GPU features relevant to strategy selection, as queried from the driver
/// (`AGENTS.md` §4.4). Defined here, not in `mapov-gpu`, so that device selection in the
/// pipeline can filter strategies without depending on any GPU API.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuCapabilities {
    /// Device name as reported by the driver.
    pub name: String,
    /// Whether some memory type is both device-local and host-visible (zero-copy).
    pub unified_memory: bool,
    /// Subgroup size, if subgroup operations are available in compute shaders.
    pub subgroup_size: Option<u32>,
    /// Subgroup arithmetic operations available.
    pub subgroup_arithmetic: bool,
    /// 16-bit integer arithmetic in shaders.
    pub shader_int16: bool,
    /// 16-bit storage-buffer access.
    pub storage_16bit: bool,
    /// 8-bit integer arithmetic in shaders.
    pub shader_int8: bool,
    /// 8-bit storage-buffer access.
    pub storage_8bit: bool,
    /// Maximum invocations per workgroup.
    pub max_workgroup_invocations: u32,
    /// Shared (workgroup) memory in bytes.
    pub max_shared_memory: u32,
    /// Maximum storage-buffer range in bytes.
    pub max_storage_buffer_range: u64,
}

/// What a device offers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DeviceCapabilities {
    /// The host CPU.
    Cpu(CpuCapabilities),
    /// A GPU of the given kind.
    Gpu(DeviceKind, GpuCapabilities),
}

/// What a strategy needs. Unset fields mean "no requirement".
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Requirements {
    /// Runs on the CPU.
    Cpu {
        /// Needs AVX2.
        avx2: bool,
        /// Needs NEON.
        neon: bool,
    },
    /// Runs on a GPU.
    Gpu {
        /// Needs subgroups of exactly this size (kernels written for a fixed width).
        subgroup_size: Option<u32>,
        /// Needs subgroup arithmetic.
        subgroup_arithmetic: bool,
        /// Needs 16-bit arithmetic and storage.
        int16: bool,
        /// Needs 8-bit arithmetic and storage.
        int8: bool,
        /// Minimum invocations per workgroup.
        min_workgroup_invocations: u32,
        /// Minimum shared memory in bytes.
        min_shared_memory: u32,
    },
}

/// One requirement a device does not meet.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct Unmet(pub String);

impl Requirements {
    /// Checks the requirements against a device, listing every unmet one (for logs).
    pub fn check(&self, caps: &DeviceCapabilities) -> Result<(), Vec<Unmet>> {
        let mut unmet = Vec::new();
        let mut need = |ok: bool, what: &str| {
            if !ok {
                unmet.push(Unmet(what.to_owned()));
            }
        };
        match (self, caps) {
            (Requirements::Cpu { avx2, neon }, DeviceCapabilities::Cpu(c)) => {
                need(!avx2 || c.avx2, "AVX2");
                need(!neon || c.neon, "NEON");
            }
            (
                Requirements::Gpu {
                    subgroup_size,
                    subgroup_arithmetic,
                    int16,
                    int8,
                    min_workgroup_invocations,
                    min_shared_memory,
                },
                DeviceCapabilities::Gpu(_, g),
            ) => {
                need(
                    subgroup_size.is_none() || *subgroup_size == g.subgroup_size,
                    "required subgroup size",
                );
                need(
                    !subgroup_arithmetic || g.subgroup_arithmetic,
                    "subgroup arithmetic",
                );
                need(
                    !int16 || (g.shader_int16 && g.storage_16bit),
                    "16-bit integers",
                );
                need(!int8 || (g.shader_int8 && g.storage_8bit), "8-bit integers");
                need(
                    g.max_workgroup_invocations >= *min_workgroup_invocations,
                    "workgroup size",
                );
                need(
                    g.max_shared_memory >= *min_shared_memory,
                    "shared memory size",
                );
            }
            (Requirements::Cpu { .. }, DeviceCapabilities::Gpu(..)) => need(false, "a CPU"),
            (Requirements::Gpu { .. }, DeviceCapabilities::Cpu(_)) => need(false, "a GPU"),
        }
        if unmet.is_empty() { Ok(()) } else { Err(unmet) }
    }
}

/// Declares what a strategy needs from its device (`AGENTS.md` §4.4, step 2).
pub trait StrategyRequirements {
    /// The strategy's requirements.
    fn requirements(&self) -> Requirements;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PackedSeq;

    #[test]
    fn job_rejects_overlong_sequences() {
        let long = PackedSeq::from_codes(&vec![0; MAX_JOB_LEN + 1]).unwrap();
        let short = PackedSeq::from_ascii(b"ACGT").unwrap();
        assert!(ExtensionJob::new(short.view(), short.view(), AlignMode::Local, None).is_ok());
        assert!(matches!(
            ExtensionJob::new(long.view(), short.view(), AlignMode::Local, None),
            Err(JobError::TooLong { what: "query", .. })
        ));
        assert!(matches!(
            ExtensionJob::new(short.view(), long.view(), AlignMode::Local, None),
            Err(JobError::TooLong { what: "target", .. })
        ));
    }

    #[test]
    fn requirements_check_lists_unmet() {
        let gpu = DeviceCapabilities::Gpu(
            DeviceKind::IntegratedGpu,
            GpuCapabilities {
                subgroup_size: Some(64),
                max_workgroup_invocations: 1024,
                max_shared_memory: 32768,
                ..Default::default()
            },
        );
        let baseline = Requirements::Gpu {
            subgroup_size: None,
            subgroup_arithmetic: false,
            int16: false,
            int8: false,
            min_workgroup_invocations: 64,
            min_shared_memory: 16384,
        };
        assert!(baseline.check(&gpu).is_ok());
        let wide = Requirements::Gpu {
            subgroup_size: Some(32),
            subgroup_arithmetic: false,
            int16: true,
            int8: false,
            min_workgroup_invocations: 64,
            min_shared_memory: 16384,
        };
        assert_eq!(wide.check(&gpu).unwrap_err().len(), 2);
        let cpu = DeviceCapabilities::Cpu(CpuCapabilities::default());
        assert!(baseline.check(&cpu).is_err());
        let scalar = Requirements::Cpu {
            avx2: false,
            neon: false,
        };
        assert!(scalar.check(&cpu).is_ok());
        assert!(scalar.check(&gpu).is_err());
    }
}
