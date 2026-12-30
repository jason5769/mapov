//! The project-defined GPU abstraction (`AGENTS.md` §4.5) and the ownership typestate
//! for CPU/GPU shared memory (`AGENTS.md` §4.3).
//!
//! # Ownership typestate
//!
//! A [`GpuBackend::Buffer`] value is **host-owned**: its bytes are reachable only through
//! `&`/`&mut` borrows of the value ([`HostBuffer`]). [`GpuBackend::submit`] takes the
//! buffers **by value** and moves them into the returned [`Submission`]; while the GPU
//! runs, no safe code can name them. [`Submission::wait`] waits for the fence, performs
//! any cache maintenance needed for non-coherent memory, and only then returns the
//! buffers, host-owned again. Dropping a submission without waiting blocks until the GPU
//! is done, so buffer memory is never freed while in use.
//!
//! Alignment strategies depend on this trait, not on Vulkan, so a Metal or wgpu backend
//! can be added without changing them.

use mapov_core::{DeviceKind, GpuCapabilities};

use crate::shaders::Shader;

/// Errors from a GPU backend.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// The GPU API runtime (e.g. the Vulkan loader) is not installed.
    #[error("GPU runtime not available: {0}")]
    Unavailable(String),
    /// No device meets mapov's minimum requirements.
    #[error("no usable GPU: {0}")]
    NoDevice(String),
    /// The device was lost (driver reset, timeout, hardware fault).
    #[error("GPU device lost")]
    DeviceLost,
    /// Host or device memory exhausted.
    #[error("GPU out of memory ({0})")]
    OutOfMemory(&'static str),
    /// A request exceeds a device limit or uses an unsupported feature.
    #[error("unsupported on this device: {0}")]
    Unsupported(String),
    /// Any other API failure.
    #[error("{call} failed: {code}")]
    Api {
        /// The API call.
        call: &'static str,
        /// The API's result code.
        code: String,
    },
    /// The embedded shader is malformed.
    #[error(transparent)]
    Shader(#[from] crate::shaders::ShaderError),
}

/// Identity and capabilities of a device. `(vendor_id, device_id, driver_version)`
/// together with the mapov version key the calibration cache (`AGENTS.md` §4.4).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeviceInfo {
    /// Position in the backend's device list (for `--device`).
    pub index: u32,
    /// PCI-style vendor id.
    pub vendor_id: u32,
    /// Vendor-specific device id.
    pub device_id: u32,
    /// Driver version, vendor-encoded.
    pub driver_version: u32,
    /// API version the device supports (Vulkan encoding).
    pub api_version: u32,
    /// Device kind.
    pub kind: DeviceKind,
    /// Capabilities relevant to strategy selection (`caps.name` is the device name).
    pub caps: GpuCapabilities,
}

/// How a kernel uses a bound buffer; decides which copies a staged buffer needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    /// Read by the kernel: uploaded before the dispatch.
    Read,
    /// Written by the kernel: read back after the dispatch.
    Write,
    /// Both.
    ReadWrite,
    /// Kernel-private working memory, never copied in either direction. Its contents
    /// persist on the device between submissions that bind the same buffer (so a long
    /// job can be split over several dispatches), but the host must not rely on them:
    /// in staged mode the host view is never updated.
    Scratch,
}

/// Description of a compute kernel.
#[derive(Clone, Copy, Debug)]
pub struct KernelDesc<'a> {
    /// The SPIR-V module (entry point `main`).
    pub shader: &'a Shader,
    /// Specialization constants `0..n` (all 32-bit). Constant 0 is the workgroup size by
    /// convention.
    pub spec_constants: &'a [u32],
    /// Access of storage buffers at bindings `0..n` of descriptor set 0.
    pub bindings: &'a [Access],
    /// Size of the push-constant block in bytes (at most 128, the guaranteed minimum).
    pub push_constant_bytes: u32,
}

/// Host access to a host-owned buffer.
pub trait HostBuffer {
    /// Size in bytes.
    fn len(&self) -> usize;
    /// Whether the buffer is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The contents.
    fn bytes(&self) -> &[u8];
    /// The contents, writable.
    fn bytes_mut(&mut self) -> &mut [u8];
}

/// Work submitted to the GPU, owning the buffers it uses until it completes.
pub trait Submission {
    /// The backend's buffer type.
    type Buffer;
    /// Whether the GPU has finished (never blocks).
    fn is_done(&self) -> Result<bool, GpuError>;
    /// Blocks until the GPU has finished, then returns the buffers (in submission order),
    /// host-owned again and with the GPU's writes visible.
    fn wait(self) -> Result<Vec<Self::Buffer>, GpuError>;
}

/// A GPU device able to run mapov's compute kernels.
pub trait GpuBackend: Send {
    /// A host-owned buffer.
    type Buffer: HostBuffer + Send;
    /// A compiled kernel.
    type Kernel: Send;
    /// A pending submission.
    type Submission: Submission<Buffer = Self::Buffer> + Send;

    /// The device this backend drives.
    fn info(&self) -> &DeviceInfo;

    /// Allocates a zero-filled host-owned buffer of `bytes` bytes.
    fn alloc(&self, bytes: usize) -> Result<Self::Buffer, GpuError>;

    /// Builds a compute kernel.
    fn kernel(&self, desc: &KernelDesc<'_>) -> Result<Self::Kernel, GpuError>;

    /// Records and submits one dispatch of `groups` workgroups (x dimension). `buffers`
    /// are bound to bindings `0..n` in order and move into the submission.
    fn submit(
        &self,
        kernel: &Self::Kernel,
        buffers: Vec<Self::Buffer>,
        push_constants: &[u8],
        groups: u32,
    ) -> Result<Self::Submission, GpuError>;
}
