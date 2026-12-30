//! GPU backend abstraction, Vulkan backend and GPU alignment strategies for mapov.
//!
//! See `AGENTS.md` §4.1 for this crate's responsibility and allowed dependencies.
//!
//! * [`backend`]: the API-neutral [`GpuBackend`] trait and the buffer ownership typestate.
//! * [`vulkan`]: the Vulkan implementation (`ash`).
//! * [`ring`]: a fixed ring of buffer sets (CPU fills batch N+1 while the GPU runs N).
//! * [`banded`]: the first GPU extension strategy (banded Gotoh, exact `i32`).
//! * [`selftest`]: a backend-neutral device smoke test.
//! * [`shaders`]: embedded SPIR-V.

// The only crate where `unsafe` is permitted (AGENTS.md §2.3). Every unsafe block must
// carry a `// SAFETY:` comment; enforced by `clippy::undocumented_unsafe_blocks`.

pub mod backend;
pub mod banded;
mod loader;
pub mod ring;
pub mod selftest;
pub mod shaders;
pub mod vulkan;

pub use backend::{Access, DeviceInfo, GpuBackend, GpuError, HostBuffer, KernelDesc, Submission};
pub use banded::{BANDED_I32_NAME, BandedConfig, GpuBandedI32, banded_i32_requirements};
pub use ring::BufferRing;
pub use vulkan::{MemoryMode, VulkanBackend, VulkanOptions, list_devices};
