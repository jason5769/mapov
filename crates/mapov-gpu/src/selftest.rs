//! Device smoke test: proves buffer binding, push constants, dispatch and readback work
//! on a device before any alignment strategy is trusted on it (`AGENTS.md` §4.4).
//!
//! Written against [`GpuBackend`] only, so it runs unchanged on any backend.

use crate::backend::{Access, GpuBackend, GpuError, HostBuffer, KernelDesc, Submission};
use crate::shaders::SMOKE_ADD;

/// Workgroup size used by the smoke test (every Vulkan device supports 64).
const WORKGROUP: u32 = 64;

/// Runs `out[i] = in[i] + addend` on `count` values and checks every result. Returns a
/// description of the first wrong value as `GpuError::Unsupported`.
pub fn smoke_test<B: GpuBackend>(backend: &B, count: u32) -> Result<(), GpuError> {
    let addend: u32 = 0x9e37_79b9;
    let kernel = backend.kernel(&KernelDesc {
        shader: &SMOKE_ADD,
        spec_constants: &[WORKGROUP],
        bindings: &[Access::Read, Access::Write],
        push_constant_bytes: 8,
    })?;
    let bytes = count as usize * 4;
    let mut input = backend.alloc(bytes)?;
    let output = backend.alloc(bytes)?;
    for (i, chunk) in input.bytes_mut().chunks_exact_mut(4).enumerate() {
        chunk.copy_from_slice(&(i as u32).wrapping_mul(2_654_435_761).to_le_bytes());
    }
    let mut push = Vec::with_capacity(8);
    push.extend_from_slice(&count.to_le_bytes());
    push.extend_from_slice(&addend.to_le_bytes());
    let groups = count.div_ceil(WORKGROUP).max(1);
    let buffers = backend
        .submit(&kernel, vec![input, output], &push, groups)?
        .wait()?;
    let [input, output] = <[B::Buffer; 2]>::try_from(buffers)
        .map_err(|_| GpuError::Unsupported("submission returned wrong buffer count".into()))?;
    for (i, (a, b)) in input
        .bytes()
        .chunks_exact(4)
        .zip(output.bytes().chunks_exact(4))
        .enumerate()
    {
        let a = u32::from_le_bytes([a[0], a[1], a[2], a[3]]);
        let b = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if b != a.wrapping_add(addend) {
            return Err(GpuError::Unsupported(format!(
                "smoke test: element {i} is {b:#x}, expected {:#x}",
                a.wrapping_add(addend)
            )));
        }
    }
    Ok(())
}
