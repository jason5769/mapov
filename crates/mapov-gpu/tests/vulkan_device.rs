//! Vulkan backend tests on real hardware. Skipped (passing, with a message) when no
//! usable Vulkan device exists, so CI without a GPU stays green (`AGENTS.md` §6.1).
//! Set `MAPOV_VK_VALIDATION=1` to run under the Khronos validation layer.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stderr)]

use mapov_gpu::selftest::smoke_test;
use mapov_gpu::{
    Access, GpuBackend, GpuError, HostBuffer, KernelDesc, MemoryMode, Submission, VulkanBackend,
    VulkanOptions, list_devices, shaders,
};

fn backend(memory: MemoryMode) -> Option<VulkanBackend> {
    let options = VulkanOptions {
        memory,
        validation: std::env::var_os("MAPOV_VK_VALIDATION").is_some(),
        ..Default::default()
    };
    match VulkanBackend::new(options) {
        Ok(b) => Some(b),
        Err(e @ (GpuError::Unavailable(_) | GpuError::NoDevice(_))) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
        Err(GpuError::Unsupported(e)) if memory == MemoryMode::Unified => {
            eprintln!("skipping unified-memory test: {e}");
            None
        }
        Err(e) => panic!("Vulkan backend failed: {e}"),
    }
}

#[test]
fn lists_devices_with_capabilities() {
    let Ok(devices) = list_devices() else {
        eprintln!("skipping: no Vulkan loader");
        return;
    };
    for d in devices.iter().flatten() {
        assert!(!d.caps.name.is_empty());
        assert!(d.api_version >= ash_1_1());
        assert!(d.caps.max_workgroup_invocations >= 128, "{d:?}");
        assert!(d.caps.max_storage_buffer_range >= 1 << 27, "{d:?}");
    }
}

fn ash_1_1() -> u32 {
    (1 << 22) | (1 << 12)
}

#[test]
fn smoke_test_all_memory_modes() {
    for mode in [MemoryMode::Auto, MemoryMode::Unified, MemoryMode::Staged] {
        let Some(b) = backend(mode) else { continue };
        for count in [1, 63, 64, 65, 100_000] {
            smoke_test(&b, count).unwrap_or_else(|e| panic!("{mode:?} count {count}: {e}"));
        }
    }
}

#[test]
fn buffers_survive_round_trips_and_ring_reuse() {
    let Some(b) = backend(MemoryMode::Auto) else {
        return;
    };
    let kernel = b
        .kernel(&KernelDesc {
            shader: &shaders::SMOKE_ADD,
            spec_constants: &[64],
            bindings: &[Access::Read, Access::Write],
            push_constant_bytes: 8,
        })
        .unwrap();
    // Two buffer pairs in flight alternately, as a ring of depth 2 would use them.
    let mut ring: Vec<Vec<_>> = (0..2)
        .map(|_| vec![b.alloc(4096).unwrap(), b.alloc(4096).unwrap()])
        .collect();
    let mut pending = Vec::new();
    for round in 0u32..6 {
        let mut bufs = ring.pop().unwrap_or_else(|| {
            let p: mapov_gpu::vulkan::VulkanSubmission = pending.remove(0);
            p.wait().unwrap()
        });
        // The previous round's result is visible in the output buffer.
        for (i, c) in bufs[0].bytes_mut().chunks_exact_mut(4).enumerate() {
            c.copy_from_slice(&(i as u32 + round).to_le_bytes());
        }
        let mut push = 1024u32.to_le_bytes().to_vec();
        push.extend_from_slice(&round.to_le_bytes());
        pending.push(b.submit(&kernel, bufs, &push, 16).unwrap());
        if pending.len() == 2 {
            let done = pending.remove(0).wait().unwrap();
            let out = done[1].bytes();
            let r = u32::from_le_bytes([out[0], out[1], out[2], out[3]]);
            assert_eq!(r, 2 * (round - 1), "round {round}");
            ring.push(done);
        }
    }
    // Dropping an unwaited submission blocks until the GPU is done (no use-after-free).
    drop(pending);
}

#[test]
fn rejects_bad_submissions() {
    let Some(b) = backend(MemoryMode::Auto) else {
        return;
    };
    let kernel = b
        .kernel(&KernelDesc {
            shader: &shaders::SMOKE_ADD,
            spec_constants: &[64],
            bindings: &[Access::Read, Access::Write],
            push_constant_bytes: 8,
        })
        .unwrap();
    let one = vec![b.alloc(16).unwrap()];
    assert!(b.submit(&kernel, one, &[0; 8], 1).is_err());
    let two = vec![b.alloc(16).unwrap(), b.alloc(16).unwrap()];
    assert!(b.submit(&kernel, two, &[0; 4], 1).is_err());
    let two = vec![b.alloc(16).unwrap(), b.alloc(16).unwrap()];
    assert!(b.submit(&kernel, two, &[0; 8], 0).is_err());
    assert!(b.alloc(usize::MAX / 2).is_err());
}
