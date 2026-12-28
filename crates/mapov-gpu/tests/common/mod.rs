//! Helpers shared by the GPU strategy test suites.

#![allow(dead_code, clippy::unwrap_used, clippy::print_stderr)]

use std::path::{Path, PathBuf};

use mapov_align_cpu::{EquivalenceChecker, Saturation};
use mapov_core::{CODE_N, ExtensionJob, ExtensionStrategy, ScoringScheme};
use mapov_gpu::{GpuError, MemoryMode, VulkanBackend, VulkanOptions};

/// Opens the default device, or returns `None` (after saying why) when the machine has no
/// usable Vulkan device, so GPU tests pass on CI without a GPU (`AGENTS.md` §6.1).
pub fn backend(memory: MemoryMode) -> Option<VulkanBackend> {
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

/// Scoring schemes every GPU strategy is checked with.
pub fn schemes() -> [(&'static str, ScoringScheme); 3] {
    [
        ("default", ScoringScheme::default()),
        // match = 2 makes the int16_limit pairs cross i16::MAX at 16,384 bp.
        ("match2", ScoringScheme::new(2, 4, 6, 1, 1).unwrap()),
        // Extremes of the allowed parameter range.
        ("extreme", ScoringScheme::new(127, 127, 0, 127, 0).unwrap()),
    ]
}

/// Runs the Level A check and panics with the full report on the first difference.
pub fn assert_equivalent(
    checker: &mut EquivalenceChecker,
    strategy: &mut dyn ExtensionStrategy,
    jobs: &[ExtensionJob<'_>],
    label: impl Fn(usize) -> String,
) -> mapov_align_cpu::Report {
    checker
        .check(strategy, jobs, Saturation::Never, label)
        .unwrap_or_else(|m| panic!("{m}"))
}

pub fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

/// SplitMix64, as in the fixture generator: reproducible on every platform.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// Random codes with about one ambiguous base in 40.
    pub fn codes(&mut self, len: usize) -> Vec<u8> {
        (0..len)
            .map(|_| {
                if self.below(40) == 0 {
                    CODE_N
                } else {
                    self.below(4) as u8
                }
            })
            .collect()
    }

    /// A related sequence: substitutions, short indels, occasional N.
    pub fn mutate(&mut self, src: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() + 8);
        for &c in src {
            match self.below(50) {
                0 => {}
                1 => out.extend([c, self.below(4) as u8]),
                2 => out.push(self.below(4) as u8),
                3 => out.push(CODE_N),
                _ => out.push(c),
            }
        }
        out
    }
}
