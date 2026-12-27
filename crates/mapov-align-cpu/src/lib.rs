//! CPU reference aligner (the test oracle) and CPU SIMD strategies for mapov.
//!
//! See `AGENTS.md` §4.1 for this crate's responsibility and allowed dependencies.

// Unsafe is denied by default; reviewed SIMD modules may opt in locally (AGENTS.md §2.3).
#![deny(unsafe_code)]
