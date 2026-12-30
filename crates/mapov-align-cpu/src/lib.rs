//! CPU reference aligner (the test oracle) and CPU SIMD strategies for mapov.
//!
//! * [`ScalarStrategy`]: exact scalar implementation of the DP specified in
//!   [`mapov_core::dp`]; the oracle every other strategy is compared against.
//! * [`Tracer`]: traceback on the band → CIGAR and edit distance; doubles as a runtime
//!   check of any strategy's result.
//! * [`estimate_mapq`]: integer MAPQ estimate.
//! * [`equivalence`]: the Level A check of any strategy against the reference.

// Unsafe is denied by default; reviewed SIMD modules may opt in locally.
#![deny(unsafe_code)]

mod dp_fill;
pub mod equivalence;
pub mod mapq;
pub mod scalar;
pub mod traceback;

pub use equivalence::{
    EquivalenceChecker, Mismatch, MismatchKind, OwnedJob, Report, Saturation, self_test,
    self_test_fixture,
};
pub use mapq::{MAX_MAPQ, estimate_mapq};
pub use scalar::{SCALAR_NAME, ScalarStrategy};
pub use traceback::{AlignedSegment, MAX_TRACEBACK_CELLS, TracebackError, Tracer};
