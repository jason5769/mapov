//! Domain types and traits for mapov; no I/O, no GPU.
//!
//! See `AGENTS.md` §4.1 for this crate's responsibility and allowed dependencies.
//!
//! * [`nt`], [`packed`]: 2-bit nucleotide encoding with an out-of-band ambiguity mask.
//! * [`types`]: reads, contigs, coordinates.
//! * [`scoring`]: the scoring scheme.
//! * [`dp`]: the single definition of the extension DP and its tie-breaking rules.
//! * [`strategy`]: extension jobs/results and the strategy traits.
//! * [`alignment`]: final alignments and the [`RecordWriter`] output trait.

#![forbid(unsafe_code)]

pub mod alignment;
pub mod dp;
pub mod nt;
pub mod packed;
pub mod scoring;
pub mod strategy;
pub mod types;

pub use alignment::{
    AlignedSegment, Alignment, CigarKind, CigarOp, RecordWriter, Traceback, TracebackFailure,
    cigar_to_string,
};
pub use dp::{AlignMode, Band};
pub use nt::{Base, CODE_N, NtCode};
pub use packed::{AmbigRun, AmbiguityMask, PackedSeq, PackedSeqBuilder, PackedSeqView, SeqError};
pub use scoring::{ScoringError, ScoringScheme};
pub use strategy::{
    CpuCapabilities, DeviceCapabilities, DeviceKind, ExtensionHit, ExtensionJob, ExtensionOutcome,
    ExtensionStrategy, GpuCapabilities, JobError, Requirements, StrategyError,
    StrategyRequirements, Unmet,
};
pub use types::{Contig, ContigId, Read, ReadId, RecordError, RefPos, Strand};
