//! Final alignments (what the finalizer produces and the writer emits) and the narrow
//! output trait the pipeline writes through.

use crate::strategy::{ExtensionHit, ExtensionJob};
use crate::types::{ContigId, Read, RefPos, Strand};

/// Kind of a CIGAR operation. mapov emits `M` (not `=`/`X`), like BWA and minimap2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CigarKind {
    /// `M`: aligned base, match or mismatch (consumes query and reference).
    Match,
    /// `I`: inserted in the read (consumes query).
    Insertion,
    /// `D`: deleted from the read (consumes reference).
    Deletion,
    /// `S`: soft clip (consumes query; the bases stay in `SEQ`).
    SoftClip,
}

impl CigarKind {
    /// Whether the operation consumes query bases.
    pub const fn consumes_query(self) -> bool {
        !matches!(self, CigarKind::Deletion)
    }

    /// Whether the operation consumes reference bases.
    pub const fn consumes_reference(self) -> bool {
        matches!(self, CigarKind::Match | CigarKind::Deletion)
    }

    /// The SAM operation letter.
    pub const fn to_char(self) -> char {
        match self {
            CigarKind::Match => 'M',
            CigarKind::Insertion => 'I',
            CigarKind::Deletion => 'D',
            CigarKind::SoftClip => 'S',
        }
    }
}

/// One CIGAR operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CigarOp {
    /// Operation.
    pub kind: CigarKind,
    /// Length (`>= 1`).
    pub len: u32,
}

/// Formats a CIGAR as SAM text (`*` when empty).
pub fn cigar_to_string(cigar: &[CigarOp]) -> String {
    if cigar.is_empty() {
        return "*".to_owned();
    }
    cigar
        .iter()
        .map(|op| format!("{}{}", op.len, op.kind.to_char()))
        .collect()
}

/// A placed read: the primary alignment of one read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alignment {
    /// Contig the read maps to.
    pub contig: ContigId,
    /// 0-based leftmost reference position of the first `M`/`D` operation.
    pub pos: RefPos,
    /// Strand; for [`Strand::Reverse`] the CIGAR describes the reverse-complemented read.
    pub strand: Strand,
    /// Mapping quality, `0..=254` (255 means "unavailable" in SAM and is not used).
    pub mapq: u8,
    /// CIGAR in reference orientation.
    pub cigar: Vec<CigarOp>,
    /// Alignment score (SAM `AS` tag).
    pub score: i32,
    /// Edit distance to the reference: mismatches + inserted + deleted bases, counting an
    /// ambiguous base as a mismatch (SAM `NM` tag).
    pub edit_distance: u32,
}

impl Alignment {
    /// Query bases covered by the CIGAR (must equal the read length).
    pub fn query_len(&self) -> u64 {
        self.cigar
            .iter()
            .filter(|op| op.kind.consumes_query())
            .map(|op| u64::from(op.len))
            .sum()
    }

    /// Reference bases covered by the CIGAR.
    pub fn reference_len(&self) -> u64 {
        self.cigar
            .iter()
            .filter(|op| op.kind.consumes_reference())
            .map(|op| u64::from(op.len))
            .sum()
    }
}

/// One aligned region of an extension job, as traceback produces it: CIGAR operations
/// (`M`/`I`/`D` only) between the start and end cells, in job coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlignedSegment {
    /// Alignment score.
    pub score: i32,
    /// First aligned query base (0-based).
    pub query_start: u32,
    /// One past the last aligned query base.
    pub query_end: u32,
    /// First aligned target base (0-based, relative to the job's target window).
    pub target_start: u32,
    /// One past the last aligned target base.
    pub target_end: u32,
    /// Operations from start to end, adjacent equal kinds merged.
    pub ops: Vec<CigarOp>,
    /// Mismatches (ambiguous bases count as mismatches) + inserted + deleted bases.
    pub edit_distance: u32,
}

impl AlignedSegment {
    /// The full read CIGAR: unaligned query ends become soft clips.
    pub fn cigar_with_clips(&self, query_len: u32) -> Vec<CigarOp> {
        let mut cigar = Vec::with_capacity(self.ops.len() + 2);
        if self.query_start > 0 {
            cigar.push(CigarOp {
                kind: CigarKind::SoftClip,
                len: self.query_start,
            });
        }
        cigar.extend_from_slice(&self.ops);
        if query_len > self.query_end {
            cigar.push(CigarOp {
                kind: CigarKind::SoftClip,
                len: query_len - self.query_end,
            });
        }
        cigar
    }
}

/// Error from a [`Traceback`] implementation.
pub type TracebackFailure = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Turns an extension result into an aligned segment (the finalizer's traceback,
/// `AGENTS.md` §4.2).
///
/// Defined here so the pipeline can finalize alignments without depending on a concrete
/// aligner (DIP, §3); the CPU implementation lives in `mapov-align-cpu` and is injected
/// by the CLI. Implementations must reject a `hit` that is not the job's true best end
/// cell rather than trace from it.
pub trait Traceback: Send {
    /// Traces `job` back from `hit`.
    fn trace(
        &mut self,
        job: &ExtensionJob<'_>,
        hit: &ExtensionHit,
    ) -> Result<AlignedSegment, TracebackFailure>;
}

/// Writes one output record per read, in the order given.
///
/// The pipeline depends on this trait only (DIP, `AGENTS.md` §3); the SAM/BAM/CRAM
/// implementations live in `mapov-io` and are injected by the CLI.
pub trait RecordWriter {
    /// Writer-specific error.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Writes `read`, mapped at `alignment` or unmapped if `None`.
    fn write_record(
        &mut self,
        read: &Read,
        alignment: Option<&Alignment>,
    ) -> Result<(), Self::Error>;

    /// Flushes everything; call once after the last record.
    fn finish(&mut self) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_and_text() {
        let op = |kind, len| CigarOp { kind, len };
        let a = Alignment {
            contig: ContigId(0),
            pos: RefPos(0),
            strand: Strand::Forward,
            mapq: 60,
            cigar: vec![
                op(CigarKind::SoftClip, 3),
                op(CigarKind::Match, 10),
                op(CigarKind::Insertion, 2),
                op(CigarKind::Match, 5),
                op(CigarKind::Deletion, 4),
                op(CigarKind::Match, 1),
            ],
            score: 0,
            edit_distance: 6,
        };
        assert_eq!(a.query_len(), 21);
        assert_eq!(a.reference_len(), 20);
        assert_eq!(cigar_to_string(&a.cigar), "3S10M2I5M4D1M");
        assert_eq!(cigar_to_string(&[]), "*");
    }
}
