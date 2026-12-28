//! Read and reference domain types and coordinate newtypes.

use crate::packed::PackedSeq;

/// Highest Phred score representable in FASTQ/SAM (`'~' - 33`).
pub const MAX_PHRED: u8 = 93;

/// Input-order index of a read. The writer uses it to restore input order after
/// parallel and out-of-order processing (`AGENTS.md` §4.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReadId(pub u64);

/// Index of a contig in its reference (and in the SAM `@SQ` order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContigId(pub u32);

/// 0-based position within one contig.
///
/// `u64` because later milestones target references whose contigs exceed `u32` range
/// on concatenated coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RefPos(pub u64);

/// Strand of an alignment relative to the reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Strand {
    /// Read aligns as given.
    Forward,
    /// The read's reverse complement aligns.
    Reverse,
}

/// Errors constructing domain types.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RecordError {
    /// Quality string length differs from the sequence length.
    #[error("read '{name}': {qual_len} quality values for {seq_len} bases")]
    QualityLength {
        /// Read name.
        name: String,
        /// Number of bases.
        seq_len: usize,
        /// Number of quality values.
        qual_len: usize,
    },
    /// A quality value above [`MAX_PHRED`].
    #[error("read '{name}': quality {value} at position {pos} exceeds {MAX_PHRED}")]
    QualityRange {
        /// Read name.
        name: String,
        /// 0-based position.
        pos: usize,
        /// The offending Phred value.
        value: u8,
    },
}

/// A sequencing read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    name: String,
    seq: PackedSeq,
    qual: Option<Vec<u8>>,
}

impl Read {
    /// Creates a read. `qual` holds Phred scores (not ASCII), one per base, or `None`
    /// for FASTA input.
    pub fn new(name: String, seq: PackedSeq, qual: Option<Vec<u8>>) -> Result<Self, RecordError> {
        if let Some(q) = &qual {
            if q.len() != seq.len() {
                return Err(RecordError::QualityLength {
                    name,
                    seq_len: seq.len(),
                    qual_len: q.len(),
                });
            }
            if let Some(pos) = q.iter().position(|&v| v > MAX_PHRED) {
                let value = q[pos];
                return Err(RecordError::QualityRange { name, pos, value });
            }
        }
        Ok(Self { name, seq, qual })
    }

    /// Read name (first word of the FASTA/FASTQ header).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Packed bases.
    pub fn seq(&self) -> &PackedSeq {
        &self.seq
    }

    /// Phred scores, if the input had them.
    pub fn qual(&self) -> Option<&[u8]> {
        self.qual.as_deref()
    }

    /// Number of bases.
    pub fn len(&self) -> usize {
        self.seq.len()
    }

    /// Whether the read has no bases.
    pub fn is_empty(&self) -> bool {
        self.seq.is_empty()
    }
}

/// One reference sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contig {
    /// Name (first word of the FASTA header); used as SAM `RNAME`.
    pub name: String,
    /// Packed bases.
    pub seq: PackedSeq,
}

impl Contig {
    /// Contig length in bases.
    pub fn len(&self) -> usize {
        self.seq.len()
    }

    /// Whether the contig is empty.
    pub fn is_empty(&self) -> bool {
        self.seq.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_validates_qualities() {
        let seq = PackedSeq::from_ascii(b"ACGT").unwrap();
        assert!(Read::new("r".into(), seq.clone(), Some(vec![30; 4])).is_ok());
        assert!(Read::new("r".into(), seq.clone(), None).is_ok());
        assert!(matches!(
            Read::new("r".into(), seq.clone(), Some(vec![30; 3])),
            Err(RecordError::QualityLength { .. })
        ));
        assert!(matches!(
            Read::new("r".into(), seq, Some(vec![30, 94, 30, 30])),
            Err(RecordError::QualityRange {
                pos: 1,
                value: 94,
                ..
            })
        ));
    }
}
