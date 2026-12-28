//! 2-bit packed nucleotide sequences with an out-of-band ambiguity mask.
//!
//! Layout: base `i` lives in word `i / 32` at bits `2 * (i % 32) ..= 2 * (i % 32) + 1`
//! (little-end first). Ambiguous positions are stored as code `0` in the words and
//! recorded in the [`AmbiguityMask`]. Unused high bits of the last word are zero. This
//! makes the representation **canonical**: equal sequences have equal words, so on-disk
//! indexes built from the same input are byte-identical (`AGENTS.md` §2.1).

use std::ops::Range;

use crate::nt::{AsciiNt, Base, CODE_N, NtCode, classify_ascii, code_to_ascii, complement_code};

/// Bases stored per `u64` word.
pub const BASES_PER_WORD: usize = 32;

/// Errors from building or slicing packed sequences.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SeqError {
    /// An input byte is neither a base nor an IUPAC ambiguity code.
    #[error("invalid nucleotide byte 0x{byte:02x} ({shown}) at position {pos}", shown = (*byte as char).escape_default())]
    InvalidByte {
        /// 0-based position in the sequence.
        pos: usize,
        /// The offending byte.
        byte: u8,
    },
    /// An [`NtCode`] above [`CODE_N`].
    #[error("invalid nucleotide code {code} at position {pos}")]
    InvalidCode {
        /// 0-based position in the sequence.
        pos: usize,
        /// The offending code.
        code: u8,
    },
    /// A requested range does not lie inside the sequence.
    #[error("range {start}..{end} out of bounds for sequence of length {len}")]
    OutOfBounds {
        /// Range start.
        start: usize,
        /// Range end (exclusive).
        end: usize,
        /// Sequence length.
        len: usize,
    },
    /// Raw parts passed to [`PackedSeq::from_parts`] break an invariant.
    #[error("inconsistent packed sequence parts: {0}")]
    InvalidParts(&'static str),
}

/// A half-open run `[start, end)` of ambiguous positions.
///
/// `#[repr(C)]` with fixed-width fields so runs can later be stored in, and read from,
/// a memory-mapped index without conversion.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AmbigRun {
    /// First ambiguous position.
    pub start: u64,
    /// One past the last ambiguous position.
    pub end: u64,
}

/// Sparse set of ambiguous positions, stored as sorted, non-empty, non-touching runs.
///
/// References have few long `N` stretches (assembly gaps) and reads have a handful of
/// isolated `N`s, so runs are far smaller than a per-base bitmap.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AmbiguityMask {
    runs: Vec<AmbigRun>,
}

impl AmbiguityMask {
    /// An empty mask.
    pub const fn new() -> Self {
        Self { runs: Vec::new() }
    }

    /// Builds a mask from runs, checking that they are non-empty, sorted and do not
    /// overlap or touch (touching runs must be merged, to keep the form canonical).
    pub fn from_runs(runs: Vec<AmbigRun>) -> Result<Self, SeqError> {
        let mut prev_end: Option<u64> = None;
        for run in &runs {
            if run.start >= run.end {
                return Err(SeqError::InvalidParts("empty ambiguity run"));
            }
            if prev_end.is_some_and(|e| run.start <= e) {
                return Err(SeqError::InvalidParts(
                    "ambiguity runs unsorted, overlapping or touching",
                ));
            }
            prev_end = Some(run.end);
        }
        Ok(Self { runs })
    }

    /// The runs, sorted by position.
    pub fn runs(&self) -> &[AmbigRun] {
        &self.runs
    }

    /// Number of ambiguous positions.
    pub fn count(&self) -> u64 {
        self.runs.iter().map(|r| r.end - r.start).sum()
    }

    /// Whether `pos` is ambiguous.
    pub fn contains(&self, pos: u64) -> bool {
        runs_contain(&self.runs, pos)
    }

    /// Marks `pos` ambiguous. Positions must be pushed in strictly increasing order.
    fn push(&mut self, pos: u64) {
        match self.runs.last_mut() {
            Some(last) if last.end == pos => last.end += 1,
            _ => self.runs.push(AmbigRun {
                start: pos,
                end: pos + 1,
            }),
        }
    }
}

fn runs_contain(runs: &[AmbigRun], pos: u64) -> bool {
    let idx = runs.partition_point(|r| r.end <= pos);
    runs.get(idx).is_some_and(|r| r.start <= pos)
}

/// An owned 2-bit packed nucleotide sequence with its ambiguity mask.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PackedSeq {
    words: Vec<u64>,
    len: usize,
    mask: AmbiguityMask,
}

impl PackedSeq {
    /// Packs ASCII sequence text (case-insensitive; IUPAC codes become ambiguous).
    pub fn from_ascii(seq: &[u8]) -> Result<Self, SeqError> {
        let mut b = PackedSeqBuilder::with_capacity(seq.len());
        b.push_ascii(seq)?;
        Ok(b.finish())
    }

    /// Packs [`NtCode`]s.
    pub fn from_codes(codes: &[NtCode]) -> Result<Self, SeqError> {
        let mut b = PackedSeqBuilder::with_capacity(codes.len());
        for &c in codes {
            b.push_code(c)?;
        }
        Ok(b.finish())
    }

    /// Reassembles a sequence from raw parts (e.g. read back from an index file),
    /// validating every invariant of the canonical layout.
    pub fn from_parts(words: Vec<u64>, len: usize, mask: AmbiguityMask) -> Result<Self, SeqError> {
        if words.len() != len.div_ceil(BASES_PER_WORD) {
            return Err(SeqError::InvalidParts("word count does not match length"));
        }
        let tail = len % BASES_PER_WORD;
        if tail != 0 && words.last().is_some_and(|w| w >> (2 * tail) != 0) {
            return Err(SeqError::InvalidParts(
                "unused bits of last word are not zero",
            ));
        }
        for run in mask.runs() {
            if run.end > len as u64 {
                return Err(SeqError::InvalidParts("ambiguity run beyond sequence end"));
            }
            for pos in run.start..run.end {
                if bits_at(&words, pos as usize) != 0 {
                    return Err(SeqError::InvalidParts(
                        "ambiguous position with non-zero bits",
                    ));
                }
            }
        }
        Ok(Self { words, len, mask })
    }

    /// Number of bases.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the sequence has no bases.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The packed words (see the module docs for the layout).
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// The ambiguity mask.
    pub fn mask(&self) -> &AmbiguityMask {
        &self.mask
    }

    /// A borrowed view of the whole sequence.
    pub fn view(&self) -> PackedSeqView<'_> {
        PackedSeqView {
            words: &self.words,
            runs: self.mask.runs(),
            offset: 0,
            len: self.len,
        }
    }

    /// A borrowed view of `range`.
    pub fn slice(&self, range: Range<usize>) -> Result<PackedSeqView<'_>, SeqError> {
        self.view().slice(range)
    }

    /// The code at `pos`, or `None` past the end.
    pub fn get(&self, pos: usize) -> Option<NtCode> {
        self.view().get(pos)
    }

    /// Reverse complement (ambiguous positions stay ambiguous).
    pub fn reverse_complement(&self) -> PackedSeq {
        self.view().reverse_complement()
    }

    /// Upper-case ASCII; ambiguous positions become `N`.
    pub fn to_ascii(&self) -> Vec<u8> {
        self.view().to_ascii()
    }
}

#[inline]
fn bits_at(words: &[u64], pos: usize) -> u8 {
    // Callers guarantee `pos` is in range; `words[...]` would panic otherwise, which can
    // only happen through a bug in this module, never through user input.
    ((words[pos / BASES_PER_WORD] >> (2 * (pos % BASES_PER_WORD))) & 3) as u8
}

/// Builds a [`PackedSeq`] incrementally, e.g. line by line from a FASTA file, without
/// holding the text.
#[derive(Clone, Debug, Default)]
pub struct PackedSeqBuilder {
    words: Vec<u64>,
    len: usize,
    mask: AmbiguityMask,
}

impl PackedSeqBuilder {
    /// An empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty builder with room for `bases` bases.
    pub fn with_capacity(bases: usize) -> Self {
        Self {
            words: Vec::with_capacity(bases.div_ceil(BASES_PER_WORD)),
            len: 0,
            mask: AmbiguityMask::new(),
        }
    }

    /// Bases pushed so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether nothing has been pushed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Appends ASCII sequence text. On error nothing after the offending byte is
    /// appended; the reported position counts from the start of the whole sequence.
    pub fn push_ascii(&mut self, text: &[u8]) -> Result<(), SeqError> {
        for &byte in text {
            match classify_ascii(byte) {
                AsciiNt::Base(b) => self.push_bits(b.bits()),
                AsciiNt::Ambiguous => self.push_ambiguous(),
                AsciiNt::Invalid => {
                    return Err(SeqError::InvalidByte {
                        pos: self.len,
                        byte,
                    });
                }
            }
        }
        Ok(())
    }

    /// Appends one [`NtCode`].
    pub fn push_code(&mut self, code: NtCode) -> Result<(), SeqError> {
        match code {
            0..=3 => self.push_bits(code),
            CODE_N => self.push_ambiguous(),
            _ => {
                return Err(SeqError::InvalidCode {
                    pos: self.len,
                    code,
                });
            }
        }
        Ok(())
    }

    /// Appends one definite base.
    pub fn push_base(&mut self, base: Base) {
        self.push_bits(base.bits());
    }

    fn push_ambiguous(&mut self) {
        self.mask.push(self.len as u64);
        self.push_bits(0);
    }

    #[inline]
    fn push_bits(&mut self, bits: u8) {
        let slot = self.len % BASES_PER_WORD;
        if slot == 0 {
            self.words.push(0);
        }
        if let Some(w) = self.words.last_mut() {
            *w |= u64::from(bits & 3) << (2 * slot);
        }
        self.len += 1;
    }

    /// Finishes the sequence.
    pub fn finish(self) -> PackedSeq {
        PackedSeq {
            words: self.words,
            len: self.len,
            mask: self.mask,
        }
    }
}

/// A borrowed window `[offset, offset + len)` of a packed sequence.
///
/// Views are cheap to copy and do not own data, so a reference index (possibly memory
/// mapped) can hand out candidate windows to extension jobs without copying.
#[derive(Clone, Copy, Debug)]
pub struct PackedSeqView<'a> {
    words: &'a [u64],
    runs: &'a [AmbigRun],
    offset: usize,
    len: usize,
}

impl<'a> PackedSeqView<'a> {
    /// A view over borrowed raw parts, e.g. a contig inside a memory-mapped index.
    ///
    /// Checks in `O(runs)` everything memory safety and correct decoding depend on: enough
    /// words for `len` bases, and runs that are non-empty, sorted, non-touching and inside
    /// the sequence. Bits under ambiguous positions are not inspected (the mask overrides
    /// them), so a large mapped contig is not scanned.
    pub fn from_parts(
        words: &'a [u64],
        runs: &'a [AmbigRun],
        len: usize,
    ) -> Result<Self, SeqError> {
        if words.len() < len.div_ceil(BASES_PER_WORD) {
            return Err(SeqError::InvalidParts("too few words for length"));
        }
        let mut prev_end: Option<u64> = None;
        for run in runs {
            if run.start >= run.end || run.end > len as u64 {
                return Err(SeqError::InvalidParts(
                    "ambiguity run empty or out of range",
                ));
            }
            if prev_end.is_some_and(|e| run.start <= e) {
                return Err(SeqError::InvalidParts(
                    "ambiguity runs unsorted, overlapping or touching",
                ));
            }
            prev_end = Some(run.end);
        }
        Ok(Self {
            words,
            runs,
            offset: 0,
            len,
        })
    }

    /// Number of bases in the view.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the view is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The code at `pos` (relative to the view), or `None` past the end.
    pub fn get(&self, pos: usize) -> Option<NtCode> {
        if pos >= self.len {
            return None;
        }
        let abs = self.offset + pos;
        if runs_contain(self.runs, abs as u64) {
            Some(CODE_N)
        } else {
            Some(bits_at(self.words, abs))
        }
    }

    /// A sub-view; `range` is relative to this view.
    pub fn slice(&self, range: Range<usize>) -> Result<PackedSeqView<'a>, SeqError> {
        if range.start > range.end || range.end > self.len {
            return Err(SeqError::OutOfBounds {
                start: range.start,
                end: range.end,
                len: self.len,
            });
        }
        Ok(PackedSeqView {
            words: self.words,
            runs: self.runs,
            offset: self.offset + range.start,
            len: range.end - range.start,
        })
    }

    /// Ambiguous runs intersecting the view, clipped and relative to the view start.
    pub fn ambiguous_runs(&self) -> impl Iterator<Item = Range<usize>> + 'a {
        let start = self.offset as u64;
        let end = (self.offset + self.len) as u64;
        let first = self.runs.partition_point(|r| r.end <= start);
        self.runs[first..]
            .iter()
            .take_while(move |r| r.start < end)
            .map(move |r| (r.start.max(start) - start) as usize..(r.end.min(end) - start) as usize)
    }

    /// Writes the view's codes into `out` (cleared first). This is the hot-path decoder
    /// for DP kernels: bits are decoded word-wise, then the sparse mask is overlaid.
    pub fn unpack_codes_into(&self, out: &mut Vec<NtCode>) {
        out.clear();
        out.reserve(self.len);
        for pos in self.offset..self.offset + self.len {
            out.push(bits_at(self.words, pos));
        }
        for run in self.ambiguous_runs() {
            out[run].fill(CODE_N);
        }
    }

    /// Writes the reverse complement's codes into `out` (cleared first).
    pub fn unpack_revcomp_codes_into(&self, out: &mut Vec<NtCode>) {
        self.unpack_codes_into(out);
        out.reverse();
        for c in out.iter_mut() {
            *c = complement_code(*c);
        }
    }

    /// The view's codes as a new vector.
    pub fn to_codes(&self) -> Vec<NtCode> {
        let mut v = Vec::new();
        self.unpack_codes_into(&mut v);
        v
    }

    /// An owned copy of the view.
    pub fn to_packed(&self) -> PackedSeq {
        let mut b = PackedSeqBuilder::with_capacity(self.len);
        self.extend_builder(&mut b, false);
        b.finish()
    }

    /// Owned reverse complement of the view.
    pub fn reverse_complement(&self) -> PackedSeq {
        let mut b = PackedSeqBuilder::with_capacity(self.len);
        self.extend_builder(&mut b, true);
        b.finish()
    }

    fn extend_builder(&self, b: &mut PackedSeqBuilder, revcomp: bool) {
        let mut codes = Vec::new();
        if revcomp {
            self.unpack_revcomp_codes_into(&mut codes);
        } else {
            self.unpack_codes_into(&mut codes);
        }
        for c in codes {
            if c == CODE_N {
                b.push_ambiguous();
            } else {
                b.push_bits(c);
            }
        }
    }

    /// Upper-case ASCII; ambiguous positions become `N`.
    pub fn to_ascii(&self) -> Vec<u8> {
        self.to_codes().into_iter().map(code_to_ascii).collect()
    }
}

impl PartialEq for PackedSeqView<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.to_codes() == other.to_codes()
    }
}

impl Eq for PackedSeqView<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64, so tests need no RNG dependency.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    fn random_ascii(rng: &mut Rng, len: usize) -> Vec<u8> {
        const ALPHABET: &[u8] = b"ACGTACGTACGTACGTacgtNNRYn";
        (0..len)
            .map(|_| ALPHABET[(rng.next() % ALPHABET.len() as u64) as usize])
            .collect()
    }

    fn normalize(text: &[u8]) -> Vec<u8> {
        text.iter()
            .map(|&b| match classify_ascii(b) {
                AsciiNt::Base(base) => base.to_ascii(),
                _ => b'N',
            })
            .collect()
    }

    #[test]
    fn roundtrip_across_word_boundaries() {
        let mut rng = Rng(1);
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 200] {
            let text = random_ascii(&mut rng, len);
            let seq = PackedSeq::from_ascii(&text).unwrap();
            assert_eq!(seq.len(), len);
            assert_eq!(seq.to_ascii(), normalize(&text));
            let rebuilt =
                PackedSeq::from_parts(seq.words().to_vec(), seq.len(), seq.mask().clone()).unwrap();
            assert_eq!(rebuilt, seq);
        }
    }

    #[test]
    fn mask_merges_adjacent_positions() {
        let seq = PackedSeq::from_ascii(b"ANNNCGNTn").unwrap();
        assert_eq!(
            seq.mask().runs(),
            &[
                AmbigRun { start: 1, end: 4 },
                AmbigRun { start: 6, end: 7 },
                AmbigRun { start: 8, end: 9 }
            ]
        );
        assert_eq!(seq.mask().count(), 5);
        assert!(seq.mask().contains(3));
        assert!(!seq.mask().contains(4));
    }

    #[test]
    fn ambiguous_bits_are_zero_so_layout_is_canonical() {
        // Different ambiguity letters must give identical packed sequences.
        assert_eq!(
            PackedSeq::from_ascii(b"ACRT").unwrap(),
            PackedSeq::from_ascii(b"acnt").unwrap()
        );
        assert_eq!(PackedSeq::from_ascii(b"N").unwrap().words(), &[0]);
    }

    #[test]
    fn invalid_byte_reports_absolute_position() {
        let mut b = PackedSeqBuilder::new();
        b.push_ascii(b"ACGT").unwrap();
        let err = b.push_ascii(b"AC-G").unwrap_err();
        assert_eq!(err, SeqError::InvalidByte { pos: 6, byte: b'-' });
        assert!(PackedSeq::from_codes(&[0, 5]).is_err());
    }

    #[test]
    fn view_from_parts_checks_bounds() {
        let s = PackedSeq::from_ascii(b"ACGTNNACGT").unwrap();
        let v = PackedSeqView::from_parts(s.words(), s.mask().runs(), s.len()).unwrap();
        assert_eq!(v, s.view());
        assert!(PackedSeqView::from_parts(&[], &[], 1).is_err());
        let run = |start, end| AmbigRun { start, end };
        assert!(PackedSeqView::from_parts(s.words(), &[run(9, 11)], 10).is_err());
        assert!(PackedSeqView::from_parts(s.words(), &[run(3, 3)], 10).is_err());
        assert!(PackedSeqView::from_parts(s.words(), &[run(4, 6), run(1, 2)], 10).is_err());
    }

    #[test]
    fn from_parts_rejects_broken_invariants() {
        let m = AmbiguityMask::new;
        assert!(PackedSeq::from_parts(vec![], 1, m()).is_err());
        assert!(PackedSeq::from_parts(vec![1 << 2], 1, m()).is_err());
        let run = |s, e| AmbiguityMask::from_runs(vec![AmbigRun { start: s, end: e }]).unwrap();
        assert!(PackedSeq::from_parts(vec![0], 1, run(0, 2)).is_err());
        assert!(PackedSeq::from_parts(vec![3], 1, run(0, 1)).is_err());
        assert!(AmbiguityMask::from_runs(vec![AmbigRun { start: 2, end: 2 }]).is_err());
        assert!(
            AmbiguityMask::from_runs(vec![
                AmbigRun { start: 0, end: 2 },
                AmbigRun { start: 2, end: 3 }
            ])
            .is_err()
        );
    }

    #[test]
    fn views_slice_and_clip_runs() {
        let seq = PackedSeq::from_ascii(b"ACGTNNNNACGTACGTNNAC").unwrap();
        let v = seq.slice(6..18).unwrap();
        assert_eq!(v.to_ascii(), b"NNACGTACGTNN");
        assert_eq!(v.ambiguous_runs().collect::<Vec<_>>(), vec![0..2, 10..12]);
        let inner = v.slice(2..10).unwrap();
        assert_eq!(inner.to_ascii(), b"ACGTACGT");
        assert_eq!(inner.ambiguous_runs().count(), 0);
        assert_eq!(inner.get(0), Some(0));
        assert_eq!(inner.get(8), None);
        assert!(v.slice(5..13).is_err());
        assert!(seq.slice(0..21).is_err());
        assert_eq!(
            inner.to_packed(),
            PackedSeq::from_ascii(b"ACGTACGT").unwrap()
        );
    }

    #[test]
    fn reverse_complement_matches_text_definition() {
        let mut rng = Rng(7);
        for len in [0, 1, 33, 100] {
            let text = random_ascii(&mut rng, len);
            let seq = PackedSeq::from_ascii(&text).unwrap();
            let expected: Vec<u8> = normalize(&text)
                .iter()
                .rev()
                .map(|&b| match b {
                    b'A' => b'T',
                    b'C' => b'G',
                    b'G' => b'C',
                    b'T' => b'A',
                    _ => b'N',
                })
                .collect();
            let rc = seq.reverse_complement();
            assert_eq!(rc.to_ascii(), expected);
            assert_eq!(rc.reverse_complement(), seq);
            let mut codes = Vec::new();
            seq.view().unpack_revcomp_codes_into(&mut codes);
            assert_eq!(codes, rc.view().to_codes());
        }
    }
}
