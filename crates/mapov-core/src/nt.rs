//! Nucleotide alphabet: 2-bit bases, the unpacked code used by DP kernels, and ASCII
//! classification.
//!
//! Only `A`, `C`, `G`, `T` get a 2-bit code. Every IUPAC ambiguity code (including `N`)
//! is tracked out-of-band by [`crate::AmbiguityMask`] instead of widening the encoding
//! (`AGENTS.md` §2.2). `U` is read as `T` so RNA references can be indexed directly.

/// A definite nucleotide. The discriminant is its 2-bit code.
///
/// The order A=0, C=1, G=2, T=3 makes the complement `3 - code`, which lets packed
/// words be complemented with a single XOR.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Base {
    /// Adenine.
    A = 0,
    /// Cytosine.
    C = 1,
    /// Guanine.
    G = 2,
    /// Thymine (also used for uracil).
    T = 3,
}

impl Base {
    /// All bases in code order.
    pub const ALL: [Base; 4] = [Base::A, Base::C, Base::G, Base::T];

    /// The base for a 2-bit code; only the low two bits of `bits` are used.
    #[inline]
    pub const fn from_bits(bits: u8) -> Base {
        match bits & 3 {
            0 => Base::A,
            1 => Base::C,
            2 => Base::G,
            _ => Base::T,
        }
    }

    /// The 2-bit code.
    #[inline]
    pub const fn bits(self) -> u8 {
        self as u8
    }

    /// Watson–Crick complement.
    #[inline]
    pub const fn complement(self) -> Base {
        Base::from_bits(3 - self.bits())
    }

    /// Upper-case ASCII letter.
    #[inline]
    pub const fn to_ascii(self) -> u8 {
        match self {
            Base::A => b'A',
            Base::C => b'C',
            Base::G => b'G',
            Base::T => b'T',
        }
    }
}

/// Unpacked per-base code used inside DP kernels: `0..=3` are [`Base`] codes and
/// [`CODE_N`] marks an ambiguous base.
///
/// Kernels work on small windows, so one byte per base there costs little and keeps the
/// inner loop free of mask lookups.
pub type NtCode = u8;

/// [`NtCode`] of an ambiguous base (`N` or any other IUPAC ambiguity code).
pub const CODE_N: NtCode = 4;

/// Classification of one ASCII byte of sequence input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsciiNt {
    /// `A C G T U`, either case.
    Base(Base),
    /// `N` or another IUPAC ambiguity code (`R Y S W K M B D H V`), either case.
    Ambiguous,
    /// Anything else, including gap characters (`-`, `.`) and whitespace.
    Invalid,
}

/// Classifies one ASCII byte of sequence input.
#[inline]
pub const fn classify_ascii(byte: u8) -> AsciiNt {
    match byte {
        b'A' | b'a' => AsciiNt::Base(Base::A),
        b'C' | b'c' => AsciiNt::Base(Base::C),
        b'G' | b'g' => AsciiNt::Base(Base::G),
        b'T' | b't' | b'U' | b'u' => AsciiNt::Base(Base::T),
        b'N' | b'n' | b'R' | b'r' | b'Y' | b'y' | b'S' | b's' | b'W' | b'w' | b'K' | b'k'
        | b'M' | b'm' | b'B' | b'b' | b'D' | b'd' | b'H' | b'h' | b'V' | b'v' => AsciiNt::Ambiguous,
        _ => AsciiNt::Invalid,
    }
}

/// Complement of an [`NtCode`]; ambiguous stays ambiguous.
#[inline]
pub const fn complement_code(code: NtCode) -> NtCode {
    if code >= CODE_N { CODE_N } else { 3 - code }
}

/// ASCII letter for an [`NtCode`]; every ambiguous base is written as `N`.
///
/// mapov normalizes all ambiguity codes to `N` on output, as BWA and minimap2 do.
#[inline]
pub const fn code_to_ascii(code: NtCode) -> u8 {
    if code >= CODE_N {
        b'N'
    } else {
        Base::from_bits(code).to_ascii()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complement_is_involution_and_pairs_correctly() {
        assert_eq!(Base::A.complement(), Base::T);
        assert_eq!(Base::C.complement(), Base::G);
        for b in Base::ALL {
            assert_eq!(b.complement().complement(), b);
            assert_eq!(Base::from_bits(b.bits()), b);
        }
        assert_eq!(complement_code(CODE_N), CODE_N);
    }

    #[test]
    fn classifies_every_byte() {
        let mut bases = 0;
        let mut ambiguous = 0;
        for byte in 0..=255u8 {
            match classify_ascii(byte) {
                AsciiNt::Base(b) => {
                    bases += 1;
                    let up = byte.to_ascii_uppercase();
                    let expected = if up == b'U' { b'T' } else { up };
                    assert_eq!(b.to_ascii(), expected);
                }
                AsciiNt::Ambiguous => ambiguous += 1,
                AsciiNt::Invalid => {}
            }
        }
        assert_eq!(bases, 10); // ACGTU x 2 cases
        assert_eq!(ambiguous, 22); // N + 10 IUPAC codes, x 2 cases
        assert_eq!(classify_ascii(b'-'), AsciiNt::Invalid);
        assert_eq!(classify_ascii(b'\n'), AsciiNt::Invalid);
    }
}
