//! Scoring scheme: substitution scores and affine gap costs.

use crate::nt::{CODE_N, NtCode};

/// Largest allowed value of any scoring parameter.
///
/// Together with [`crate::dp::MAX_JOB_LEN`] this guarantees that every reachable DP
/// value fits in `i32` with room for the unreachable sentinel (see [`crate::dp`]), and
/// that parameters fit the 8-bit specialization constants of narrow GPU kernels.
pub const MAX_PARAM: i32 = 127;

/// Errors validating a [`ScoringScheme`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScoringError {
    /// A parameter is outside its allowed range.
    #[error("{name} = {value} is outside the allowed range {min}..={max}")]
    OutOfRange {
        /// Parameter name.
        name: &'static str,
        /// Given value.
        value: i32,
        /// Smallest allowed value.
        min: i32,
        /// Largest allowed value.
        max: i32,
    },
}

/// Match/mismatch scores and affine gap costs.
///
/// All penalties are stored as non-negative magnitudes. A gap of length `L` costs
/// `gap_open + L * gap_extend` (BWA-MEM convention), so a 1 bp gap costs
/// `gap_open + gap_extend`. Any comparison involving an ambiguous base (on either side,
/// including `N` vs `N`) scores `-ambiguous_penalty`.
///
/// Scoring parameters are fixed when a strategy is constructed (GPU kernels bake them
/// into specialization constants, `AGENTS.md` §4.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScoringScheme {
    match_score: i32,
    mismatch_penalty: i32,
    gap_open: i32,
    gap_extend: i32,
    ambiguous_penalty: i32,
}

impl Default for ScoringScheme {
    /// BWA-MEM's defaults: match 1, mismatch 4, gap open 6, gap extend 1, ambiguous 1.
    fn default() -> Self {
        Self {
            match_score: 1,
            mismatch_penalty: 4,
            gap_open: 6,
            gap_extend: 1,
            ambiguous_penalty: 1,
        }
    }
}

impl ScoringScheme {
    /// Creates a scheme, checking ranges: `match_score` and `gap_extend` in
    /// `1..=MAX_PARAM` (a zero extension cost would make gap length unbounded), the other
    /// penalties in `0..=MAX_PARAM`.
    pub fn new(
        match_score: i32,
        mismatch_penalty: i32,
        gap_open: i32,
        gap_extend: i32,
        ambiguous_penalty: i32,
    ) -> Result<Self, ScoringError> {
        check("match_score", match_score, 1)?;
        check("mismatch_penalty", mismatch_penalty, 0)?;
        check("gap_open", gap_open, 0)?;
        check("gap_extend", gap_extend, 1)?;
        check("ambiguous_penalty", ambiguous_penalty, 0)?;
        Ok(Self {
            match_score,
            mismatch_penalty,
            gap_open,
            gap_extend,
            ambiguous_penalty,
        })
    }

    /// Score of a match (positive).
    pub const fn match_score(&self) -> i32 {
        self.match_score
    }

    /// Penalty of a mismatch (non-negative magnitude).
    pub const fn mismatch_penalty(&self) -> i32 {
        self.mismatch_penalty
    }

    /// Gap open penalty (non-negative magnitude).
    pub const fn gap_open(&self) -> i32 {
        self.gap_open
    }

    /// Gap extension penalty per base (positive magnitude).
    pub const fn gap_extend(&self) -> i32 {
        self.gap_extend
    }

    /// Penalty for any comparison involving an ambiguous base.
    pub const fn ambiguous_penalty(&self) -> i32 {
        self.ambiguous_penalty
    }

    /// Cost (positive magnitude) of opening a gap and extending it by its first base.
    pub const fn gap_open_extend(&self) -> i32 {
        self.gap_open + self.gap_extend
    }

    /// Cost (positive magnitude) of a gap of `len >= 1` bases.
    pub const fn gap_cost(&self, len: u32) -> i64 {
        self.gap_open as i64 + len as i64 * self.gap_extend as i64
    }

    /// Substitution score of query code `q` against target code `t`.
    #[inline]
    pub const fn substitution(&self, q: NtCode, t: NtCode) -> i32 {
        if q >= CODE_N || t >= CODE_N {
            -self.ambiguous_penalty
        } else if q == t {
            self.match_score
        } else {
            -self.mismatch_penalty
        }
    }

    /// Upper bound of any alignment score for a query of `query_len` bases.
    ///
    /// Strategies with narrow arithmetic use this to decide up front whether a job can
    /// saturate, and must report [`crate::ExtensionOutcome::Saturated`] rather than a
    /// wrapped or clamped score (`AGENTS.md` §6.2).
    pub const fn max_score(&self, query_len: usize) -> i64 {
        query_len as i64 * self.match_score as i64
    }
}

fn check(name: &'static str, value: i32, min: i32) -> Result<(), ScoringError> {
    if (min..=MAX_PARAM).contains(&value) {
        Ok(())
    } else {
        Err(ScoringError::OutOfRange {
            name,
            value,
            min,
            max: MAX_PARAM,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_bwa_mem() {
        let s = ScoringScheme::default();
        assert_eq!(s, ScoringScheme::new(1, 4, 6, 1, 1).unwrap());
        assert_eq!(s.gap_cost(1), 7);
        assert_eq!(s.gap_cost(10), 16);
        assert_eq!(s.gap_open_extend(), 7);
    }

    #[test]
    fn substitution_rules() {
        let s = ScoringScheme::new(2, 8, 12, 2, 3).unwrap();
        assert_eq!(s.substitution(0, 0), 2);
        assert_eq!(s.substitution(0, 1), -8);
        assert_eq!(s.substitution(CODE_N, 1), -3);
        assert_eq!(s.substitution(2, CODE_N), -3);
        assert_eq!(s.substitution(CODE_N, CODE_N), -3);
    }

    #[test]
    fn rejects_out_of_range() {
        assert!(ScoringScheme::new(0, 4, 6, 1, 1).is_err());
        assert!(ScoringScheme::new(1, -1, 6, 1, 1).is_err());
        assert!(ScoringScheme::new(1, 4, 6, 0, 1).is_err());
        assert!(ScoringScheme::new(1, 4, 128, 1, 1).is_err());
        assert!(ScoringScheme::new(127, 127, 127, 127, 127).is_ok());
    }
}
