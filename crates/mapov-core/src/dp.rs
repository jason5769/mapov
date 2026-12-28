//! The one definition of the extension DP and its tie-breaking rules.
//!
//! Every [`crate::ExtensionStrategy`] — CPU scalar, CPU SIMD, any GPU kernel — must
//! compute exactly what this module specifies (`AGENTS.md` §2.1). CPU strategies call
//! the selection functions below directly; GPU shaders re-implement them and are held to
//! them by the Level A equivalence suite.
//!
//! # Recurrence (Gotoh, affine gaps)
//!
//! Query `q` (length `m`) runs down the rows `i`, target `t` (length `n`) along the
//! columns `j`. Cell `(i, j)` covers prefixes `q[..i]` and `t[..j]`; `o` and `e` are
//! [`ScoringScheme::gap_open`] and [`ScoringScheme::gap_extend`], `s` is
//! [`ScoringScheme::substitution`].
//!
//! For interior cells `1 <= i <= m`, `1 <= j <= n`:
//!
//! ```text
//! E[i][j] = select_gap(H[i][j-1] - (o+e), E[i][j-1] - e)   // deletion: consumes target
//! F[i][j] = select_gap(H[i-1][j] - (o+e), F[i-1][j] - e)   // insertion: consumes query
//! H[i][j] = select_h(H[i-1][j-1] + s(q[i-1], t[j-1]), E[i][j], F[i][j], mode)
//! ```
//!
//! Boundary cells (`i == 0` or `j == 0`), never affected by the band:
//!
//! | Cell | [`AlignMode::Local`] | [`AlignMode::SemiGlobal`] |
//! | :--- | :--- | :--- |
//! | `H[0][j]` | `0` | `0` (target start is free) |
//! | `H[i][0]`, `i >= 1` | `0` | `-(o + i*e)` (query prefix inserted) |
//! | `F[i][0]`, `i >= 1` | unreachable | `-(o + i*e)` |
//! | `E[i][0]`, `E[0][j]`, `F[0][j]` | unreachable | unreachable |
//!
//! Interior cells outside the [`Band`] are unreachable in `H`, `E` and `F`.
//!
//! # Unreachable values
//!
//! Unreachable means `-∞`, and anything derived from `-∞` is `-∞`. In `i32` it is
//! represented by [`NEG_INF`]: after every selection, a value below [`REAL_MIN`] is
//! replaced by `NEG_INF` ([`normalize`]). This is exact because every reachable value is
//! `>= REAL_MIN` (proof: a path has at most `m + n <= 2 * MAX_JOB_LEN` steps, each
//! costing at most `2 * MAX_PARAM`), while one step from `NEG_INF` can never climb above
//! `REAL_MIN`.
//!
//! # Tie-breaking
//!
//! * [`select_h`]: diagonal beats deletion beats insertion on equal scores. Traceback
//!   walks backwards, so preferring the diagonal pushes gaps to the **left**: equivalent
//!   gap placements in repeats are always reported left-aligned, the convention variant
//!   callers expect. In local mode, a best candidate `<= 0` becomes `0` with
//!   [`HSource::Start`] (an alignment never starts with a zero-sum prefix).
//! * [`select_gap`]: opening beats extending on equal scores.
//! * Best end cell ([`is_better_end`]): highest score; then smallest target end; then
//!   smallest query end. Candidates are every cell in local mode (plus the empty
//!   alignment, score 0 at `(0, 0)`), and the last row `i == m` (including the boundary
//!   cell `(m, 0)`) in semi-global mode, so a semi-global job always has a result.
//!
//! [`ScoringScheme::gap_open`]: crate::ScoringScheme::gap_open
//! [`ScoringScheme::gap_extend`]: crate::ScoringScheme::gap_extend
//! [`ScoringScheme::substitution`]: crate::ScoringScheme::substitution

use crate::scoring::ScoringScheme;

/// Maximum query or target length of one extension job.
pub const MAX_JOB_LEN: usize = 1 << 20;

/// Sentinel for unreachable DP values (`-2^30`).
pub const NEG_INF: i32 = i32::MIN / 2;

/// Smallest value a reachable DP cell can hold (`-2^29`); see the module docs.
pub const REAL_MIN: i32 = -(1 << 29);

// The exactness argument in the module docs, checked at compile time.
const _: () = {
    let worst_real = 2 * MAX_JOB_LEN as i64 * 2 * crate::scoring::MAX_PARAM as i64;
    assert!(-worst_real >= REAL_MIN as i64);
    // One step from NEG_INF (at most +MAX_PARAM) stays below REAL_MIN.
    assert!((NEG_INF as i64) + (crate::scoring::MAX_PARAM as i64) < REAL_MIN as i64);
    // One step down from NEG_INF does not overflow.
    assert!((NEG_INF as i64) - 2 * (crate::scoring::MAX_PARAM as i64) > i32::MIN as i64);
};

/// Alignment mode of an extension job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AlignMode {
    /// Smith–Waterman: both ends of query and target are free (unaligned query ends
    /// become soft clips).
    Local,
    /// "Glocal": the whole query must align; the target window's ends are free.
    SemiGlobal,
}

/// A diagonal band: interior cell `(i, j)` is computed iff
/// `|(j - i) - diagonal| <= half_width`.
///
/// `diagonal` is where the seed chain predicts the read to start inside the target
/// window; `half_width` bounds the net indel length the job can find.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Band {
    /// Central diagonal `j - i`.
    pub diagonal: i64,
    /// Cells up to this many diagonals away from the centre are computed.
    pub half_width: u32,
}

impl Band {
    /// Whether interior cell `(i, j)` lies inside the band.
    #[inline]
    pub const fn contains(&self, i: usize, j: usize) -> bool {
        // Saturating: any band works, even with an extreme `diagonal`. A saturated
        // distance is >= 2^63 - 1, far outside any half width, as the exact one would be.
        let d = (j as i64 - i as i64).saturating_sub(self.diagonal);
        d.unsigned_abs() <= self.half_width as u64
    }

    /// The column range `j_lo..=j_hi` of row `i` inside the band, clipped to
    /// `1..=target_len`; `None` if the row has no in-band cell.
    #[inline]
    pub fn columns(&self, i: usize, target_len: usize) -> Option<(usize, usize)> {
        // Saturating arithmetic gives the exact result: a bound that saturates lies
        // beyond `1..=target_len` on the same side as the exact bound would.
        let centre = (i as i64).saturating_add(self.diagonal);
        let lo = centre.saturating_sub(self.half_width as i64).max(1);
        let hi = centre
            .saturating_add(self.half_width as i64)
            .min(target_len as i64);
        // Both bounds are within 1..=target_len here, so the casts are lossless.
        (lo <= hi).then_some((lo as usize, hi as usize))
    }
}

/// Which candidate produced an `H` cell (needed by traceback).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HSource {
    /// Local alignment start (value 0).
    Start,
    /// Match or mismatch from `(i-1, j-1)`.
    Diagonal,
    /// End of a deletion (`E`).
    Deletion,
    /// End of an insertion (`F`).
    Insertion,
}

/// Whether a gap cell opened a new gap or extended the previous one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GapSource {
    /// Came from `H` (new gap).
    Open,
    /// Came from the same gap matrix (longer gap).
    Extend,
}

/// Maps every value below [`REAL_MIN`] to [`NEG_INF`].
#[inline]
pub const fn normalize(v: i32) -> i32 {
    if v < REAL_MIN { NEG_INF } else { v }
}

/// Selects `H[i][j]` from its three candidates, applying the tie-breaking rules.
#[inline]
pub const fn select_h(
    diagonal: i32,
    deletion: i32,
    insertion: i32,
    mode: AlignMode,
) -> (i32, HSource) {
    let mut best = diagonal;
    let mut src = HSource::Diagonal;
    if deletion > best {
        best = deletion;
        src = HSource::Deletion;
    }
    if insertion > best {
        best = insertion;
        src = HSource::Insertion;
    }
    if matches!(mode, AlignMode::Local) && best <= 0 {
        return (0, HSource::Start);
    }
    (normalize(best), src)
}

/// Selects a gap cell (`E` or `F`) from "open from `H`" and "extend the gap".
#[inline]
pub const fn select_gap(open: i32, extend: i32) -> (i32, GapSource) {
    if extend > open {
        (normalize(extend), GapSource::Extend)
    } else {
        (normalize(open), GapSource::Open)
    }
}

/// `H[i][0]` for `i >= 1` (also `F[i][0]` in semi-global mode).
#[inline]
pub fn first_column(i: usize, mode: AlignMode, scoring: &ScoringScheme) -> i32 {
    match mode {
        AlignMode::Local => 0,
        // i <= MAX_JOB_LEN and the parameters are <= MAX_PARAM, so this fits in i32
        // (checked by the const assertion above).
        AlignMode::SemiGlobal => -(scoring.gap_cost(i as u32) as i32),
    }
}

/// Whether end cell `a = (score, query_end, target_end)` beats `b` under the best-end
/// tie-breaking rule.
#[inline]
pub const fn is_better_end(a: (i32, u32, u32), b: (i32, u32, u32)) -> bool {
    if a.0 != b.0 {
        return a.0 > b.0;
    }
    if a.2 != b.2 {
        return a.2 < b.2;
    }
    a.1 < b.1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h_ties_prefer_diagonal_then_deletion() {
        let m = AlignMode::SemiGlobal;
        assert_eq!(select_h(5, 5, 5, m), (5, HSource::Diagonal));
        assert_eq!(select_h(4, 5, 5, m), (5, HSource::Deletion));
        assert_eq!(select_h(4, 4, 5, m), (5, HSource::Insertion));
    }

    #[test]
    fn local_floor_wins_ties_at_zero() {
        assert_eq!(select_h(0, -3, -3, AlignMode::Local), (0, HSource::Start));
        assert_eq!(select_h(-1, -3, -3, AlignMode::Local), (0, HSource::Start));
        assert_eq!(
            select_h(-1, -3, -3, AlignMode::SemiGlobal),
            (-1, HSource::Diagonal)
        );
    }

    #[test]
    fn gap_ties_prefer_open() {
        assert_eq!(select_gap(-7, -7), (-7, GapSource::Open));
        assert_eq!(select_gap(-8, -7), (-7, GapSource::Extend));
    }

    #[test]
    fn unreachable_stays_unreachable() {
        let (h, _) = select_h(NEG_INF + 127, NEG_INF - 7, NEG_INF, AlignMode::SemiGlobal);
        assert_eq!(h, NEG_INF);
        assert_eq!(select_gap(NEG_INF - 254, NEG_INF - 127).0, NEG_INF);
        assert_eq!(
            select_h(REAL_MIN, NEG_INF, NEG_INF, AlignMode::SemiGlobal).0,
            REAL_MIN
        );
    }

    #[test]
    fn band_membership_and_columns() {
        let b = Band {
            diagonal: 2,
            half_width: 1,
        };
        assert!(b.contains(1, 2) && b.contains(1, 3) && b.contains(1, 4));
        assert!(!b.contains(1, 1) && !b.contains(1, 5));
        assert_eq!(b.columns(1, 10), Some((2, 4)));
        assert_eq!(b.columns(9, 10), Some((10, 10)));
        assert_eq!(b.columns(10, 10), None);
        let neg = Band {
            diagonal: -5,
            half_width: 2,
        };
        assert_eq!(neg.columns(1, 10), None);
        assert_eq!(neg.columns(4, 10), Some((1, 1)));
        // Extreme diagonals must not overflow.
        for diagonal in [i64::MIN, i64::MAX] {
            let far = Band {
                diagonal,
                half_width: u32::MAX,
            };
            assert_eq!(far.columns(5, 10), None);
            assert!(!far.contains(5, 5));
        }
    }

    #[test]
    fn best_end_ordering() {
        assert!(is_better_end((5, 9, 9), (4, 1, 1)));
        assert!(is_better_end((5, 9, 3), (5, 1, 4)));
        assert!(is_better_end((5, 2, 3), (5, 3, 3)));
        assert!(!is_better_end((5, 3, 3), (5, 3, 3)));
    }

    #[test]
    fn first_column_values() {
        let s = ScoringScheme::default();
        assert_eq!(first_column(3, AlignMode::Local, &s), 0);
        assert_eq!(first_column(3, AlignMode::SemiGlobal, &s), -9);
    }
}
