//! Mapping-quality estimate.
//!
//! Integer arithmetic only: floating-point `ln`/`exp` may differ in the last bit between
//! platforms' math libraries, and MAPQ is part of the byte-identical output promise
//! (`AGENTS.md` §2.1).
//!
//! Model (provisional, to be calibrated against ground truth in task 2.8): with ~1 %
//! per-base error, each extra mismatch the second-best placement needs makes it ~100×
//! less likely, i.e. ~20 Phred units. So MAPQ grows by [`PHRED_PER_MISMATCH`] per
//! mismatch-equivalent of score gap (`match + mismatch` score units), capped at
//! [`MAX_MAPQ`]. Equal best and second-best scores (repeats) give 0.

use mapov_core::ScoringScheme;

/// Highest MAPQ mapov reports (as BWA-MEM and minimap2 do).
pub const MAX_MAPQ: u8 = 60;

/// Phred units per mismatch-equivalent of score difference.
pub const PHRED_PER_MISMATCH: i64 = 20;

/// MAPQ from the best and second-best alignment scores of a read.
///
/// `second` is `None` when no other candidate placement was found.
pub fn estimate_mapq(best: i32, second: Option<i32>, scoring: &ScoringScheme) -> u8 {
    if best <= 0 {
        return 0;
    }
    let Some(second) = second else {
        return MAX_MAPQ;
    };
    let gap = i64::from(best) - i64::from(second.max(0));
    if gap <= 0 {
        return 0;
    }
    let unit = i64::from(scoring.match_score() + scoring.mismatch_penalty());
    let q = (PHRED_PER_MISMATCH * gap / unit).min(i64::from(MAX_MAPQ));
    // 0 <= q <= MAX_MAPQ here.
    q as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapq_values() {
        let s = ScoringScheme::default(); // mismatch-equivalent = 5
        assert_eq!(estimate_mapq(150, None, &s), 60);
        assert_eq!(estimate_mapq(150, Some(150), &s), 0);
        assert_eq!(estimate_mapq(150, Some(160), &s), 0);
        assert_eq!(estimate_mapq(150, Some(145), &s), 20);
        assert_eq!(estimate_mapq(150, Some(140), &s), 40);
        assert_eq!(estimate_mapq(150, Some(147), &s), 12);
        assert_eq!(estimate_mapq(150, Some(0), &s), 60);
        assert_eq!(estimate_mapq(0, None, &s), 0);
    }
}
