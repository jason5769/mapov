//! Canonical `(w, k)` minimizers: the one definition shared by index build and read
//! seeding. If the two ever disagreed, seeds would silently be lost, so `mapov-seed`
//! calls this module rather than re-implementing it.
//!
//! # Definition
//!
//! * A k-mer is **valid** if it contains no ambiguous base and is not its own reverse
//!   complement (such palindromes have no defined strand). Its **canonical** value is the
//!   smaller of the 2-bit encodings of the forward and reverse-complement strings; it is
//!   **reverse** if the reverse complement is the smaller one.
//! * Its hash is [`hash64`] of the canonical value (invertible, so distinct k-mers never
//!   collide).
//! * For every window of `w` consecutive k-mer start positions, the minimizer is the
//!   valid k-mer with the smallest hash; ties go to the **leftmost** position. Each
//!   position is reported once, in increasing order, even if it wins many windows.
//! * If the sequence has fewer than `w` k-mer positions but at least one valid k-mer, the
//!   smallest-hash (leftmost) valid k-mer is reported, so short reads still get a seed.

use mapov_core::{CODE_N, PackedSeqView};

/// Largest supported k (a k-mer must fit in 62 bits of a `u64`).
pub const MAX_K: u8 = 31;
/// Smallest supported k.
pub const MIN_K: u8 = 5;

/// Errors for invalid minimizer parameters.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ParamError {
    /// k outside `MIN_K..=MAX_K`.
    #[error("k = {0} is outside {MIN_K}..={MAX_K}")]
    K(u8),
    /// w is zero.
    #[error("w must be at least 1")]
    W,
}

/// Minimizer parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MinimizerParams {
    k: u8,
    w: u8,
}

impl Default for MinimizerParams {
    /// `k = 19, w = 10`: ~2 seeds per 11 bases, specific enough for references of up to a
    /// few hundred Mbp, and 150 bp reads with ~1 % error keep many error-free k-mers.
    fn default() -> Self {
        Self { k: 19, w: 10 }
    }
}

impl MinimizerParams {
    /// Validated parameters.
    pub fn new(k: u8, w: u8) -> Result<Self, ParamError> {
        if !(MIN_K..=MAX_K).contains(&k) {
            return Err(ParamError::K(k));
        }
        if w == 0 {
            return Err(ParamError::W);
        }
        Ok(Self { k, w })
    }

    /// k-mer length.
    pub const fn k(&self) -> u8 {
        self.k
    }

    /// Window length in k-mers.
    pub const fn w(&self) -> u8 {
        self.w
    }
}

/// One minimizer occurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Minimizer {
    /// [`hash64`] of the canonical k-mer.
    pub hash: u64,
    /// Start of the k-mer in the sequence (0-based, forward strand).
    pub pos: u64,
    /// Whether the canonical k-mer is the reverse complement of the forward string.
    pub reverse: bool,
}

/// Invertible integer hash (Thomas Wang's 64-bit mix restricted to `mask`), as used by
/// minimap2: spreads similar k-mers apart so minimizers are not biased to poly-A.
#[inline]
pub const fn hash64(key: u64, mask: u64) -> u64 {
    let mut key = (!key).wrapping_add(key << 21) & mask;
    key ^= key >> 24;
    key = key.wrapping_add(key << 3).wrapping_add(key << 8) & mask;
    key ^= key >> 14;
    key = key.wrapping_add(key << 2).wrapping_add(key << 4) & mask;
    key ^= key >> 28;
    key.wrapping_add(key << 31) & mask
}

/// Bases decoded per step, bounding scratch memory for long contigs.
const CHUNK: usize = 1 << 16;

/// Reusable state for computing minimizers (avoids per-read allocation).
#[derive(Default)]
pub struct MinimizerScratch {
    codes: Vec<u8>,
    /// Monotone queue of candidate `(hash, pos, reverse)`; hashes non-decreasing.
    queue: std::collections::VecDeque<Minimizer>,
}

/// Appends the minimizers of `seq` to `out` in increasing position order.
pub fn minimizers(
    seq: PackedSeqView<'_>,
    params: MinimizerParams,
    scratch: &mut MinimizerScratch,
    out: &mut Vec<Minimizer>,
) {
    let k = usize::from(params.k);
    let w = params.w as u64;
    let mask = (1u64 << (2 * k)) - 1;
    let shift = 2 * (k as u64 - 1);
    let (mut fwd, mut rc) = (0u64, 0u64);
    let mut valid_run = 0usize;
    let mut last_emitted: Option<u64> = None;
    let queue = &mut scratch.queue;
    queue.clear();
    let n = seq.len();

    let mut chunk_start = 0;
    while chunk_start < n {
        let chunk_end = (chunk_start + CHUNK).min(n);
        // In range by construction, so the slice cannot fail; an empty chunk would only
        // end the loop early.
        let Ok(view) = seq.slice(chunk_start..chunk_end) else {
            break;
        };
        view.unpack_codes_into(&mut scratch.codes);
        for (off, &c) in scratch.codes.iter().enumerate() {
            let i = (chunk_start + off) as u64; // position of the k-mer's last base
            if c == CODE_N {
                valid_run = 0;
            } else {
                let c = u64::from(c);
                fwd = ((fwd << 2) | c) & mask;
                rc = (rc >> 2) | ((3 - c) << shift);
                valid_run += 1;
            }
            if i + 1 < k as u64 {
                continue;
            }
            let s = i + 1 - k as u64; // k-mer start
            if valid_run >= k && fwd != rc {
                let reverse = rc < fwd;
                let m = Minimizer {
                    hash: hash64(if reverse { rc } else { fwd }, mask),
                    pos: s,
                    reverse,
                };
                // Strictly greater: an equal earlier hash stays in front (leftmost wins).
                while queue.back().is_some_and(|b| b.hash > m.hash) {
                    queue.pop_back();
                }
                queue.push_back(m);
            }
            if s + 1 >= w {
                let window_start = s + 1 - w;
                while queue.front().is_some_and(|f| f.pos < window_start) {
                    queue.pop_front();
                }
                if let Some(&f) = queue.front() {
                    if last_emitted != Some(f.pos) {
                        out.push(f);
                        last_emitted = Some(f.pos);
                    }
                }
            }
        }
        chunk_start = chunk_end;
    }

    // Fewer than w k-mer positions: no full window was seen.
    let kmers = (n + 1).saturating_sub(k) as u64;
    if kmers > 0 && kmers < w {
        if let Some(&f) = queue.front() {
            out.push(f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mapov_core::PackedSeq;

    fn naive(seq: &[u8], p: MinimizerParams) -> Vec<Minimizer> {
        let k = p.k as usize;
        let w = p.w as usize;
        let mask = (1u64 << (2 * k)) - 1;
        let codes = PackedSeq::from_ascii(seq).unwrap().view().to_codes();
        let kmer = |s: usize| -> Option<Minimizer> {
            let win = &codes[s..s + k];
            if win.contains(&CODE_N) {
                return None;
            }
            let f = win.iter().fold(0u64, |a, &c| (a << 2) | u64::from(c));
            let r = win
                .iter()
                .rev()
                .fold(0u64, |a, &c| (a << 2) | u64::from(3 - c));
            (f != r).then(|| Minimizer {
                hash: hash64(f.min(r), mask),
                pos: s as u64,
                reverse: r < f,
            })
        };
        let nk = (codes.len() + 1).saturating_sub(k);
        let all: Vec<_> = (0..nk).map(kmer).collect();
        let best = |range: std::ops::Range<usize>| {
            all[range]
                .iter()
                .flatten()
                .copied()
                .min_by_key(|m| (m.hash, m.pos))
        };
        let mut out: Vec<Minimizer> = Vec::new();
        if nk > 0 && nk < w {
            out.extend(best(0..nk));
        }
        for s in 0..nk.saturating_sub(w - 1) {
            if let Some(m) = best(s..s + w) {
                if out.last().is_none_or(|l| l.pos != m.pos) {
                    out.push(m);
                }
            }
        }
        out
    }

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

    #[test]
    fn matches_naive_definition() {
        let mut rng = Rng(0x6d696e69);
        let mut scratch = MinimizerScratch::default();
        for case in 0..600 {
            let k = MIN_K + (rng.next() % 8) as u8;
            let w = 1 + (rng.next() % 12) as u8;
            let p = MinimizerParams::new(k, w).unwrap();
            let len = (rng.next() % 120) as usize;
            // Small alphabet bias makes repeats, ties and palindromes common.
            let seq: Vec<u8> = (0..len)
                .map(|_| match rng.next() % 23 {
                    0 => b'N',
                    x if x < 12 => b'A',
                    x => b"ACGT"[(x % 4) as usize],
                })
                .collect();
            let packed = PackedSeq::from_ascii(&seq).unwrap();
            let mut got = Vec::new();
            minimizers(packed.view(), p, &mut scratch, &mut got);
            assert_eq!(
                got,
                naive(&seq, p),
                "case {case} k={k} w={w} seq={}",
                String::from_utf8_lossy(&seq)
            );
        }
    }

    #[test]
    fn strands_share_hashes() {
        let fwd = PackedSeq::from_ascii(b"ACGTTGCAAGGCTTACCGATAGGCTTAAC").unwrap();
        let rev = fwd.reverse_complement();
        let p = MinimizerParams::new(11, 3).unwrap();
        let mut s = MinimizerScratch::default();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        minimizers(fwd.view(), p, &mut s, &mut a);
        minimizers(rev.view(), p, &mut s, &mut b);
        let mut ha: Vec<_> = a.iter().map(|m| m.hash).collect();
        let mut hb: Vec<_> = b.iter().map(|m| m.hash).collect();
        ha.sort_unstable();
        hb.sort_unstable();
        assert_eq!(ha, hb);
    }

    #[test]
    fn params_validated() {
        assert!(MinimizerParams::new(4, 10).is_err());
        assert!(MinimizerParams::new(32, 10).is_err());
        assert!(MinimizerParams::new(19, 0).is_err());
        assert!(MinimizerParams::new(31, 255).is_ok());
    }
}
