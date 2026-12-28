//! Cross-checks the scalar oracle against a deliberately naive, independent
//! implementation of the `mapov_core::dp` spec: full matrices, `i64`, `Option` for `-∞`,
//! its own best-end rule. Also checks every traceback by re-scoring its CIGAR.
//!
//! Every failure prints the seed and the job so it can be reproduced and turned into a
//! fixed fixture (`AGENTS.md` §6.2).

// Test-only helpers live outside `#[test]` functions; clippy.toml only exempts those.
#![allow(clippy::unwrap_used, clippy::expect_used)]
// The naive spec uses explicit indices on purpose, to read like the recurrence.
#![allow(clippy::needless_range_loop)]

use mapov_align_cpu::{ScalarStrategy, TracebackError, Tracer};
use mapov_core::{
    AlignMode, Band, CODE_N, CigarKind, CigarOp, ExtensionHit, ExtensionJob, ExtensionOutcome,
    ExtensionStrategy, PackedSeq, ScoringScheme,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn naive(
    q: &[u8],
    t: &[u8],
    mode: AlignMode,
    band: Option<Band>,
    sc: &ScoringScheme,
) -> ExtensionHit {
    let (m, n) = (q.len(), t.len());
    let (o, e) = (i64::from(sc.gap_open()), i64::from(sc.gap_extend()));
    let local = mode == AlignMode::Local;
    let mut h = vec![vec![None::<i64>; n + 1]; m + 1];
    let mut ee = vec![vec![None::<i64>; n + 1]; m + 1];
    let mut ff = vec![vec![None::<i64>; n + 1]; m + 1];
    for cell in h[0].iter_mut() {
        *cell = Some(0);
    }
    for i in 1..=m {
        h[i][0] = Some(if local { 0 } else { -(o + i as i64 * e) });
    }
    let sub = |a: u8, b: u8| -> i64 {
        if a == CODE_N || b == CODE_N {
            -i64::from(sc.ambiguous_penalty())
        } else if a == b {
            i64::from(sc.match_score())
        } else {
            -i64::from(sc.mismatch_penalty())
        }
    };
    let max = |a: Option<i64>, b: Option<i64>| match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, None) => x,
        (None, y) => y,
    };
    for i in 1..=m {
        for j in 1..=n {
            let in_band = band.is_none_or(|b| {
                (j as i64 - i as i64 - b.diagonal).abs() <= i64::from(b.half_width)
            });
            if !in_band {
                continue;
            }
            ee[i][j] = max(h[i][j - 1].map(|v| v - o - e), ee[i][j - 1].map(|v| v - e));
            ff[i][j] = max(h[i - 1][j].map(|v| v - o - e), ff[i - 1][j].map(|v| v - e));
            let diag = h[i - 1][j - 1].map(|v| v + sub(q[i - 1], t[j - 1]));
            let mut v = max(max(diag, ee[i][j]), ff[i][j]);
            if local {
                v = Some(v.unwrap_or(0).max(0));
            }
            h[i][j] = v;
        }
    }
    // Best end: highest score, then smallest target end, then smallest query end.
    let mut best = (i64::MIN, 0usize, 0usize);
    let mut consider = |s: i64, i: usize, j: usize| {
        let better = s > best.0 || (s == best.0 && (j < best.2 || (j == best.2 && i < best.1)));
        if better {
            best = (s, i, j);
        }
    };
    if local {
        consider(0, 0, 0);
        for (i, row) in h.iter().enumerate() {
            for (j, cell) in row.iter().enumerate() {
                if let Some(s) = cell {
                    consider(*s, i, j);
                }
            }
        }
    } else {
        for (j, cell) in h[m].iter().enumerate() {
            if let Some(s) = cell {
                consider(*s, m, j);
            }
        }
    }
    ExtensionHit {
        score: best.0 as i32,
        query_end: best.1 as u32,
        target_end: best.2 as u32,
    }
}

/// Scores a CIGAR path independently of the DP.
fn rescore(ops: &[CigarOp], q: &[u8], t: &[u8], sc: &ScoringScheme) -> i64 {
    let (mut qi, mut ti, mut score) = (0, 0, 0i64);
    for op in ops {
        let len = op.len as usize;
        match op.kind {
            CigarKind::Match => {
                for k in 0..len {
                    score += i64::from(sc.substitution(q[qi + k], t[ti + k]));
                }
                qi += len;
                ti += len;
            }
            CigarKind::Insertion => {
                score -= sc.gap_cost(op.len);
                qi += len;
            }
            CigarKind::Deletion => {
                score -= sc.gap_cost(op.len);
                ti += len;
            }
            CigarKind::SoftClip => panic!("segment ops must not contain soft clips"),
        }
    }
    assert_eq!(
        (qi, ti),
        (q.len(), t.len()),
        "CIGAR does not span the segment"
    );
    score
}

fn random_codes(rng: &mut Rng, len: usize) -> Vec<u8> {
    (0..len)
        .map(|_| {
            if rng.below(30) == 0 {
                CODE_N
            } else {
                rng.below(4) as u8
            }
        })
        .collect()
}

/// A mutated copy (substitutions, indels), so jobs contain real alignments.
fn mutate(rng: &mut Rng, src: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for &c in src {
        match rng.below(20) {
            0 => out.push(rng.below(4) as u8),
            1 => {}
            2 => {
                out.push(c);
                out.push(rng.below(4) as u8);
            }
            _ => out.push(c),
        }
    }
    out
}

#[test]
fn scalar_and_traceback_match_naive_spec() {
    const SEED: u64 = 0x6d61_706f_7601;
    let mut rng = Rng(SEED);
    for case in 0..4000 {
        let sc = ScoringScheme::new(
            1 + rng.below(3) as i32,
            rng.below(6) as i32,
            rng.below(8) as i32,
            1 + rng.below(3) as i32,
            rng.below(3) as i32,
        )
        .unwrap();
        let t_len = rng.below(70) as usize;
        let t = random_codes(&mut rng, t_len);
        let q = if rng.below(4) == 0 || t.is_empty() {
            let q_len = rng.below(50) as usize;
            random_codes(&mut rng, q_len)
        } else {
            let start = rng.below(t.len() as u64) as usize;
            let end = start + rng.below((t.len() - start) as u64 + 1) as usize;
            mutate(&mut rng, &t[start..end])
        };
        let mode = if rng.below(2) == 0 {
            AlignMode::Local
        } else {
            AlignMode::SemiGlobal
        };
        let band = (rng.below(3) != 0).then(|| Band {
            diagonal: rng.below(31) as i64 - 10,
            half_width: rng.below(10) as u32,
        });

        let qp = PackedSeq::from_codes(&q).unwrap();
        let tp = PackedSeq::from_codes(&t).unwrap();
        let job = ExtensionJob::new(qp.view(), tp.view(), mode, band).unwrap();
        let ctx = format!(
            "case {case} (seed {SEED:#x}): mode {mode:?} band {band:?} {sc:?}\n q={q:?}\n t={t:?}"
        );

        let expected = naive(&q, &t, mode, band, &sc);
        let mut strategy = ScalarStrategy::new(sc);
        let mut out = Vec::new();
        strategy.extend_batch(&[job], &mut out).unwrap();
        assert_eq!(out, vec![ExtensionOutcome::Hit(expected)], "{ctx}");

        let seg = Tracer::new(sc)
            .align(&job, Some(&expected))
            .unwrap_or_else(|e| panic!("{e}\n{ctx}"));
        assert_eq!(
            (seg.query_end, seg.target_end, seg.score),
            (expected.query_end, expected.target_end, expected.score),
            "{ctx}"
        );
        if mode == AlignMode::SemiGlobal {
            assert_eq!(
                (seg.query_start, seg.query_end as usize),
                (0, q.len()),
                "{ctx}"
            );
        }
        let qs = &q[seg.query_start as usize..seg.query_end as usize];
        let ts = &t[seg.target_start as usize..seg.target_end as usize];
        assert_eq!(
            rescore(&seg.ops, qs, ts, &sc),
            i64::from(seg.score),
            "rescored CIGAR {:?}\n{ctx}",
            seg.ops
        );
    }
}

#[test]
fn traceback_reports_strategy_mismatch() {
    let s = PackedSeq::from_ascii(b"ACGTACGT").unwrap();
    let job = ExtensionJob::new(s.view(), s.view(), AlignMode::Local, None).unwrap();
    let wrong = ExtensionHit {
        score: 7,
        query_end: 8,
        target_end: 8,
    };
    assert!(matches!(
        Tracer::new(ScoringScheme::default()).align(&job, Some(&wrong)),
        Err(TracebackError::Mismatch { .. })
    ));
}

#[test]
fn traceback_memory_is_bounded() {
    let s = PackedSeq::from_codes(&vec![0; 10_000]).unwrap();
    let job = ExtensionJob::new(s.view(), s.view(), AlignMode::Local, None).unwrap();
    assert!(matches!(
        Tracer::new(ScoringScheme::default()).align(&job, None),
        Err(TracebackError::TooLarge { .. })
    ));
}
