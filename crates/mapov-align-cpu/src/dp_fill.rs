//! The scalar DP fill: a literal transcription of the recurrence in [`mapov_core::dp`].
//!
//! One loop serves both the score-only strategy and traceback: the [`DirSink`] type
//! parameter either records per-cell directions or compiles away ([`NoDirs`]), so the two
//! can never disagree about scores.
//!
//! Memory is two rows of `H` plus one row of `F` (`O(n)`), plus whatever the sink
//! stores. Each row buffer remembers the range it last wrote ("dirty range") and resets
//! only that range before reuse, so a banded job costs `O(m * band)` time rather than
//! `O(m * n)`. Invariant: a row buffer holds `NEG_INF` everywhere except index 0 (the
//! boundary cell) and the row's in-band cells. This is all the next row needs, because
//! band column ranges only move right by at most one per row.

use mapov_core::dp::{
    AlignMode, Band, GapSource, HSource, NEG_INF, first_column, is_better_end, select_gap, select_h,
};
use mapov_core::{NtCode, ScoringScheme};

/// Receives the direction of every computed interior cell.
pub(crate) trait DirSink {
    /// Called once per row before its cells, with the row's in-band column range
    /// (`None` if the row has no in-band cell).
    fn begin_row(&mut self, i: usize, cols: Option<(usize, usize)>);
    /// Called for each in-band cell, in increasing `j`.
    fn cell(&mut self, h: HSource, e: GapSource, f: GapSource);
}

/// A sink that records nothing (score-only mode).
pub(crate) struct NoDirs;

impl DirSink for NoDirs {
    #[inline(always)]
    fn begin_row(&mut self, _: usize, _: Option<(usize, usize)>) {}
    #[inline(always)]
    fn cell(&mut self, _: HSource, _: GapSource, _: GapSource) {}
}

/// Reusable row buffers, so a strategy allocates once per thread, not per job.
#[derive(Default)]
pub(crate) struct Rows {
    prev: Vec<i32>,
    cur: Vec<i32>,
    prev_dirty: Option<(usize, usize)>,
    cur_dirty: Option<(usize, usize)>,
    f: Vec<i32>,
}

/// In-band column range of row `i` (`1..=n` when unbanded).
#[inline]
pub(crate) fn row_columns(band: Option<Band>, i: usize, n: usize) -> Option<(usize, usize)> {
    match band {
        Some(b) => b.columns(i, n),
        None => (n >= 1).then_some((1, n)),
    }
}

/// Best end cell as `(score, query_end, target_end)`.
pub(crate) type End = (i32, u32, u32);

/// Fills the DP for `q` (rows) against `t` (columns) and returns the best end cell.
///
/// Lengths are bounded by `MAX_JOB_LEN` (checked when the job was built), so the `u32`
/// conversions of coordinates are lossless.
pub(crate) fn fill<D: DirSink>(
    q: &[NtCode],
    t: &[NtCode],
    mode: AlignMode,
    band: Option<Band>,
    sc: &ScoringScheme,
    rows: &mut Rows,
    dirs: &mut D,
) -> End {
    let (m, n) = (q.len(), t.len());
    let oe = sc.gap_open_extend();
    let ge = sc.gap_extend();

    // Row 0: H[0][j] = 0 in both modes.
    rows.prev.clear();
    rows.prev.resize(n + 1, 0);
    rows.prev_dirty = (n >= 1).then_some((1, n));
    rows.cur.clear();
    rows.cur.resize(n + 1, NEG_INF);
    rows.cur_dirty = None;
    rows.f.clear();
    rows.f.resize(n + 1, NEG_INF);

    // Local: the empty alignment. Semi-global with m == 0: row 0 is the last row, all
    // zeros, so the smallest target end (0) wins.
    let mut best: End = (0, 0, 0);

    for i in 1..=m {
        if let Some((lo, hi)) = rows.cur_dirty.take() {
            rows.cur[lo..=hi].fill(NEG_INF);
        }
        rows.cur[0] = first_column(i, mode, sc);
        let cols = row_columns(band, i, n);
        dirs.begin_row(i, cols);

        if let Some((lo, hi)) = cols {
            let qi = q[i - 1];
            let mut e = NEG_INF; // E[i][lo-1]: boundary or out of band, unreachable.
            for j in lo..=hi {
                let diag = rows.prev[j - 1] + sc.substitution(qi, t[j - 1]);
                let (e_new, e_src) = select_gap(rows.cur[j - 1] - oe, e - ge);
                e = e_new;
                let (f_new, f_src) = select_gap(rows.prev[j] - oe, rows.f[j] - ge);
                rows.f[j] = f_new;
                let (h, h_src) = select_h(diag, e, f_new, mode);
                rows.cur[j] = h;
                dirs.cell(h_src, e_src, f_src);
                if mode == AlignMode::Local && is_better_end((h, i as u32, j as u32), best) {
                    best = (h, i as u32, j as u32);
                }
            }
            rows.cur_dirty = Some((lo, hi));
        }

        if mode == AlignMode::SemiGlobal && i == m {
            best = (rows.cur[0], m as u32, 0);
            if let Some((lo, hi)) = cols {
                for (j, &h) in rows.cur.iter().enumerate().take(hi + 1).skip(lo) {
                    let cand = (h, m as u32, j as u32);
                    if is_better_end(cand, best) {
                        best = cand;
                    }
                }
            }
        }

        std::mem::swap(&mut rows.prev, &mut rows.cur);
        std::mem::swap(&mut rows.prev_dirty, &mut rows.cur_dirty);
    }
    best
}
