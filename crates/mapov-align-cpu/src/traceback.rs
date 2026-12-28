//! Traceback on the band → aligned segment with CIGAR and edit distance.
//!
//! GPU strategies return only score and end coordinates (`AGENTS.md` §2.2). The finalizer
//! re-runs the job here with direction recording (4 bits of state per in-band cell) and
//! walks back from the end cell. Because this uses the same fill as the scalar oracle, it
//! also re-derives score and end: passing the strategy's hit as `expected` turns every
//! traceback into a free runtime equivalence check.

use mapov_core::dp::{AlignMode, GapSource, HSource};
use mapov_core::{CODE_N, CigarKind, CigarOp, ExtensionHit, ExtensionJob, ScoringScheme};

use crate::dp_fill::{DirSink, fill};
use crate::scalar::Scratch;

/// Upper limit on recorded direction cells per job (1 byte each), keeping traceback
/// memory bounded (`AGENTS.md` §2.2). Banded short-read jobs use a tiny fraction.
pub const MAX_TRACEBACK_CELLS: u64 = 64 << 20;

/// Errors from traceback.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TracebackError {
    /// The strategy's result is not what the CPU reference computes: a strategy bug.
    #[error("strategy result {expected:?} differs from the CPU reference {actual:?}")]
    Mismatch {
        /// The strategy's hit.
        expected: ExtensionHit,
        /// The reference hit.
        actual: ExtensionHit,
    },
    /// The job's band is too wide to record directions within [`MAX_TRACEBACK_CELLS`].
    #[error("job needs up to {cells} traceback cells, more than the limit {MAX_TRACEBACK_CELLS}")]
    TooLarge {
        /// Upper bound of the cells needed.
        cells: u64,
    },
    /// The walk left the recorded band. Indicates a bug in this module.
    #[error("traceback reached unrecorded cell ({i}, {j})")]
    OutsideBand {
        /// Row.
        i: usize,
        /// Column.
        j: usize,
    },
}

/// One aligned region: CIGAR operations (`M`/`I`/`D` only) between the start and end cells.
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

const H_MASK: u8 = 0b0011;
const E_EXTEND: u8 = 0b0100;
const F_EXTEND: u8 = 0b1000;

/// Direction bytes for the in-band cells of each row.
#[derive(Default)]
struct DirMatrix {
    /// Per row `i - 1`: `(lo, hi, offset into cells)`, or `None` for rows without cells.
    rows: Vec<Option<(usize, usize, usize)>>,
    cells: Vec<u8>,
}

impl DirMatrix {
    fn clear(&mut self) {
        self.rows.clear();
        self.cells.clear();
    }

    fn get(&self, i: usize, j: usize) -> Result<u8, TracebackError> {
        let row = i
            .checked_sub(1)
            .and_then(|r| self.rows.get(r).copied().flatten());
        match row {
            Some((lo, hi, off)) if (lo..=hi).contains(&j) => Ok(self.cells[off + j - lo]),
            _ => Err(TracebackError::OutsideBand { i, j }),
        }
    }
}

impl DirSink for DirMatrix {
    fn begin_row(&mut self, _i: usize, cols: Option<(usize, usize)>) {
        self.rows
            .push(cols.map(|(lo, hi)| (lo, hi, self.cells.len())));
    }

    fn cell(&mut self, h: HSource, e: GapSource, f: GapSource) {
        let mut b = match h {
            HSource::Start => 0,
            HSource::Diagonal => 1,
            HSource::Deletion => 2,
            HSource::Insertion => 3,
        };
        if e == GapSource::Extend {
            b |= E_EXTEND;
        }
        if f == GapSource::Extend {
            b |= F_EXTEND;
        }
        self.cells.push(b);
    }
}

/// Collects CIGAR operations backwards, merging runs.
struct OpsRev(Vec<CigarOp>);

impl OpsRev {
    fn push(&mut self, kind: CigarKind, len: u32) {
        match self.0.last_mut() {
            Some(op) if op.kind == kind => op.len += len,
            _ => self.0.push(CigarOp { kind, len }),
        }
    }
}

/// Computes aligned segments (scalar DP with direction recording).
pub struct Tracer {
    scoring: ScoringScheme,
    scratch: Scratch,
    dirs: DirMatrix,
}

impl Tracer {
    /// Creates a tracer for a scoring scheme.
    pub fn new(scoring: ScoringScheme) -> Self {
        Self {
            scoring,
            scratch: Scratch::default(),
            dirs: DirMatrix::default(),
        }
    }

    /// Aligns `job` and traces back from its best end cell. If `expected` is given (a
    /// strategy's result for this job), it must equal the reference result.
    pub fn align(
        &mut self,
        job: &ExtensionJob<'_>,
        expected: Option<&ExtensionHit>,
    ) -> Result<AlignedSegment, TracebackError> {
        let (m, n) = (job.query().len() as u64, job.target().len() as u64);
        let width = job
            .band()
            .map_or(n, |b| n.min(2 * u64::from(b.half_width) + 1));
        let cells = m * width;
        if cells > MAX_TRACEBACK_CELLS {
            return Err(TracebackError::TooLarge { cells });
        }

        let s = &mut self.scratch;
        job.query().unpack_codes_into(&mut s.q);
        job.target().unpack_codes_into(&mut s.t);
        self.dirs.clear();
        let (score, qe, te) = fill(
            &s.q,
            &s.t,
            job.mode(),
            job.band(),
            &self.scoring,
            &mut s.rows,
            &mut self.dirs,
        );
        let actual = ExtensionHit {
            score,
            query_end: qe,
            target_end: te,
        };
        if let Some(&exp) = expected {
            if exp != actual {
                return Err(TracebackError::Mismatch {
                    expected: exp,
                    actual,
                });
            }
        }

        let (qs, ts, ops) = walk(&self.dirs, qe as usize, te as usize, job.mode())?;
        let edit_distance = edit_distance(&ops, &s.q[qs..], &s.t[ts..]);
        Ok(AlignedSegment {
            score,
            query_start: qs as u32,
            query_end: qe,
            target_start: ts as u32,
            target_end: te,
            ops,
            edit_distance,
        })
    }
}

/// Walks back from `(i, j)`; returns the start cell and forward-order operations.
fn walk(
    dirs: &DirMatrix,
    mut i: usize,
    mut j: usize,
    mode: AlignMode,
) -> Result<(usize, usize, Vec<CigarOp>), TracebackError> {
    #[derive(PartialEq)]
    enum State {
        H,
        E,
        F,
    }
    let mut state = State::H;
    let mut ops = OpsRev(Vec::new());
    loop {
        match state {
            State::H => {
                if i == 0 {
                    break;
                }
                if j == 0 {
                    // Boundary column: in semi-global mode the query prefix is an
                    // insertion; in local mode H[i][0] = 0 is a start.
                    if mode == AlignMode::SemiGlobal {
                        ops.push(CigarKind::Insertion, i as u32);
                        i = 0;
                    }
                    break;
                }
                match dirs.get(i, j)? & H_MASK {
                    0 => break,
                    1 => {
                        ops.push(CigarKind::Match, 1);
                        i -= 1;
                        j -= 1;
                    }
                    2 => state = State::E,
                    _ => state = State::F,
                }
            }
            State::E => {
                let d = dirs.get(i, j)?;
                ops.push(CigarKind::Deletion, 1);
                j -= 1;
                if d & E_EXTEND == 0 {
                    state = State::H;
                }
            }
            State::F => {
                let d = dirs.get(i, j)?;
                ops.push(CigarKind::Insertion, 1);
                i -= 1;
                if d & F_EXTEND == 0 {
                    state = State::H;
                }
            }
        }
    }
    let mut ops = ops.0;
    ops.reverse();
    Ok((i, j, ops))
}

/// `NM`: mismatches (including any comparison with an ambiguous base) plus indel bases.
fn edit_distance(ops: &[CigarOp], q: &[u8], t: &[u8]) -> u32 {
    let (mut qi, mut ti, mut nm) = (0usize, 0usize, 0u32);
    for op in ops {
        let len = op.len as usize;
        match op.kind {
            CigarKind::Match => {
                nm += q[qi..qi + len]
                    .iter()
                    .zip(&t[ti..ti + len])
                    .filter(|&(&a, &b)| a != b || a == CODE_N)
                    .count() as u32;
                qi += len;
                ti += len;
            }
            CigarKind::Insertion => {
                nm += op.len;
                qi += len;
            }
            CigarKind::Deletion => {
                nm += op.len;
                ti += len;
            }
            CigarKind::SoftClip => qi += len,
        }
    }
    nm
}
