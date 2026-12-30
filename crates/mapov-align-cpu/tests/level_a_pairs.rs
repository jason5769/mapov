//! Oracle results for the Level A pair fixtures (`tests/data/pairs/`).
//!
//! Two layers:
//!
//! 1. **Hand-checkable expectations** derived from the inputs alone (identical sequences
//!    score `len × match`, gaps in repeats are left-aligned, …): evidence that the oracle
//!    is right, independent of its own output.
//! 2. **Golden file** `tests/golden/edge_pairs.expected.tsv`: every pair × scoring scheme ×
//!    mode × band, with score, start/end coordinates, CIGAR and NM. It pins the oracle's
//!    behaviour (any change to the DP semantics shows up as a diff to review) and is the
//!    expected output other strategies are held to by the Level A equivalence suite.
//!
//! Regenerate the golden file after an intended change with
//! `MAPOV_BLESS=1 cargo test -p mapov-align-cpu --test level_a_pairs`, review the diff,
//! and commit it.

// Test-only helpers live outside `#[test]` functions; clippy.toml only exempts those.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use mapov_align_cpu::{ScalarStrategy, Tracer};
use mapov_core::{
    AlignMode, Band, ExtensionJob, ExtensionOutcome, ExtensionStrategy, Read, ScoringScheme,
    cigar_to_string,
};
use mapov_io::SeqReader;

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn golden_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/edge_pairs.expected.tsv")
}

/// Pairs in `edge_pairs.tsv` order: `(id, query, target)`.
fn load_pairs() -> Vec<(String, Read, Read)> {
    let take = |f: &str| -> BTreeMap<String, Read> {
        SeqReader::open(&repo(&format!("tests/data/pairs/{f}")))
            .unwrap()
            .map(|r| {
                let r = r.unwrap();
                (r.name().to_owned(), r)
            })
            .collect()
    };
    let mut queries = take("edge_queries.fa");
    let mut targets = take("edge_targets.fa");
    let meta = std::fs::read_to_string(repo("tests/data/pairs/edge_pairs.tsv")).unwrap();
    let pairs: Vec<_> = meta
        .lines()
        .skip(1)
        .filter(|l| !l.is_empty())
        .map(|l| {
            let id = l.split('\t').next().unwrap().to_owned();
            let q = queries.remove(&id).expect("query for pair");
            let t = targets.remove(&id).expect("target for pair");
            (id, q, t)
        })
        .collect();
    assert!(
        queries.is_empty() && targets.is_empty(),
        "unmatched records"
    );
    assert_eq!(pairs.len(), 32);
    pairs
}

fn schemes() -> [(&'static str, ScoringScheme); 2] {
    [
        ("default", ScoringScheme::default()),
        // match = 2 makes the int16_limit pairs cross i16::MAX at 16,384 bp.
        ("match2", ScoringScheme::new(2, 4, 6, 1, 1).unwrap()),
    ]
}

/// Bands every pair is run with. The int16 pairs are too long for the full matrix in a
/// unit test, so they only run banded.
fn bands(id: &str) -> Vec<Option<Band>> {
    let banded = [16, 32, 64].map(|w| {
        Some(Band {
            diagonal: 0,
            half_width: w,
        })
    });
    if id.starts_with("int16_") {
        banded[..1].to_vec()
    } else {
        std::iter::once(None).chain(banded).collect()
    }
}

fn band_str(b: Option<Band>) -> String {
    b.map_or("full".into(), |b| {
        format!("d{}w{}", b.diagonal, b.half_width)
    })
}

fn mode_str(m: AlignMode) -> &'static str {
    match m {
        AlignMode::Local => "local",
        AlignMode::SemiGlobal => "semiglobal",
    }
}

const HEADER: &str =
    "pair\tscheme\tmode\tband\tscore\tquery_start\tquery_end\ttarget_start\ttarget_end\tcigar\tnm";

/// Runs the oracle on everything and renders the golden table.
fn render_golden() -> String {
    let pairs = load_pairs();
    let mut out = String::from(HEADER);
    out.push('\n');
    for (name, sc) in schemes() {
        let mut strategy = ScalarStrategy::new(sc);
        let mut tracer = Tracer::new(sc);
        for (id, q, t) in &pairs {
            for mode in [AlignMode::Local, AlignMode::SemiGlobal] {
                for band in bands(id) {
                    let job =
                        ExtensionJob::new(q.seq().view(), t.seq().view(), mode, band).unwrap();
                    let mut res = Vec::new();
                    strategy.extend_batch(&[job], &mut res).unwrap();
                    let [ExtensionOutcome::Hit(hit)] = res[..] else {
                        panic!("scalar oracle must always hit: {id} {res:?}");
                    };
                    let seg = tracer
                        .align(&job, Some(&hit))
                        .unwrap_or_else(|e| panic!("{id} {name} {mode:?} {band:?}: {e}"));
                    let cigar = seg.cigar_with_clips(q.len() as u32);
                    let cigar = if cigar.is_empty() {
                        "*".to_owned()
                    } else {
                        cigar_to_string(&cigar)
                    };
                    writeln!(
                        out,
                        "{id}\t{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{cigar}\t{}",
                        mode_str(mode),
                        band_str(band),
                        seg.score,
                        seg.query_start,
                        seg.query_end,
                        seg.target_start,
                        seg.target_end,
                        seg.edit_distance,
                    )
                    .unwrap();
                }
            }
        }
    }
    out
}

#[test]
fn oracle_matches_golden_file() {
    let actual = render_golden();
    let path = golden_path();
    if std::env::var_os("MAPOV_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (run with MAPOV_BLESS=1 to create)", path.display()))
        .replace("\r\n", "\n");
    if actual != expected {
        let diff: Vec<String> = expected
            .lines()
            .zip(actual.lines())
            .filter(|(e, a)| e != a)
            .take(10)
            .map(|(e, a)| format!("- {e}\n+ {a}"))
            .collect();
        panic!(
            "oracle output differs from {} ({} vs {} lines). First differences:\n{}\n\
             If the change is intended, rerun with MAPOV_BLESS=1 and review the diff.",
            path.display(),
            expected.lines().count(),
            actual.lines().count(),
            diff.join("\n")
        );
    }
}

/// One oracle run with traceback; returns `(score, cigar with clips, nm)`.
fn run(q: &Read, t: &Read, mode: AlignMode, band: Option<Band>) -> (i32, String, u32) {
    let sc = ScoringScheme::default();
    let job = ExtensionJob::new(q.seq().view(), t.seq().view(), mode, band).unwrap();
    let seg = Tracer::new(sc).align(&job, None).unwrap();
    let cigar = cigar_to_string(&seg.cigar_with_clips(q.len() as u32));
    (seg.score, cigar, seg.edit_distance)
}

fn ascii(c: &Read) -> Vec<u8> {
    c.seq().view().to_ascii()
}

/// Leftmost position `p` such that deleting `t[p..p + len]` yields `q`.
fn leftmost_deletion(q: &[u8], t: &[u8], len: usize) -> usize {
    (0..=t.len() - len)
        .find(|&p| t[..p].iter().chain(&t[p + len..]).eq(q.iter()))
        .expect("q is t with one deletion")
}

#[test]
fn hand_checked_expectations() {
    let pairs: BTreeMap<String, (Read, Read)> = load_pairs()
        .into_iter()
        .map(|(id, q, t)| (id, (q, t)))
        .collect();
    let p = |id: &str| &pairs[id];
    let (local, semi) = (AlignMode::Local, AlignMode::SemiGlobal);

    let (q, t) = p("identical_150");
    assert_eq!(run(q, t, local, None), (150, "150M".into(), 0));
    assert_eq!(run(q, t, semi, None), (150, "150M".into(), 0));

    // One mismatch in the middle: 149 matches - 4.
    let (q, t) = p("mismatch_1");
    assert_eq!(run(q, t, semi, None), (145, "150M".into(), 1));

    // 1 bp deletion: 149 matches - (6 + 1); left-aligned in case of a repeat.
    for (id, len) in [
        ("deletion_1", 1),
        ("homopolymer_del", 1),
        ("dinucleotide_del", 2),
    ] {
        let (q, t) = p(id);
        let (qa, ta) = (ascii(q), ascii(t));
        let pos = leftmost_deletion(&qa, &ta, len);
        let want = format!("{pos}M{len}D{}M", qa.len() - pos);
        let score = qa.len() as i32 - (6 + len as i32);
        assert_eq!(run(q, t, semi, None), (score, want, len as u32), "{id}");
    }

    // N costs the ambiguous penalty and counts towards NM.
    let (q, t) = p("query_has_n");
    assert_eq!(run(q, t, semi, None), (147 - 3, "150M".into(), 3));
    let (q, t) = p("query_all_n");
    assert_eq!(run(q, t, local, None).0, 0);

    // Degenerate jobs always have a (possibly empty) result.
    let (q, t) = p("both_empty");
    assert_eq!(run(q, t, semi, None).0, 0);
    let (q, t) = p("target_empty");
    // Semi-global with an empty target: the whole query is one insertion.
    assert_eq!(run(q, t, semi, None), (-(6 + 150), "150I".into(), 150));

    // Query found inside the target only if the band covers its diagonal.
    let (q, t) = p("query_inside_target");
    assert_eq!(run(q, t, semi, None), (150, "150M".into(), 0));
    let band = |d, w| {
        Some(Band {
            diagonal: d,
            half_width: w,
        })
    };
    assert_eq!(run(q, t, semi, band(100, 4)), (150, "150M".into(), 0));
    assert!(run(q, t, semi, band(0, 16)).0 < 150);

    // A 33 bp deletion needs a band at least 33 wide.
    let (q, t) = p("deletion_33");
    let full = run(q, t, semi, None);
    assert_eq!(full.0, 267 - (6 + 33));
    assert_eq!(run(q, t, semi, band(0, 33)), full);
    assert!(run(q, t, semi, band(0, 32)).0 < full.0);

    // int16 pairs: exact scores beyond i16::MAX in the i32 oracle.
    let (q, t) = p("int16_identical_32768");
    let sc = ScoringScheme::new(2, 4, 6, 1, 1).unwrap();
    let job = ExtensionJob::new(q.seq().view(), t.seq().view(), semi, band(0, 16)).unwrap();
    let hit = ScalarStrategy::new(sc).extend_one(&job);
    assert_eq!(
        (hit.score, hit.query_end, hit.target_end),
        (65_536, 32_768, 32_768)
    );
}
