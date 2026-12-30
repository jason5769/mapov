//! End-to-end test (task 1.17, `AGENTS.md` §6.2): the `mapov` binary indexes the fixture
//! reference and maps the fixture reads; the SAM must be byte-identical to the checked-in
//! expected output after removing only the `@PG` command line (`CL:`), whatever the
//! device (GPU if one is usable, otherwise CPU), thread count or output destination.
//!
//! The output is also re-parsed strictly with `noodles-sam`, checked for internal
//! consistency, and validated with `samtools view` when `samtools` is on `PATH` (required,
//! not skipped, when `MAPOV_REQUIRE_SAMTOOLS` is set, as on Linux CI).
//!
//! Regenerate the expected files after an intended output change with
//! `MAPOV_BLESS=1 cargo test -p mapov-cli --test end_to_end`, and review the diff.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stderr)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MAPOV: &str = env!("CARGO_BIN_EXE_mapov");

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn golden(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name)
}

/// A fresh temporary directory per test.
fn tmp_dir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mapov-e2e-{}-{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str], cache: &Path) -> Output {
    let out = Command::new(MAPOV)
        .args(args)
        // Never touch the user's real calibration cache.
        .env("MAPOV_CACHE_DIR", cache)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "mapov {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

/// Removes the `CL:` field of `@PG` lines, the only field allowed to vary.
fn normalize(sam: &[u8]) -> String {
    let text = std::str::from_utf8(sam).expect("SAM is UTF-8");
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if line.starts_with("@PG\t") {
            let fields: Vec<&str> = line
                .trim_end_matches('\n')
                .split('\t')
                .filter(|f| !f.starts_with("CL:"))
                .collect();
            out.push_str(&fields.join("\t"));
            out.push('\n');
        } else {
            out.push_str(line);
        }
    }
    out
}

fn index(dir: &Path) -> PathBuf {
    let idx = dir.join("tiny_ref.mpi");
    let reference = repo("tests/data/ref/tiny_ref.fa");
    run(
        &[
            "index",
            reference.to_str().unwrap(),
            "-o",
            idx.to_str().unwrap(),
        ],
        dir,
    );
    idx
}

/// One parsed record: name, flag, contig index, POS, MAPQ, leading soft clip.
type Rec = (String, u16, Option<usize>, Option<usize>, u8, usize);

/// Strict re-parse and consistency checks.
fn parse(sam: &[u8]) -> Vec<Rec> {
    use noodles_sam::alignment::record::cigar::op::Kind;
    let mut reader = noodles_sam::io::Reader::new(sam);
    let header = reader.read_header().unwrap();
    let lens: Vec<usize> = header
        .reference_sequences()
        .values()
        .map(|r| r.length().get())
        .collect();
    let mut out = Vec::new();
    for rec in reader.record_bufs(&header) {
        let rec = rec.expect("record parses strictly");
        let name = rec.name().map(|n| n.to_string()).unwrap_or_default();
        let flags = rec.flags();
        let seq_len = rec.sequence().len();
        assert_eq!(rec.quality_scores().as_ref().len(), seq_len, "{name}");
        let contig = rec.reference_sequence_id();
        let pos = rec.alignment_start().map(usize::from);
        let mut lead_clip = 0;
        if flags.is_unmapped() {
            assert!(
                contig.is_none() && pos.is_none(),
                "{name}: unmapped with a position"
            );
            assert_eq!(rec.mapping_quality().map(u8::from), Some(0), "{name}");
        } else {
            let cigar = rec.cigar();
            assert_eq!(cigar.read_length(), seq_len, "{name}: CIGAR vs SEQ");
            if let Some(op) = cigar.as_ref().first()
                && op.kind() == Kind::SoftClip
            {
                lead_clip = op.len();
            }
            let span = cigar.alignment_span();
            let (c, p) = (contig.unwrap(), pos.unwrap());
            assert!(
                p + span - 1 <= lens[c],
                "{name}: alignment beyond contig end"
            );
        }
        let mapq = rec.mapping_quality().map_or(255, u8::from);
        out.push((name, flags.bits(), contig, pos, mapq, lead_clip));
    }
    out
}

/// Validates with `samtools view` when it is installed (not on every dev machine / CI
/// runner); returns the record count it saw.
fn samtools_count(path: &Path) -> Option<usize> {
    let Ok(out) = Command::new("samtools")
        .args(["view", "-c", path.to_str().unwrap()])
        .output()
    else {
        assert!(
            std::env::var_os("MAPOV_REQUIRE_SAMTOOLS").is_none(),
            "MAPOV_REQUIRE_SAMTOOLS is set but samtools is not on PATH"
        );
        eprintln!("samtools not found on PATH; skipping samtools validation");
        return None;
    };
    assert!(
        out.status.success() && out.stderr.is_empty(),
        "samtools rejected {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    Some(
        String::from_utf8(out.stdout)
            .unwrap()
            .trim()
            .parse()
            .unwrap(),
    )
}

fn check_against_golden(name: &str, sam: &str) {
    let path = golden(name);
    if std::env::var_os("MAPOV_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, sam).unwrap();
        eprintln!("blessed {}", path.display());
        return;
    }
    let expected = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (run with MAPOV_BLESS=1)", path.display()));
    if expected != sam {
        let first = expected
            .lines()
            .zip(sam.lines())
            .position(|(a, b)| a != b)
            .unwrap_or(expected.lines().count().min(sam.lines().count()));
        panic!(
            "{name}: output differs from the expected SAM at line {}\nexpected: {:?}\n     got: {:?}",
            first + 1,
            expected.lines().nth(first),
            sam.lines().nth(first)
        );
    }
}

/// Maps one fixture read file every supported way; all must equal the golden file.
fn map_fixture(test: &str, reads_rel: &str, golden_name: &str) -> String {
    let dir = tmp_dir(test);
    let idx = index(&dir);
    let reads = repo(reads_rel);
    let (idx, reads) = (idx.to_str().unwrap(), reads.to_str().unwrap());

    // Reference run: CPU, one thread, to a file.
    let cpu_file = dir.join("cpu.sam");
    run(
        &[
            "map",
            idx,
            reads,
            "--device",
            "cpu",
            "-t",
            "1",
            "-o",
            cpu_file.to_str().unwrap(),
            "-q",
        ],
        &dir,
    );
    let cpu = normalize(&std::fs::read(&cpu_file).unwrap());
    check_against_golden(golden_name, &cpu);

    // Automatic device (the GPU strategy when a usable GPU passes its self-test),
    // several threads, SAM on stdout: identical.
    let auto = run(&["map", idx, reads, "-t", "4"], &dir);
    let stderr = String::from_utf8_lossy(&auto.stderr);
    if !stderr.contains("selected gpu-banded-i32") {
        eprintln!("no usable GPU; the automatic run used the CPU:\n{stderr}");
    }
    assert!(
        normalize(&auto.stdout) == cpu,
        "{test}: auto device / 4 threads differs"
    );
    // Again, now from the calibration cache.
    let cached = run(&["map", idx, reads, "-t", "3"], &dir);
    assert!(
        normalize(&cached.stdout) == cpu,
        "{test}: cached run differs"
    );

    let parsed = parse(cpu.as_bytes());
    if let Some(n) = samtools_count(&cpu_file) {
        assert_eq!(n, parsed.len());
    }
    let _ = std::fs::remove_dir_all(&dir);
    cpu
}

#[test]
fn simulated_reads_match_expected_sam() {
    let sam = map_fixture(
        "sim",
        "tests/data/reads/sim_se150.fq",
        "sim_se150.expected.sam",
    );
    let records = parse(sam.as_bytes());
    assert_eq!(records.len(), 420, "one record per read, in input order");

    // Sanity check against the simulation truth (not Level B, which is task 2.8): the
    // expected file must not bless a badly broken mapper.
    let truth = std::fs::read_to_string(repo("tests/data/reads/sim_se150.truth.tsv")).unwrap();
    let (mut correct, mut ambiguous, mut sim) = (0, 0, 0);
    for (line, rec) in truth.lines().skip(1).zip(&records) {
        let f: Vec<&str> = line.split('\t').collect();
        let (name, contig, pos, strand, decoy) = (f[0], f[1], f[2], f[3], f[8] == "1");
        assert_eq!(rec.0, name, "input order");
        let (_, flag, ref_id, start, mapq, clip) = rec;
        let mapped = flag & 0x4 == 0;
        if decoy {
            assert!(
                !mapped || *mapq == 0,
                "decoy {name} mapped with MAPQ {mapq}"
            );
            continue;
        }
        sim += 1;
        let want_contig = if contig == "ctg1" { 0 } else { 1 };
        let reverse = flag & 0x10 != 0;
        // Truth gives the leftmost reference base of the whole read; SAM POS excludes the
        // leading soft clip.
        let unclipped = start.map(|s| s as i64 - *clip as i64);
        let true_pos: i64 = pos.parse().unwrap();
        if mapped
            && *ref_id == Some(want_contig)
            && reverse == (strand == "-")
            && unclipped.is_some_and(|u| (u - true_pos).abs() <= 5)
        {
            correct += 1;
        } else if mapped && *mapq == 0 {
            // A tie between copies of a repeat (the fixture has an exact repeat and a
            // paralog): reported as ambiguous, which is right.
            ambiguous += 1;
        } else {
            panic!("{name} confidently misplaced: {rec:?}, truth {line}");
        }
    }
    assert_eq!(sim, 400);
    assert!(
        correct >= 380,
        "only {correct}/400 simulated reads at their true position"
    );
    assert!(
        correct + ambiguous >= 395,
        "{correct} correct + {ambiguous} ambiguous of 400"
    );
}

#[test]
fn edge_reads_match_expected_sam() {
    let sam = map_fixture(
        "edge",
        "tests/data/reads/edge_reads.fq",
        "edge_reads.expected.sam",
    );
    let records = parse(sam.as_bytes());
    assert_eq!(records.len(), 18);
    // The expectations of tests/data/reads/edge_reads.truth.tsv, so a re-bless cannot
    // silently accept a regression: (read, flag, contig, POS, MAPQ).
    let get = |name: &str| records.iter().find(|r| r.0 == name).unwrap();
    for (name, flag, contig, pos, mapq) in [
        ("edge_all_n", 4, None, None, 0),
        ("edge_empty", 4, None, None, 0),
        ("edge_short_10bp", 4, None, None, 0),
        ("edge_ctg1_start", 0, Some(0), Some(1), 60),
        ("edge_ctg1_end", 0, Some(0), Some(19_851), 60),
        ("edge_ctg2_start", 0, Some(1), Some(1), 60),
        ("edge_ctg2_end", 0, Some(1), Some(4_851), 60),
        ("edge_revcomp", 16, Some(1), Some(2_001), 60),
        ("edge_paralog_b", 0, Some(0), Some(11_201), 60),
        ("edge_lowercase", 0, Some(1), Some(3_001), 60),
        ("edge_iupac", 0, Some(1), Some(4_001), 60),
    ] {
        let r = get(name);
        assert_eq!((r.1, r.2, r.3, r.4), (flag, contig, pos, mapq), "{name}");
    }
    // Exact repeat: either copy, but MAPQ 0.
    let rep = get("edge_exact_repeat");
    assert!(rep.3 == Some(2_201) || rep.3 == Some(8_201), "{rep:?}");
    assert_eq!(rep.4, 0, "exact repeat must have MAPQ 0");
    // Deletion in the A30 homopolymer (ctg1:6001-6030) is left-aligned: 50M1D99M from
    // 5951 puts it on the first A.
    let line = |name: &str| {
        sam.lines()
            .find(|l| l.starts_with(&format!("{name}\t")))
            .unwrap()
            .split('\t')
            .nth(5)
            .unwrap()
            .to_owned()
    };
    assert_eq!(line("edge_homopolymer_del"), "50M1D99M");
    assert_eq!(line("edge_long_deletion"), "75M30D75M");
    assert_eq!(line("edge_long_insertion"), "70M15I65M");
}

#[test]
fn failed_runs_leave_no_output_file() {
    let dir = tmp_dir("fail");
    let idx = index(&dir);
    let out = dir.join("out.sam");
    let status = Command::new(MAPOV)
        .args([
            "map",
            idx.to_str().unwrap(),
            repo("tests/data/damaged/truncated.fq").to_str().unwrap(),
            "--device",
            "cpu",
            "-o",
            out.to_str().unwrap(),
        ])
        .env("MAPOV_CACHE_DIR", &dir)
        .output()
        .unwrap();
    assert_eq!(status.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&status.stderr).contains("truncated"));
    let left: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .filter(|n| n.to_string_lossy().starts_with("out.sam"))
        .collect();
    assert!(left.is_empty(), "left behind: {left:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn usage_errors_exit_with_code_2() {
    for args in [&["map"][..], &["frobnicate"], &["map", "a", "b", "-t", "0"]] {
        let out = Command::new(MAPOV).args(args).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{args:?}");
    }
    let out = Command::new(MAPOV).arg("--version").output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).starts_with("mapov "));
}
