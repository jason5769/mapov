//! Reads the committed fixtures in `tests/data/` (see its README for what they contain).

// Test-only helpers live outside `#[test]` functions; clippy.toml only exempts those.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::Write;
use std::path::{Path, PathBuf};

use mapov_io::{FormatError, InputError, SeqReader, read_reference};

fn data(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data")
        .join(rel)
}

#[test]
fn reads_reference() {
    let contigs = read_reference(&data("ref/tiny_ref.fa")).unwrap();
    let summary: Vec<(&str, usize)> = contigs.iter().map(|c| (c.name.as_str(), c.len())).collect();
    assert_eq!(summary, [("ctg1", 20_000), ("ctg2", 5_000)]);
    // The 100 bp assembly gap is the only ambiguous stretch.
    assert_eq!(contigs[0].seq.mask().count(), 100);
}

#[test]
fn reads_simulated_and_edge_reads() {
    let sim: Vec<_> = SeqReader::open(&data("reads/sim_se150.fq"))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(sim.len(), 420);
    assert!(sim.iter().all(|r| r.len() == 150 && r.qual().is_some()));

    let edge: Vec<_> = SeqReader::open(&data("reads/edge_reads.fq"))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(edge.len(), 18);
    let empty = edge.iter().find(|r| r.name() == "edge_empty").unwrap();
    assert!(empty.is_empty());
}

#[test]
fn gzip_is_detected_by_content() {
    let plain = std::fs::read(data("reads/edge_reads.fq")).unwrap();
    let dir = std::env::temp_dir().join(format!("mapov-io-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Deliberately no .gz extension.
    let path = dir.join("edge_reads.fastq");
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(&plain).unwrap();
    // Two gzip members back to back, like BGZF.
    let member = enc.finish().unwrap();
    std::fs::write(&path, [member.clone(), member].concat()).unwrap();
    let n = SeqReader::open(&path)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
        .len();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(n, 36);
}

fn first_error(rel: &str) -> InputError {
    SeqReader::open(&data(rel))
        .unwrap()
        .find_map(Result::err)
        .expect("damaged input must produce an error")
}

#[test]
fn damaged_inputs_give_clear_errors() {
    let expect = [
        ("damaged/truncated.fq", 5, FormatError::Truncated),
        (
            "damaged/missing_plus_line.fq",
            0,
            FormatError::MissingPlus(String::new()),
        ),
        (
            "damaged/qual_length_mismatch.fq",
            0,
            FormatError::QualityLength { seq: 0, qual: 0 },
        ),
    ];
    for (file, want_record, want_kind) in expect {
        let err = first_error(file);
        let msg = err.to_string();
        match err {
            InputError::Format {
                record, name, kind, ..
            } => {
                assert!(name.is_some(), "{file}: error must name the record: {msg}");
                assert_eq!(
                    std::mem::discriminant(&kind),
                    std::mem::discriminant(&want_kind),
                    "{file}: {msg}"
                );
                if want_record != 0 {
                    assert_eq!(record, want_record, "{file}: {msg}");
                }
            }
            other => panic!("{file}: expected a format error, got {other}"),
        }
    }
    assert!(matches!(
        first_error("damaged/corrupt.fq.gz"),
        InputError::Io { .. }
    ));
}
