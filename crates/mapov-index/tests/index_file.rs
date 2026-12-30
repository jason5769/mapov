//! Builds the index of the fixture reference, round-trips it through a file (mapped and
//! heap-read) and checks lookups against an independent scan.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use mapov_core::ContigId;
use mapov_index::{Hit, IndexError, MinimizerParams, MinimizerScratch, ReferenceIndex, minimizers};
use mapov_io::read_reference;

fn data(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data")
        .join(rel)
}

fn tmp(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{}-{name}", std::process::id()))
}

#[test]
fn build_write_open_lookup() {
    let contigs = read_reference(&data("ref/tiny_ref.fa")).unwrap();
    let params = MinimizerParams::default();
    let built = ReferenceIndex::build(&contigs, params).unwrap();
    // Deterministic.
    let again = ReferenceIndex::build(&contigs, params).unwrap();
    assert_eq!(built.as_words(), again.as_words());

    let path = tmp("tiny.mpi");
    built.write(&path).unwrap();
    let mapped = ReferenceIndex::open(&path).unwrap();
    assert!(mapped.is_memory_mapped() || cfg!(target_endian = "big"));
    let heap = ReferenceIndex::read(&path).unwrap();
    assert_eq!(mapped.as_words(), built.as_words());
    assert_eq!(heap.as_words(), built.as_words());

    for idx in [&built, &mapped, &heap] {
        assert_eq!(idx.params(), params);
        let summary: Vec<_> = idx.contigs().collect();
        assert_eq!(summary, [("ctg1", 20_000), ("ctg2", 5_000)]);
        for (id, c) in contigs.iter().enumerate() {
            let view = idx.contig_seq(ContigId(id as u32)).unwrap();
            assert_eq!(view, c.seq.view(), "contig {id} sequence differs");
        }
    }

    // Every minimizer of every contig is found at its own position, and nothing else
    // is stored.
    let mut scratch = MinimizerScratch::default();
    let mut expected = BTreeSet::new();
    for (id, c) in contigs.iter().enumerate() {
        let mut mins = Vec::new();
        minimizers(c.seq.view(), params, &mut scratch, &mut mins);
        for m in mins {
            expected.insert((
                m.hash,
                Hit {
                    contig: ContigId(id as u32),
                    pos: m.pos,
                    reverse: m.reverse,
                },
            ));
        }
    }
    let mut found = BTreeSet::new();
    for &(hash, _) in &expected {
        for hit in mapped.lookup(hash).unwrap().iter() {
            found.insert((hash, hit.unwrap()));
        }
    }
    assert_eq!(found, expected);
    assert_eq!(mapped.occurrence_count(), expected.len());
    assert!(mapped.lookup(u64::MAX).unwrap().is_empty());

    // The exact 1 kb repeat: its minimizers occur at least twice.
    let multi = expected
        .iter()
        .filter(|(h, _)| mapped.lookup(*h).unwrap().len() >= 2)
        .count();
    assert!(multi > 100, "repeat minimizers: {multi}");

    // Overwriting works even while another handle has the old file open on Unix; here
    // simply rewrite after dropping the mappings.
    drop((mapped, heap));
    built.write(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn damaged_files_are_rejected() {
    // A FASTA file is not an index.
    let err = ReferenceIndex::open(&data("ref/tiny_ref.fa")).unwrap_err();
    assert!(
        matches!(err, IndexError::NotAnIndex | IndexError::Corrupt(_)),
        "{err}"
    );

    let contigs = read_reference(&data("ref/tiny_ref.fa")).unwrap();
    let built = ReferenceIndex::build(&contigs, MinimizerParams::default()).unwrap();
    let path = tmp("trunc.mpi");
    built.write(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    for cut in [bytes.len() - 8, bytes.len() - 3, 50, 0] {
        std::fs::write(&path, &bytes[..cut]).unwrap();
        assert!(ReferenceIndex::open(&path).is_err(), "cut at {cut}");
        assert!(ReferenceIndex::read(&path).is_err(), "cut at {cut}");
    }
    std::fs::remove_file(&path).unwrap();

    let missing = tmp("does-not-exist.mpi");
    assert!(matches!(
        ReferenceIndex::open(&missing),
        Err(IndexError::Io { .. })
    ));
}
