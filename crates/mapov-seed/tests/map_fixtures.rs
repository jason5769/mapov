//! Seeds the fixture reads against the fixture reference, aligns every candidate with the
//! CPU oracle, and checks the best placement against the simulation's ground truth.
//!
//! This is a smoke test of index + seeding + extension working together, not the Level B
//! accuracy evaluation (task 2.8): it guards against gross regressions such as a strand
//! or coordinate mix-up.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use mapov_align_cpu::Tracer;
use mapov_core::{Read, ScoringScheme, Strand};
use mapov_index::{MinimizerParams, ReferenceIndex};
use mapov_io::{SeqReader, read_reference};
use mapov_seed::{Candidate, SeedParams, Seeder};

fn data(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data")
        .join(rel)
}

/// Best placement of a read: `(contig, strand, implied 0-based read start, score)` plus
/// whether another candidate placement scored the same (a repeat).
struct Placement {
    contig: String,
    strand: Strand,
    start: i64,
    score: i32,
    tied: Vec<(String, Strand, i64)>,
}

fn place(read: &Read, index: &ReferenceIndex, seeder: &mut Seeder<'_>) -> Option<Placement> {
    let mut cands: Vec<Candidate> = Vec::new();
    seeder.candidates(read.seq().view(), &mut cands).unwrap();
    let rc = read.seq().reverse_complement();
    let mut tracer = Tracer::new(ScoringScheme::default());
    let mut scored = Vec::new();
    for c in &cands {
        let q = match c.strand {
            Strand::Forward => read.seq().view(),
            Strand::Reverse => rc.view(),
        };
        let seg = tracer.align(&c.job(q, index).unwrap(), None).unwrap();
        let start =
            (c.target_start + u64::from(seg.target_start)) as i64 - i64::from(seg.query_start);
        let name = index.contig_name(c.contig).unwrap().to_owned();
        scored.push((seg.score, name, c.strand, start));
    }
    // First candidate wins ties: candidates come in a deterministic order.
    let best = scored.iter().map(|s| s.0).max()?;
    let mut tops = scored.into_iter().filter(|s| s.0 == best);
    let (score, contig, strand, start) = tops.next()?;
    let tied = tops
        .filter(|t| (t.1.as_str(), t.2, t.3) != (contig.as_str(), strand, start))
        .map(|t| (t.1, t.2, t.3))
        .collect();
    Some(Placement {
        contig,
        strand,
        start,
        score,
        tied,
    })
}

fn truth_table(rel: &str) -> HashMap<String, Vec<String>> {
    std::fs::read_to_string(data(rel))
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| {
            let f: Vec<String> = l.split('\t').map(str::to_owned).collect();
            (f[0].clone(), f)
        })
        .collect()
}

fn strand(s: &str) -> Strand {
    if s == "-" {
        Strand::Reverse
    } else {
        Strand::Forward
    }
}

fn index() -> ReferenceIndex {
    let contigs = read_reference(&data("ref/tiny_ref.fa")).unwrap();
    ReferenceIndex::build(&contigs, MinimizerParams::default()).unwrap()
}

#[test]
fn simulated_reads_map_to_their_origin() {
    let index = index();
    let mut seeder = Seeder::new(&index, SeedParams::default());
    let truth = truth_table("reads/sim_se150.truth.tsv");
    let (mut total, mut correct, mut wrong_unique, mut decoys, mut decoys_placed) = (0, 0, 0, 0, 0);
    let mut failures = Vec::new();
    for read in SeqReader::open(&data("reads/sim_se150.fq")).unwrap() {
        let read = read.unwrap();
        let t = &truth[read.name()];
        let placement = place(&read, &index, &mut seeder);
        if t[8] == "1" {
            decoys += 1;
            // A decoy may get a weak local hit, never a near-full-length one.
            if placement.as_ref().is_some_and(|p| p.score >= 75) {
                decoys_placed += 1;
            }
            continue;
        }
        total += 1;
        let want = (
            t[1].clone(),
            strand(&t[3]),
            t[2].parse::<i64>().unwrap() - 1,
        );
        let ok =
            |c: &str, s: Strand, st: i64| c == want.0 && s == want.1 && (st - want.2).abs() <= 5;
        match &placement {
            Some(p) if ok(&p.contig, p.strand, p.start) => correct += 1,
            // In an exact repeat the true copy may lose the tie; that read gets MAPQ 0.
            Some(p) if p.tied.iter().any(|(c, s, st)| ok(c, *s, *st)) => correct += 1,
            Some(p) => {
                if p.tied.is_empty() {
                    wrong_unique += 1;
                }
                failures.push(format!(
                    "{} truth {want:?} got {} {:?} {} score {}",
                    read.name(),
                    p.contig,
                    p.strand,
                    p.start,
                    p.score
                ));
            }
            None => failures.push(format!("{} truth {want:?} unmapped", read.name())),
        }
    }
    let sensitivity = f64::from(correct) / f64::from(total);
    assert_eq!((total, decoys), (400, 20));
    assert!(
        sensitivity >= 0.98,
        "sensitivity {sensitivity:.3} ({correct}/{total}); failures:\n{}",
        failures.join("\n")
    );
    assert_eq!(
        wrong_unique,
        0,
        "confidently wrong:\n{}",
        failures.join("\n")
    );
    assert_eq!(decoys_placed, 0, "decoys with strong hits");
}

#[test]
fn edge_reads_behave() {
    let index = index();
    let mut seeder = Seeder::new(&index, SeedParams::default());
    let truth = truth_table("reads/edge_reads.truth.tsv");
    for read in SeqReader::open(&data("reads/edge_reads.fq")).unwrap() {
        let read = read.unwrap();
        let t = &truth[read.name()];
        let placement = place(&read, &index, &mut seeder);
        if t[1] == "*" {
            assert!(placement.is_none(), "{} should be unmapped", read.name());
            continue;
        }
        let p = placement.unwrap_or_else(|| panic!("{} unmapped", read.name()));
        let want_start = t[2].parse::<i64>().unwrap() - 1;
        let hit = |c: &str, s: Strand, st: i64| {
            c == t[1] && s == strand(&t[3]) && (st - want_start).abs() <= 5
        };
        assert!(
            hit(&p.contig, p.strand, p.start) || p.tied.iter().any(|(c, s, st)| hit(c, *s, *st)),
            "{}: expected {} {} {} ({}), got {} {:?} {}",
            read.name(),
            t[1],
            t[3],
            want_start,
            t[5],
            p.contig,
            p.strand,
            p.start
        );
    }
}
