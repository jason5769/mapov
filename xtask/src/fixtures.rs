//! Deterministic test-fixture generator (`cargo xtask fixtures`), PROGRESS.md task 0.5.
//!
//! Every file under `tests/data/` except `README.md` is generated here from a fixed seed
//! with a self-contained PRNG (SplitMix64), so the bytes never change with dependency or
//! platform versions. Each output file draws from its own PRNG stream, so adding a case to
//! one file does not change the others. The test at the bottom regenerates everything in
//! memory and fails if the committed files differ.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// Master seed for all fixtures.
const SEED: u64 = 0x6d61_706f_7630_3031; // "mapov001"

const READ_LEN: usize = 150;
/// Every 21st simulated read is a decoy: 400 simulated reads + 20 decoys.
const N_SIM_READS: usize = 420;
const DECOY_EVERY: usize = 21;
/// Simulated error rates, in parts per million per base.
const SUB_PPM: u64 = 10_000; // 1 %
const INS_PPM: u64 = 500; // 0.05 %
const DEL_PPM: u64 = 500; // 0.05 %

/// Directory (relative to the workspace root) owned by this generator.
pub const DATA_DIR: &str = "tests/data";
/// Hand-written files in `DATA_DIR` that the generator does not own.
const HAND_WRITTEN: &[&str] = &["tests/data/README.md"];

/// One generated file: path relative to the workspace root, and its exact bytes.
pub struct Fixture {
    /// Path relative to the workspace root, with `/` separators.
    pub path: String,
    /// Exact file contents.
    pub bytes: Vec<u8>,
}

// ---------------------------------------------------------------------------------------
// PRNG
// ---------------------------------------------------------------------------------------

/// SplitMix64. Integer-only so results are identical on every platform.
struct Rng(u64);

impl Rng {
    /// Independent stream for one output file.
    fn stream(id: u64) -> Self {
        let mut r = Rng(SEED ^ id.wrapping_mul(0xA24B_AED4_963E_E407));
        r.next_u64();
        r
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform-enough value in `0..n` (`n > 0`); multiply-shift, deterministic.
    fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next_u64()) * u128::from(n)) >> 64) as u64
    }

    fn below_usize(&mut self, n: usize) -> usize {
        self.below(n as u64) as usize
    }

    fn base(&mut self) -> u8 {
        b"ACGT"[self.below_usize(4)]
    }

    fn seq(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.base()).collect()
    }

    /// A different nucleotide than `b` (N stays N).
    fn mutate(&mut self, b: u8) -> u8 {
        if b == b'N' {
            return b'N';
        }
        let others: Vec<u8> = b"ACGT".iter().copied().filter(|&x| x != b).collect();
        others[self.below_usize(others.len())]
    }
}

// ---------------------------------------------------------------------------------------
// Sequence helpers
// ---------------------------------------------------------------------------------------

fn complement(b: u8) -> u8 {
    match b {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        b'T' => b'A',
        _ => b'N',
    }
}

fn revcomp(s: &[u8]) -> Vec<u8> {
    s.iter().rev().map(|&b| complement(b)).collect()
}

fn text(s: &[u8]) -> &str {
    std::str::from_utf8(s).unwrap_or("<non-utf8>")
}

fn fasta(records: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = String::new();
    for (name, seq) in records {
        let _ = writeln!(out, ">{name}");
        for chunk in seq.chunks(60) {
            let _ = writeln!(out, "{}", text(chunk));
        }
    }
    out.into_bytes()
}

fn fastq_record(out: &mut String, name: &str, seq: &[u8], qual: &[u8]) {
    let _ = write!(out, "@{name}\n{}\n+\n{}\n", text(seq), text(qual));
}

/// Run-length CIGAR builder.
#[derive(Default)]
struct Cigar(Vec<(u32, char)>);

impl Cigar {
    fn push(&mut self, op: char) {
        match self.0.last_mut() {
            Some((n, last)) if *last == op => *n += 1,
            _ => self.0.push((1, op)),
        }
    }
}

impl std::fmt::Display for Cigar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (n, op) in &self.0 {
            write!(f, "{n}{op}")?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// Reference
// ---------------------------------------------------------------------------------------

struct Reference {
    ctg1: Vec<u8>,
    ctg2: Vec<u8>,
    features: String,
}

/// Two synthetic contigs with known hard regions (positions are 0-based here, 1-based in
/// the features file).
fn reference() -> Reference {
    let mut rng = Rng::stream(1);
    let mut ctg1 = rng.seq(20_000);
    let ctg2 = rng.seq(5_000);
    let mut feats = String::from("contig\tstart\tend\tname\tdescription\n");

    // Exact repeat: reads here are ambiguous and must get MAPQ 0.
    let src = ctg1[2000..3000].to_vec();
    ctg1[8000..9000].copy_from_slice(&src);
    feats.push_str("ctg1\t2001\t3000\trepeat_exact_a\tidentical to repeat_exact_b\n");
    feats.push_str("ctg1\t8001\t9000\trepeat_exact_b\tidentical to repeat_exact_a\n");

    // Diverged copy (paralog-like, ~2 % substitutions).
    let mut para = ctg1[4000..5000].to_vec();
    let mut nsub = 0;
    for b in &mut para {
        if rng.below(1_000_000) < 20_000 {
            *b = rng.mutate(*b);
            nsub += 1;
        }
    }
    ctg1[11000..12000].copy_from_slice(&para);
    feats.push_str("ctg1\t4001\t5000\tparalog_a\tsource of paralog_b\n");
    let _ = writeln!(
        feats,
        "ctg1\t11001\t12000\tparalog_b\tcopy of paralog_a with {nsub} substitutions"
    );

    ctg1[6000..6030].fill(b'A');
    feats.push_str("ctg1\t6001\t6030\thomopolymer_A30\t30 x A\n");
    ctg1[6500..6520].fill(b'C');
    feats.push_str("ctg1\t6501\t6520\thomopolymer_C20\t20 x C\n");
    ctg1[14000..14100].fill(b'N');
    feats.push_str("ctg1\t14001\t14100\tn_stretch\t100 x N (assembly gap)\n");

    Reference {
        ctg1,
        ctg2,
        features: feats,
    }
}

// ---------------------------------------------------------------------------------------
// Simulated reads with ground truth (Level B style, small)
// ---------------------------------------------------------------------------------------

fn high_qual(rng: &mut Rng) -> u8 {
    b'!' + 30 + rng.below(11) as u8 // Q30..Q40
}

fn low_qual(rng: &mut Rng) -> u8 {
    b'!' + 2 + rng.below(14) as u8 // Q2..Q15 at simulated errors
}

fn simulated_reads(r: &Reference) -> (Vec<u8>, Vec<u8>) {
    let mut rng = Rng::stream(2);
    let contigs: [(&str, &[u8]); 2] = [("ctg1", &r.ctg1), ("ctg2", &r.ctg2)];
    let total: usize = contigs.iter().map(|c| c.1.len()).sum();
    let mut fq = String::new();
    let mut truth = String::from("read\tcontig\tpos\tstrand\tcigar\tsubs\tins\tdels\tdecoy\n");

    for k in 0..N_SIM_READS {
        let name = format!("sim{k:04}");
        if k % DECOY_EVERY == DECOY_EVERY - 1 {
            let seq = rng.seq(READ_LEN);
            let qual: Vec<u8> = (0..READ_LEN).map(|_| high_qual(&mut rng)).collect();
            fastq_record(&mut fq, &name, &seq, &qual);
            let _ = writeln!(truth, "{name}\t*\t0\t*\t*\t0\t0\t0\t1");
            continue;
        }
        loop {
            let mut pick = rng.below_usize(total);
            let (ctg_name, ctg) = if pick < contigs[0].1.len() {
                contigs[0]
            } else {
                pick -= contigs[0].1.len();
                let _ = pick;
                contigs[1]
            };
            let start = rng.below_usize(ctg.len() - READ_LEN);
            let (mut seq, mut qual, mut cigar) = (Vec::new(), Vec::new(), Cigar::default());
            let (mut subs, mut ins, mut dels) = (0, 0, 0);
            let mut i = start;
            while seq.len() < READ_LEN && i < ctg.len() {
                let roll = rng.below(1_000_000);
                if roll < INS_PPM && !seq.is_empty() {
                    seq.push(rng.base());
                    qual.push(low_qual(&mut rng));
                    cigar.push('I');
                    ins += 1;
                } else if roll < INS_PPM + DEL_PPM && !seq.is_empty() {
                    i += 1;
                    cigar.push('D');
                    dels += 1;
                } else {
                    let mut b = ctg[i];
                    if b == b'N' {
                        qual.push(b'#');
                    } else if rng.below(1_000_000) < SUB_PPM {
                        b = rng.mutate(b);
                        qual.push(low_qual(&mut rng));
                        subs += 1;
                    } else {
                        qual.push(high_qual(&mut rng));
                    }
                    seq.push(b);
                    cigar.push('M');
                    i += 1;
                }
            }
            if seq.len() < READ_LEN {
                continue; // ran off the contig end; draw again
            }
            let strand = if rng.below(2) == 1 { '-' } else { '+' };
            if strand == '-' {
                seq = revcomp(&seq);
                qual.reverse();
            }
            fastq_record(&mut fq, &name, &seq, &qual);
            let _ = writeln!(
                truth,
                "{name}\t{ctg_name}\t{}\t{strand}\t{cigar}\t{subs}\t{ins}\t{dels}\t0",
                start + 1
            );
            break;
        }
    }
    (fq.into_bytes(), truth.into_bytes())
}

// ---------------------------------------------------------------------------------------
// Mapping-level edge-case reads (AGENTS.md §6.2)
// ---------------------------------------------------------------------------------------

struct EdgeRead {
    name: &'static str,
    seq: Vec<u8>,
    /// contig, 1-based pos, strand, cigar — or `*` fields when unmapped is expected.
    truth: (&'static str, usize, char, String),
    expect: String,
}

fn edge_reads(r: &Reference) -> (Vec<u8>, Vec<u8>) {
    let mut rng = Rng::stream(3);
    let c1 = &r.ctg1;
    let c2 = &r.ctg2;
    let full = |ctg: &'static str, start: usize| (ctg, start + 1, '+', format!("{READ_LEN}M"));
    let mut reads = Vec::new();

    let mut s = c1[1000..1150].to_vec();
    for p in [20, 60, 100, 120, 140] {
        s[p] = b'N';
    }
    reads.push(EdgeRead {
        name: "edge_n_inside",
        seq: s,
        truth: full("ctg1", 1000),
        expect: "maps; 5 N bases count as mismatches or neutral, never crash".into(),
    });
    reads.push(EdgeRead {
        name: "edge_all_n",
        seq: vec![b'N'; READ_LEN],
        truth: ("*", 0, '*', "*".into()),
        expect: "unmapped".into(),
    });
    reads.push(EdgeRead {
        name: "edge_empty",
        seq: Vec::new(),
        truth: ("*", 0, '*', "*".into()),
        expect: "unmapped; zero-length record is valid input".into(),
    });
    reads.push(EdgeRead {
        name: "edge_short_10bp",
        seq: c1[3100..3110].to_vec(),
        truth: ("*", 0, '*', "*".into()),
        expect: "unmapped (shorter than seed length); never crash".into(),
    });
    for (name, ctg_name, ctg, start) in [
        ("edge_ctg1_start", "ctg1", c1, 0),
        ("edge_ctg1_end", "ctg1", c1, c1.len() - READ_LEN),
        ("edge_ctg2_start", "ctg2", c2, 0),
        ("edge_ctg2_end", "ctg2", c2, c2.len() - READ_LEN),
    ] {
        reads.push(EdgeRead {
            name,
            seq: ctg[start..start + READ_LEN].to_vec(),
            truth: full(ctg_name, start),
            expect: "maps exactly at the contig boundary".into(),
        });
    }
    reads.push(EdgeRead {
        name: "edge_revcomp",
        seq: revcomp(&c2[2000..2150]),
        truth: ("ctg2", 2001, '-', format!("{READ_LEN}M")),
        expect: "maps on the reverse strand".into(),
    });
    reads.push(EdgeRead {
        name: "edge_homopolymer_A30",
        seq: c1[5950..6100].to_vec(),
        truth: full("ctg1", 5950),
        expect: "maps; contains a 30 x A run".into(),
    });
    {
        // One A deleted from the A30 run; truth uses the left-aligned deletion position.
        let mut left = 6000;
        while left > 5950 && c1[left - 1] == b'A' {
            left -= 1;
        }
        let mut s = c1[5950..6100].to_vec();
        s.remove(6000 - 5950);
        let before = left - 5950;
        let after = READ_LEN - 1 - before;
        reads.push(EdgeRead {
            name: "edge_homopolymer_del",
            seq: s,
            truth: ("ctg1", 5951, '+', format!("{before}M1D{after}M")),
            expect: "maps; 1 bp deletion in homopolymer, reported left-aligned".into(),
        });
    }
    reads.push(EdgeRead {
        name: "edge_exact_repeat",
        seq: c1[2200..2350].to_vec(),
        truth: full("ctg1", 2200),
        expect: "ambiguous: ctg1:2201 or ctg1:8201 equally good; MAPQ must be 0".into(),
    });
    {
        let s = c1[11200..11350].to_vec();
        let diffs = s
            .iter()
            .zip(&c1[4200..4350])
            .filter(|(a, b)| a != b)
            .count();
        let expect = if diffs == 0 {
            "ambiguous: identical to paralog_a window; MAPQ must be 0".to_owned()
        } else {
            format!(
                "maps to paralog_b (ctg1:11201), not paralog_a (ctg1:4201); {diffs} distinguishing bases"
            )
        };
        reads.push(EdgeRead {
            name: "edge_paralog_b",
            seq: s,
            truth: full("ctg1", 11200),
            expect,
        });
    }
    reads.push(EdgeRead {
        name: "edge_spans_n_stretch",
        seq: c1[13975..14125].to_vec(),
        truth: full("ctg1", 13975),
        expect: "100 reference N in the middle; mapping optional, never crash".into(),
    });
    reads.push(EdgeRead {
        name: "edge_lowercase",
        seq: c2[3000..3150].to_ascii_lowercase(),
        truth: full("ctg2", 3000),
        expect: "maps; input bases are case-insensitive".into(),
    });
    {
        let mut s = c2[4000..4150].to_vec();
        s[10] = b'R';
        s[50] = b'Y';
        s[90] = b'K';
        reads.push(EdgeRead {
            name: "edge_iupac",
            seq: s,
            truth: full("ctg2", 4000),
            expect: "maps; IUPAC codes R/Y/K treated as ambiguous bases".into(),
        });
    }
    {
        let mut s = c2[1000..1075].to_vec();
        s.extend_from_slice(&c2[1105..1180]);
        reads.push(EdgeRead {
            name: "edge_long_deletion",
            seq: s,
            truth: ("ctg2", 1001, '+', "75M30D75M".into()),
            expect: "maps; 30 bp deletion (band width test)".into(),
        });
    }
    {
        let mut s = c2[500..570].to_vec();
        s.extend(rng.seq(15));
        s.extend_from_slice(&c2[570..635]);
        reads.push(EdgeRead {
            name: "edge_long_insertion",
            seq: s,
            truth: ("ctg2", 501, '+', "70M15I65M".into()),
            expect: "maps; 15 bp insertion".into(),
        });
    }

    let mut fq = String::new();
    let mut truth = String::from("read\tcontig\tpos\tstrand\tcigar\texpectation\n");
    for e in &reads {
        fastq_record(&mut fq, e.name, &e.seq, &vec![b'I'; e.seq.len()]);
        let (ctg, pos, strand, cigar) = &e.truth;
        let _ = writeln!(
            truth,
            "{}\t{ctg}\t{pos}\t{strand}\t{cigar}\t{}",
            e.name, e.expect
        );
    }
    (fq.into_bytes(), truth.into_bytes())
}

// ---------------------------------------------------------------------------------------
// Level A pairwise edge cases (query vs. target window)
// ---------------------------------------------------------------------------------------

/// (id, category, query, target, description)
type EdgePair = (String, &'static str, Vec<u8>, Vec<u8>, String);

fn edge_pairs() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut rng = Rng::stream(4);
    let mut pairs: Vec<EdgePair> = Vec::new();
    let mut add = |id: &str, cat: &'static str, q: Vec<u8>, t: Vec<u8>, desc: &str| {
        pairs.push((id.to_owned(), cat, q, t, desc.to_owned()));
    };

    let t = rng.seq(150);
    add(
        "identical_150",
        "basic",
        t.clone(),
        t.clone(),
        "query == target",
    );
    let mut q = t.clone();
    q[75] = rng.mutate(q[75]);
    add(
        "mismatch_1",
        "basic",
        q,
        t.clone(),
        "one substitution at offset 75",
    );
    let mut q = t.clone();
    q.insert(75, rng.base());
    add(
        "insertion_1",
        "basic",
        q,
        t.clone(),
        "1 bp insertion at offset 75",
    );
    let mut q = t.clone();
    q.remove(75);
    add(
        "deletion_1",
        "basic",
        q,
        t.clone(),
        "1 bp deletion at offset 75",
    );

    let mut q = t.clone();
    for p in [10, 75, 140] {
        q[p] = b'N';
    }
    add(
        "query_has_n",
        "ambiguity",
        q,
        t.clone(),
        "N at query offsets 10, 75, 140",
    );
    let mut tn = t.clone();
    tn[30] = b'N';
    add(
        "target_has_n",
        "ambiguity",
        t.clone(),
        tn,
        "N at target offset 30",
    );
    add(
        "query_all_n",
        "ambiguity",
        vec![b'N'; 150],
        t.clone(),
        "query is 150 x N",
    );
    add(
        "query_lowercase",
        "ambiguity",
        t.to_ascii_lowercase(),
        t.clone(),
        "lowercase query",
    );

    add(
        "query_empty",
        "degenerate",
        Vec::new(),
        t.clone(),
        "zero-length query",
    );
    add(
        "target_empty",
        "degenerate",
        t.clone(),
        Vec::new(),
        "zero-length target",
    );
    add(
        "both_empty",
        "degenerate",
        Vec::new(),
        Vec::new(),
        "both zero-length",
    );
    add(
        "query_one_base",
        "degenerate",
        t[75..76].to_vec(),
        t.clone(),
        "1 bp query",
    );

    {
        let mut tt = rng.seq(50);
        tt.extend(std::iter::repeat_n(b'A', 20));
        tt.extend(rng.seq(50));
        let mut q = tt.clone();
        q.remove(60);
        add(
            "homopolymer_del",
            "tie_breaking",
            q,
            tt,
            "1 A deleted from a 20 x A run: equivalent gap positions",
        );
    }
    {
        let mut tt = rng.seq(50);
        for _ in 0..15 {
            tt.extend_from_slice(b"AC");
        }
        tt.extend(rng.seq(50));
        let mut q = tt.clone();
        q.drain(60..62);
        add(
            "dinucleotide_del",
            "tie_breaking",
            q,
            tt,
            "one AC unit deleted from (AC)x15: equivalent gap positions",
        );
    }

    let t300 = rng.seq(300);
    add(
        "query_at_target_start",
        "boundary",
        t300[..150].to_vec(),
        t300.clone(),
        "query = target[0..150]",
    );
    add(
        "query_at_target_end",
        "boundary",
        t300[150..].to_vec(),
        t300.clone(),
        "query = target[150..300]",
    );
    let t400 = rng.seq(400);
    add(
        "query_inside_target",
        "boundary",
        t400[100..250].to_vec(),
        t400.clone(),
        "query = target[100..250]",
    );
    {
        let t100 = rng.seq(100);
        let mut q = rng.seq(25);
        q.extend_from_slice(&t100);
        q.extend(rng.seq(25));
        add(
            "query_longer_than_target",
            "boundary",
            q,
            t100,
            "25 bp random flanks around the full target",
        );
    }

    add(
        "revcomp",
        "strand",
        revcomp(&t),
        t.clone(),
        "query is the reverse complement of target",
    );
    add(
        "complement_only",
        "strand",
        t.iter().map(|&b| complement(b)).collect(),
        t.clone(),
        "query is the complement (not reversed): near-zero local score expected",
    );

    for n in [8, 16, 32, 33, 64, 65] {
        let mut q = t300[..150].to_vec();
        q.extend_from_slice(&t300[150 + n..]);
        add(
            &format!("deletion_{n}"),
            "band",
            q,
            t300.clone(),
            &format!("{n} bp deletion at offset 150"),
        );
    }
    for n in [32, 65] {
        let mut q = t300[..150].to_vec();
        q.extend(rng.seq(n));
        q.extend_from_slice(&t300[150..]);
        add(
            &format!("insertion_{n}"),
            "band",
            q,
            t300.clone(),
            &format!("{n} bp insertion at offset 150"),
        );
    }

    for len in [16_383, 16_384, 32_767, 32_768] {
        let tt = rng.seq(len);
        add(
            &format!("int16_identical_{len}"),
            "int16_limit",
            tt.clone(),
            tt,
            "identical; score = len x match crosses i16::MAX at 16384 (match=2) / 32768 (match=1)",
        );
    }

    let queries: Vec<(String, Vec<u8>)> =
        pairs.iter().map(|p| (p.0.clone(), p.2.clone())).collect();
    let targets: Vec<(String, Vec<u8>)> =
        pairs.iter().map(|p| (p.0.clone(), p.3.clone())).collect();
    let mut tsv = String::from("id\tcategory\tquery_len\ttarget_len\tdescription\n");
    for (id, cat, q, t, desc) in &pairs {
        let _ = writeln!(tsv, "{id}\t{cat}\t{}\t{}\t{desc}", q.len(), t.len());
    }
    (fasta(&queries), fasta(&targets), tsv.into_bytes())
}

// ---------------------------------------------------------------------------------------
// Damaged inputs (field-condition tests, docs/validation-plan.md §4)
// ---------------------------------------------------------------------------------------

fn damaged(sim_fastq: &[u8]) -> Vec<Fixture> {
    let mut rng = Rng::stream(5);
    // First 4 complete records (16 lines) of the simulated reads.
    let lines: Vec<&[u8]> = sim_fastq.split(|&b| b == b'\n').collect();
    let mut head = Vec::new();
    for line in lines.iter().take(16) {
        head.extend_from_slice(line);
        head.push(b'\n');
    }

    // Truncated: 4 good records, then the 5th cut in the middle of its quality line.
    let mut truncated = head.clone();
    for line in lines.iter().skip(16).take(3) {
        truncated.extend_from_slice(line);
        truncated.push(b'\n');
    }
    if let Some(qual) = lines.get(19) {
        truncated.extend_from_slice(&qual[..qual.len() / 2]);
    }

    let mut mismatch = head.clone();
    mismatch.extend_from_slice(b"@bad_qual_len\nACGTACGTAC\n+\nIIIII\n");

    let mut missing_plus = head;
    missing_plus.extend_from_slice(b"@bad_separator\nACGTACGTAC\nACGTACGTAC\nIIIIIIIIII\n");

    // gzip magic + header, then garbage instead of a deflate stream.
    let mut gz = vec![0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff];
    gz.extend((0..64).map(|_| rng.below(256) as u8));

    vec![
        fixture("damaged/truncated.fq", truncated),
        fixture("damaged/qual_length_mismatch.fq", mismatch),
        fixture("damaged/missing_plus_line.fq", missing_plus),
        fixture("damaged/corrupt.fq.gz", gz),
    ]
}

// ---------------------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------------------

fn fixture(rel: &str, bytes: Vec<u8>) -> Fixture {
    Fixture {
        path: format!("{DATA_DIR}/{rel}"),
        bytes,
    }
}

/// Generates every fixture file in memory.
pub fn generate() -> Vec<Fixture> {
    let r = reference();
    let (sim_fq, sim_truth) = simulated_reads(&r);
    let (edge_fq, edge_truth) = edge_reads(&r);
    let (pq, pt, ptsv) = edge_pairs();

    let mut out = vec![
        fixture(
            "ref/tiny_ref.fa",
            fasta(&[
                ("ctg1".into(), r.ctg1.clone()),
                ("ctg2".into(), r.ctg2.clone()),
            ]),
        ),
        fixture("ref/tiny_ref.features.tsv", r.features.into_bytes()),
        fixture("reads/sim_se150.truth.tsv", sim_truth),
        fixture("reads/edge_reads.fq", edge_fq),
        fixture("reads/edge_reads.truth.tsv", edge_truth),
        fixture("pairs/edge_queries.fa", pq),
        fixture("pairs/edge_targets.fa", pt),
        fixture("pairs/edge_pairs.tsv", ptsv),
    ];
    out.extend(damaged(&sim_fq));
    out.push(fixture("reads/sim_se150.fq", sim_fq));
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// Writes all fixtures under `root`.
pub fn write(root: &Path) -> Result<(), String> {
    for f in generate() {
        let path = root.join(&f.path);
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        }
        fs::write(&path, &f.bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Lists files that are missing, different, or present but no longer generated.
pub fn stale(root: &Path) -> Vec<String> {
    let generated = generate();
    let mut problems: Vec<String> = generated
        .iter()
        .filter(|f| fs::read(root.join(&f.path)).ok().as_deref() != Some(f.bytes.as_slice()))
        .map(|f| f.path.clone())
        .collect();
    let mut on_disk = Vec::new();
    list_files(&root.join(DATA_DIR), root, &mut on_disk);
    for path in on_disk {
        let known =
            generated.iter().any(|f| f.path == path) || HAND_WRITTEN.contains(&path.as_str());
        if !known {
            problems.push(format!("{path} (not generated)"));
        }
    }
    problems
}

fn list_files(dir: &Path, root: &Path, out: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            list_files(&path, root, out);
        } else if let Ok(rel) = path.strip_prefix(root) {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_fixtures_are_up_to_date() {
        let root = crate::workspace_root();
        let problems = stale(&root);
        assert!(
            problems.is_empty(),
            "stale fixtures: {problems:?}; run `cargo xtask fixtures` and commit the result"
        );
    }

    #[test]
    fn generation_is_deterministic() {
        let a = generate();
        let b = generate();
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.path, y.path);
            assert_eq!(x.bytes, y.bytes, "{} differs between runs", x.path);
        }
    }

    #[test]
    fn simulated_truth_matches_read_count() {
        let r = reference();
        let (fq, truth) = simulated_reads(&r);
        let records = fq.iter().filter(|&&b| b == b'\n').count() / 4;
        let rows = truth.iter().filter(|&&b| b == b'\n').count() - 1;
        assert_eq!(records, N_SIM_READS);
        assert_eq!(rows, N_SIM_READS);
    }

    #[test]
    fn simulated_reads_match_reference_at_truth_cigar() {
        // Every non-decoy read, re-oriented, must agree with the reference wherever the
        // truth CIGAR says M, except at its recorded substitutions.
        let r = reference();
        let (fq, truth) = simulated_reads(&r);
        let fq = String::from_utf8(fq).expect("ascii");
        let seqs: Vec<&str> = fq.lines().skip(1).step_by(4).collect();
        for (row, seq) in String::from_utf8(truth)
            .expect("ascii")
            .lines()
            .skip(1)
            .zip(seqs)
        {
            let f: Vec<&str> = row.split('\t').collect();
            if f[8] == "1" {
                continue;
            }
            let ctg = if f[1] == "ctg1" { &r.ctg1 } else { &r.ctg2 };
            let mut read = seq.as_bytes().to_vec();
            if f[3] == "-" {
                read = revcomp(&read);
            }
            let subs: usize = f[5].parse().expect("subs");
            let (mut ri, mut gi, mut mismatches) =
                (0usize, f[2].parse::<usize>().expect("pos") - 1, 0);
            let mut num = 0usize;
            for c in f[4].chars() {
                if let Some(d) = c.to_digit(10) {
                    num = num * 10 + d as usize;
                    continue;
                }
                for _ in 0..num {
                    match c {
                        'M' => {
                            if read[ri] != ctg[gi] {
                                mismatches += 1;
                            }
                            ri += 1;
                            gi += 1;
                        }
                        'I' => ri += 1,
                        'D' => gi += 1,
                        _ => panic!("unexpected op {c}"),
                    }
                }
                num = 0;
            }
            assert_eq!(ri, READ_LEN, "{row}");
            assert_eq!(mismatches, subs, "{row}");
        }
    }
}
