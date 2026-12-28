# Test fixtures

Small, deterministic test data for unit, Level A and end-to-end tests (`AGENTS.md` §6).

**Every file here except this README is generated** by `cargo xtask fixtures` from a fixed
seed (`xtask/src/fixtures.rs`) using a self-contained PRNG, so the bytes never depend on
dependency or platform versions. Never edit them by hand: change the generator, run
`cargo xtask fixtures`, and commit the result. `cargo test` (test
`committed_fixtures_are_up_to_date`) and `cargo xtask fixtures --check` fail on stale,
missing or unknown files.

These fixtures are synthetic. Public real-world datasets for validation are specified in
`docs/validation-plan.md` and are downloaded, never committed.

Coordinates in all `.tsv` files are **1-based, inclusive**, like SAM.

## `ref/` — synthetic reference

| File | Contents |
| :--- | :--- |
| `tiny_ref.fa` | `ctg1` (20,000 bp) and `ctg2` (5,000 bp), random sequence, 60-column FASTA |
| `tiny_ref.features.tsv` | Known hard regions in `ctg1` |

Hard regions in `ctg1`: an exact 1 kb repeat (`repeat_exact_a/b`, reads there must get
MAPQ 0), a ~2 % diverged 1 kb copy (`paralog_a/b`, a miniature paralog trap), homopolymers
(30 × A, 20 × C) and a 100 bp `N` stretch (assembly gap).

## `reads/` — reads with ground truth

| File | Contents |
| :--- | :--- |
| `sim_se150.fq` | 420 single-end 150 bp reads: 400 simulated from the reference + 20 random decoys (every 21st read) |
| `sim_se150.truth.tsv` | Per read: contig, position, strand, true CIGAR (reference orientation), number of substitutions / insertions / deletions, decoy flag |
| `edge_reads.fq` | 18 mapping-level edge cases (all qualities `I`) |
| `edge_reads.truth.tsv` | Expected placement and a plain-language expectation per edge read |

Simulation model: substitutions 1 %, insertions 0.05 %, deletions 0.05 % per base; error
bases get low qualities (Q2–Q15), others Q30–Q40; reference `N` bases stay `N` with Q2;
strand chosen uniformly; reverse-strand reads are reverse-complemented in the FASTQ while
the truth CIGAR stays in reference orientation (as in SAM).

Edge reads cover: `N` inside a read, all-`N`, empty record, 10 bp read, both ends of both
contigs, reverse strand, homopolymer and a left-aligned homopolymer deletion, exact repeat,
paralog, read spanning the `N` stretch, lowercase, IUPAC codes, 30 bp deletion, 15 bp
insertion.

## `pairs/` — Level A pairwise cases (query vs. target window)

| File | Contents |
| :--- | :--- |
| `edge_queries.fa` / `edge_targets.fa` | 32 pairs, matched by record name |
| `edge_pairs.tsv` | id, category, lengths, description |

Categories: `basic`, `ambiguity` (N, lowercase), `degenerate` (empty, 1 bp), `tie_breaking`
(equivalent gap positions in homopolymer / dinucleotide repeats), `boundary`, `strand`,
`band` (indels of 8–65 bp around common band widths), `int16_limit` (identical sequences
of 16,383 / 16,384 / 32,767 / 32,768 bp, so the score crosses `i16::MAX` at match = 2 and
match = 1).

These files are **inputs only**. Expected scores, end positions and CIGARs come from the
CPU reference aligner and are checked in at
`crates/mapov-align-cpu/tests/golden/edge_pairs.expected.tsv` (regenerate with
`MAPOV_BLESS=1 cargo test -p mapov-align-cpu --test level_a_pairs`); every other strategy
must match them exactly.

## `damaged/` — malformed input

| File | Defect | Expected behaviour |
| :--- | :--- | :--- |
| `truncated.fq` | 5th record cut in the middle of its quality line | Clear error naming the record; no valid-looking partial output |
| `qual_length_mismatch.fq` | Quality shorter than sequence | Clear error naming the record |
| `missing_plus_line.fq` | Third line of a record is not `+` | Clear error naming the record |
| `corrupt.fq.gz` | Valid gzip header followed by garbage | Clear error; non-zero exit code |
