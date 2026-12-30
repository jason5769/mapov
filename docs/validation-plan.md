# Validation Plan — Use Cases, Species and Test Datasets

This document is the **specification of what mapov must be validated against**: which
real-world use cases it serves, which species each use case involves, which open
datasets represent each species, and which tests must pass.

- Validation has three levels. **A**: every GPU and SIMD strategy gives results identical
  to the CPU reference aligner (no tolerance). **B**: accuracy against simulated reads whose
  true origin is known (sensitivity, specificity, MAPQ calibration). **C**: concordance with
  established mappers on real reads. This document applies them to concrete data.
- The machine-readable manifest (`scripts/validation/datasets.toml`) is generated
  from this document and pins every dataset by accession + version + SHA-256.

**Pinning status legend**
- ✅ **Pinned** — exact accession is known and fixed here.
- 📌 **To pin** — source is chosen, exact run/accession must be selected, verified (public,
  license allows redistribution of derived results) and recorded in the manifest before use.

Every species has **(1)** a pinned reference genome, **(2)** deterministic simulated reads
generated from that reference with a fixed seed (Level B ground truth), and **(3)** at
least one public real-read sample (Level C). Real samples are never committed to the
repository; they are downloaded by the fetch script.

---

## 1. Use cases

| ID | Use case | Who / where | Reference scale | Read types needed |
| :--- | :--- | :--- | :--- | :--- |
| UC1 | Inherited disease gene panels | Clinic or field lab with portable sequencer + laptop; results reviewed by genetic counselor / clinician | Human panel + paralogs + decoys | Short; long (nanopore) later |
| UC2 | Pharmacogenomics panels | Ordinary clinics guiding drug dosing | Human panel + paralogs | Short; long later |
| UC3 | Outbreak / pathogen surveillance in the field | Outbreak response teams, public-health labs | Viral genomes (10–200 kb) | Short (amplicon); long later |
| UC4 | Antimicrobial resistance (AMR) | Low-resource hospital labs | Bacterial genomes (2–7 Mb) + resistance genes | Short |
| UC5 | Food safety and agriculture | Food inspection, farms, plant-disease surveillance | Bacterial / plant-viral genomes | Short |
| UC6 | Teaching, remote research, non-NVIDIA workstations | Students' laptops, ships, polar stations, Apple Silicon users | Small control genomes | Short |

Cross-cutting benefit for all use cases: **data never leaves the device** (no cloud upload),
which supports patient privacy and national rules on exporting genomic data.

mapov is research software; UC1/UC2 results are not diagnostic until validated by an
accredited laboratory. This plan is designed to produce the evidence such a validation
would need.

---

## 2. Species and datasets

### 2.1 Homo sapiens (UC1, UC2)

| Item | Value | Status |
| :--- | :--- | :--- |
| Reference | GRCh38 (GCA_000001405.15), analysis set without alt contigs | ✅ |
| Real sample | Genome in a Bottle **HG002 (NA24385)**, Illumina 2×150 WGS | 📌 exact run/file |
| Truth set | GIAB HG002 v4.2.1 small-variant benchmark (VCF + confident-region BED) on GRCh38 | ✅ version, 📌 file checksum |
| Known pathogenic variants | CDC **GeT-RM** characterized reference materials (Coriell) with public sequence data | 📌 sample selection |
| Simulated | Reads from panel regions with **spiked-in known variants** (below), fixed seed | generated |

**UC1 panel genes:** *HBB*, *HBA1/HBA2*, *CFTR*, *BRCA1*, *BRCA2*, *SMN1*, *PMS2*, *GBA1*.
**UC2 panel genes:** *CYP2D6*, *CYP2C19*, *DPYD*.

**Spiked-in variants (deterministic truth):**

| Variant | Type | Why it is in the test |
| :--- | :--- | :--- |
| *HBB* c.20A>T (p.Glu7Val, sickle cell) | SNV | Single-base change with high screening relevance |
| *CFTR* c.1521_1523del (p.Phe508del) | 3 bp deletion | Most common CF variant; indel alignment |
| *CYP2C19* c.681G>A (\*2) | SNV | Common PGx loss-of-function allele |
| *DPYD* c.1905+1G>A (\*2A) | Splice-site SNV | Toxicity-relevant PGx allele |
| Homopolymer indel in *BRCA1/BRCA2* (to choose) | 1 bp indel in homopolymer | Hardest indel context for aligners |
| Indel at band edge (synthetic, 20–40 bp) | Long indel | Exercises band-width limits |

**Paralog / pseudogene pairs (mismapping traps):**
*SMN1/SMN2*, *PMS2/PMS2CL*, *GBA1/GBAP1*, *CYP2D6/CYP2D7*, *HBA1/HBA2*.

### 2.2 Viruses (UC3)

| Species | Reference | Real sample | Status |
| :--- | :--- | :--- | :--- |
| SARS-CoV-2 | NC_045512.2 (Wuhan-Hu-1) | Public Illumina amplicon run (ARTIC scheme) from SRA / ENA | ✅ ref, 📌 run |
| Zaire ebolavirus | NC_002549.1 | Public run from 2014–2016 West Africa outbreak sequencing | ✅ ref, 📌 run |
| Zika virus | NC_012532.1 | Public run from 2015–2016 Americas outbreak sequencing | ✅ ref, 📌 run |
| Monkeypox virus (mpox) | NC_063383.1 | Public run from 2022 outbreak sequencing | ✅ ref, 📌 run |

### 2.3 Bacteria (UC4, UC5)

| Species | Use case | Reference | Real sample | Status |
| :--- | :--- | :--- | :--- | :--- |
| *Escherichia coli* K-12 MG1655 | UC4, UC6 | NC_000913.3 | Public Illumina WGS of MG1655 | ✅ ref, 📌 run |
| *Mycobacterium tuberculosis* H37Rv | UC4 | NC_000962.3 | Public Illumina WGS of a drug-resistant clinical isolate | ✅ ref, 📌 run |
| *Staphylococcus aureus* NCTC 8325 | UC4 | NC_007795.1 | Public Illumina WGS of an MRSA isolate | ✅ ref, 📌 run |
| *Klebsiella pneumoniae* HS11286 | UC4 | NC_016845.1 (chromosome) + plasmids | Public Illumina WGS of a carbapenem-resistant isolate | ✅ ref, 📌 run |
| *Salmonella enterica* Typhimurium LT2 | UC5 | NC_003197.2 | Public Illumina WGS (e.g. GenomeTrakr) | ✅ ref, 📌 run |
| *Listeria monocytogenes* EGD-e | UC5 | NC_003210.1 | Public Illumina WGS (e.g. GenomeTrakr) | ✅ ref, 📌 run |

**Resistance genes:** CARD (Comprehensive Antibiotic Resistance Database), pinned release 📌.
**Spiked-in resistance mutations:** *M. tuberculosis rpoB* S450L (rifampicin) and *katG*
S315T (isoniazid); acquired genes *mecA* (*S. aureus*) and *bla*KPC (*K. pneumoniae*).

### 2.4 Plant pathogen (UC5)

| Species | Reference | Real sample | Status |
| :--- | :--- | :--- | :--- |
| African cassava mosaic virus (DNA-A + DNA-B) | RefSeq genome | Public field sequencing run of infected cassava | 📌 ref, 📌 run |

### 2.5 Control genomes (UC6, smoke tests)

| Species | Reference | Real sample | Status |
| :--- | :--- | :--- | :--- |
| Phage phiX174 | NC_001422.1 | Illumina phiX control reads (public run) | ✅ ref, 📌 run |
| Enterobacteria phage lambda | NC_001416.1 | Public Illumina lambda run | ✅ ref, 📌 run |

---

## 3. Tests per use case

All use cases inherit Level A (exact CPU/GPU equivalence) on their datasets. Thresholds for
Level B are set from measured baselines (BWA-MEM, minimap2, Bowtie2 on the same data), never fixed
in advance.

### UC1 / UC2 — Human panels
| Test | Pass criterion |
| :--- | :--- |
| Spiked-in variant recovery | Every spiked-in variant is represented correctly in the CIGAR/alignment of ≥ the baseline fraction of covering reads |
| Paralog trap | Reads simulated from a paralog (e.g. *SMN2*) are **not** placed on the target (*SMN1*) with MAPQ ≥ 20; ambiguous reads get low MAPQ |
| Panel-vs-genome consistency | Panel-mode index gives the same placements as full-genome mapping for reads inside the panel (detects missing decoys) |
| HG002 concordance (Level C) | Within the recorded margin of baseline mappers inside the GIAB confident regions of the panel genes |
| GeT-RM known variants | Known pathogenic variant visible in alignments for the selected samples |

### UC3 — Viruses
| Test | Pass criterion |
| :--- | :--- |
| Divergence sweep | Sensitivity measured at 1%, 5%, 10% simulated divergence; within baseline margin |
| Amplicon depth | Very deep, uneven coverage (≥ 10,000×) processed within memory bound |
| Primer ends | Reads with primer sequence at ends align correctly (soft-clipping where expected) |
| Host contamination | Human reads mixed in: ≤ baseline rate mapped to the virus with MAPQ ≥ 20 |
| Mixed strains | Two-lineage mixture: reads assigned to correct lineage reference at baseline rate |

### UC4 / UC5 — Bacteria and plant virus
| Test | Pass criterion |
| :--- | :--- |
| Resistance mutation recovery | Spiked-in *rpoB*/*katG* mutations correctly aligned |
| Acquired-gene detection | Reads from *mecA* / *bla*KPC map to CARD entries at baseline rate |
| Plasmids / multiple contigs | Multi-sequence reference handled; correct contig in SAM |
| Repeats (rRNA operons, IS elements) | MAPQ calibration curve within baseline margin |
| Mixed species | Reads from another species in the set do not map with MAPQ ≥ 20 |

### UC6 — Controls and portability
| Test | Pass criterion |
| :--- | :--- |
| phiX / lambda smoke test | Runs on every supported device tier; output identical across devices |
| Cross-device determinism | Byte-identical SAM on Windows / Linux / macOS / Android / iPadOS |

---

## 4. Field-condition tests (all use cases)

| Test | Pass criterion |
| :--- | :--- |
| Offline | No network access attempted during `index` or `map` (verified with network disabled) |
| Memory cap | Panel and viral workloads complete within a 2 GB peak (tablet budget) |
| Time budget | Panel sample completes within a recorded budget on a mid-range iGPU laptop (budget set after first measurements) |
| Battery / thermal | 60-minute continuous run on a tablet: record throughput decay and energy per sample; no crash |
| Truncated FASTQ | Clear error naming the record; no partial-but-valid-looking output |
| Corrupt gzip | Clear error; non-zero exit code |
| Interrupted run | Output file is never left looking complete (write to temp, rename on success) |

---

## 5. Open design issue raised by this plan

**Panel references and paralogs.** If only panel genes are indexed, reads from paralogs and
pseudogenes have nowhere else to map and are placed on the target, creating false-positive
variants. Panel-mode indexes must therefore include the panel genes **plus** their
paralogs/pseudogenes and a decoy set, or the full genome. The "Panel-vs-genome
consistency" test (UC1) detects violations. Which of the two mapov uses is not yet decided.
