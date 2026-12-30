# mapov

**A lightweight, vendor-neutral, GPU-accelerated read mapper built on Vulkan.**

> ⚠️ **Status: early development.** mapov maps single-end short reads to small
> references and writes SAM, on a Vulkan GPU or the CPU. BAM/CRAM output, paired-end
> reads and large references are not implemented yet; accuracy has not yet been
> benchmarked against other mappers. So far it has been tested only on Windows with an
> AMD integrated GPU; other devices will be tested once the
> feature set is complete.

Most GPU-accelerated sequence aligners require NVIDIA GPUs and CUDA. mapov uses
**Vulkan compute** instead, so it can use the GPU you actually have — AMD, Intel, Apple,
ARM Mali, Qualcomm Adreno or NVIDIA — on desktops, laptops, Android tablets and iPads.
When no suitable GPU is available it runs on the CPU, with the same results.

## Features (planned)

- **Input:** reference genome in FASTA; reads in FASTA or FASTQ (plain or gzipped).
- **Output:** SAM (BAM and CRAM planned).
- **Runs anywhere:** Windows, Linux, macOS, Android, iPadOS.
- **Automatic device tuning:** on first run mapov tests your GPU, verifies its results
  against the CPU, and picks the fastest correct configuration. The choice is cached.
- **Low memory:** reads are streamed in fixed-size batches, so memory use does not grow
  with input size. On devices where CPU and GPU share memory, data is not copied twice.
- **Reproducible:** the same input gives the same output on every device.
- **Private by design:** works fully offline; your sequencing data never leaves the device.

## Who is it for?

mapov is designed for places where there is no server, no reliable internet, and no
NVIDIA GPU — only a laptop or tablet:

- **Inherited disease gene panels** in clinics and field labs (e.g. sickle cell, cystic
  fibrosis, spinal muscular atrophy), with results reviewed by a genetic counselor or
  clinician.
- **Pharmacogenomics panels** to guide drug dosing (e.g. *CYP2C19*, *DPYD*).
- **Outbreak response in the field** — mapping viral reads (SARS-CoV-2, Ebola, Zika, mpox)
  next to a portable sequencer.
- **Antimicrobial resistance** detection in hospital labs with limited resources.
- **Food safety and agriculture** — foodborne bacteria and crop viruses.
- **Teaching and remote research** — students' laptops, ships, polar stations, and
  Apple Silicon or AMD/Intel machines where CUDA tools cannot run.

How mapov is validated for each of these — species, open datasets and tests — is described
in [`docs/validation-plan.md`](docs/validation-plan.md).

### Current scope

The first release targets **short reads (e.g. Illumina) against small references** such
as viral, bacterial or mitochondrial genomes and targeted gene panels. Larger references,
paired-end reads and long reads are on the roadmap.

> mapov is research software. It is not validated for clinical or diagnostic use.

## Requirements

- **GPU acceleration requires Vulkan 1.1 or newer.** A GPU is optional: without one,
  mapov runs on the CPU and produces the same results, only slower.
- Windows / Linux: current vendor GPU drivers. macOS / iPadOS: Vulkan through MoltenVK
  (bundled).
- To build from source: the latest stable [Rust toolchain](https://rustup.rs/). Compiled
  shaders are included, so the [Vulkan SDK](https://vulkan.lunarg.com/) is only needed if
  you modify shaders (then run `cargo xtask shaders`).

### Device support tiers

These tiers are the **targets** mapov is designed for. Device testing is in progress: so
far only Windows with an AMD integrated GPU has been tested. Each device class will be
marked as tested here once it has passed mapov's correctness and performance checks.

| Tier | Devices | What to expect |
| :--- | :--- | :--- |
| **Supported** | Android devices that launched with Android 10 or newer · iPads with an A12 chip or newer (iPad Air 3rd gen, iPad mini 5th gen, iPad 8th gen and later; M-series recommended) · Intel 6th-gen Core (Skylake) or newer · AMD Ryzen APUs · Apple Silicon Macs · discrete AMD / NVIDIA / Intel GPUs | GPU acceleration expected to work. Tested so far: AMD Ryzen APU on Windows. |
| **Best effort** | Older devices whose drivers report Vulkan 1.1 (e.g. Snapdragon 835 / Mali-G71/G72 devices updated to Android 9 or 10) | GPU may work; mapov falls back to a simpler kernel or the CPU if needed. |
| **CPU only** | Devices without Vulkan 1.1 (e.g. Mali Midgard GPUs, very old integrated graphics) | Runs on the CPU. |

Not sure about your device? Run `mapov --list-devices`, or look it up on
[gpuinfo.org](https://vulkan.gpuinfo.org/).

On first run, mapov tests your GPU, checks its results against the CPU, and disables any
GPU configuration that gives wrong results; the choice is cached per device and driver.
(Comparing GPU speed against the CPU is planned.)

## Installation

Pre-built binaries are not available yet. To build from source:

```sh
git clone <repository-url> mapov
cd mapov
cargo build --release
# binary: target/release/mapov
```

Android and iPad packaging will be documented when available.

## Usage

**1. Build an index of the reference** (once per reference):

```sh
mapov index reference.fa -o reference.mpi
```

Without `-o` the index is written next to the reference as `reference.fa.mpi`. The index
contains the reference sequence, so mapping needs only the index file.

**2. Map reads:**

```sh
# SAM to stdout
mapov map reference.mpi reads.fastq.gz > aligned.sam

# SAM to a file (written only when the run completes; no partial file on failure)
mapov map reference.mpi reads.fastq.gz -o aligned.sam
```

BAM and CRAM output are planned; `-o aligned.bam` is rejected for now.

**Common options:**

| Option | Description |
| :--- | :--- |
| `-o, --output <FILE>` | Output SAM file. Default: SAM on stdout. |
| `-t, --threads <N>` | Worker threads. Default: all cores. |
| `--device <auto\|cpu\|gpu\|gpu:N>` | Compute device. `auto` (default) uses a GPU if one passes its self-test, otherwise the CPU; `gpu` / `gpu:N` fail if the GPU is unusable. |
| `--strategy <NAME>` | Force an extension strategy: `cpu-scalar-i32` or `gpu-banded-i32`. A GPU strategy still has to pass its self-test. |
| `--recalibrate` | Ignore the cached choice and re-run the GPU self-test and timing. |
| `-q, --quiet` / `-v, --verbose` | Less / more progress output on stderr. |
| `mapov --list-devices` | Show detected GPUs and their cached configuration. |

The GPU calibration cache is stored in the per-user cache directory
(`%LOCALAPPDATA%\mapov`, `~/Library/Caches/mapov` or `~/.cache/mapov`); set
`MAPOV_CACHE_DIR` to use another directory. Output is identical on every device and for
any thread count.

The output works with standard tools such as `samtools`, `IGV` and `bcftools`.

## Contributing

Issues and pull requests are welcome. Before submitting, make sure these pass:

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

After editing a shader in `shaders/`, regenerate the committed SPIR-V with
`cargo xtask shaders` (needs the Vulkan SDK). Test fixtures in `tests/data/` are generated;
change `xtask/src/fixtures.rs` and run `cargo xtask fixtures` instead of editing them.

## License

Licensed under the [Apache License 2.0](LICENSE).
