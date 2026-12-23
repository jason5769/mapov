# mapov

**A lightweight, vendor-neutral, GPU-accelerated read mapper built on Vulkan.**

> ⚠️ **Status: early development — not usable yet.** The commands below describe the
> planned interface. See [`PROGRESS.md`](PROGRESS.md) for what is implemented.

Most GPU-accelerated sequence aligners require NVIDIA GPUs and CUDA. mapov uses
**Vulkan compute** instead, so it can use the GPU you actually have — AMD, Intel, Apple,
ARM Mali, Qualcomm Adreno or NVIDIA — on desktops, laptops, Android tablets and iPads.
When no suitable GPU is available it runs on the CPU, with the same results.

## Features (planned)

- **Input:** reference genome in FASTA; reads in FASTA or FASTQ (plain or gzipped).
- **Output:** SAM, BAM or CRAM.
- **Runs anywhere:** Windows, Linux, macOS, Android, iPadOS.
- **Automatic device tuning:** on first run mapov tests your GPU, verifies its results
  against the CPU, and picks the fastest correct configuration. The choice is cached.
- **Low memory:** reads are streamed in fixed-size batches, so memory use does not grow
  with input size. On devices where CPU and GPU share memory, data is not copied twice.
- **Reproducible:** the same input gives the same output on every device.

### Current scope

The first release targets **short reads (e.g. Illumina) against small references** such
as viral, bacterial or mitochondrial genomes and targeted gene panels. Larger references,
paired-end reads and long reads are on the roadmap.

> mapov is research software. It is not validated for clinical or diagnostic use.

## Requirements

- A GPU with **Vulkan 1.1** or newer drivers (optional — mapov falls back to the CPU).
  - Windows / Linux: current vendor GPU drivers.
  - macOS / iPadOS: Vulkan via MoltenVK (bundled).
  - Android: Android 9+ device with Vulkan 1.1 support.
- To build from source: the latest stable [Rust toolchain](https://rustup.rs/) and the
  [Vulkan SDK](https://vulkan.lunarg.com/) (for the shader compiler).

## Installation

Pre-built binaries are not available yet. To build from source:

```sh
git clone <repository-url> mapov
cd mapov
cargo build --release
# binary: target/release/mapov
```

Android and iPad packaging will be documented when available.

## Usage (planned)

**1. Build an index of the reference** (once per reference):

```sh
mapov index reference.fa -o reference.mpi
```

**2. Map reads:**

```sh
# SAM to stdout
mapov map reference.mpi reads.fastq.gz > aligned.sam

# BAM / CRAM, chosen by file extension
mapov map reference.mpi reads.fastq.gz -o aligned.bam
mapov map reference.mpi reads.fastq.gz -o aligned.cram --reference reference.fa
```

**Common options:**

| Option | Description |
| :--- | :--- |
| `-o, --output <FILE>` | Output file (`.sam`, `.bam`, `.cram`). Default: SAM on stdout. |
| `-t, --threads <N>` | CPU worker threads. Default: all cores. |
| `--device <auto\|cpu\|gpu:N>` | Compute device. Default: `auto`. |
| `--recalibrate` | Re-run the GPU self-test and tuning. |
| `--list-devices` | Show detected devices and the selected configuration. |

The output works with standard tools such as `samtools`, `IGV` and `bcftools`.

## Contributing

Architecture, coding standards and the development workflow are described in
[`AGENTS.md`](AGENTS.md). Current tasks are tracked in [`PROGRESS.md`](PROGRESS.md).

## License

Licensed under the [Apache License 2.0](LICENSE).
