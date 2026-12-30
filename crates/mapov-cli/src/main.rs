//! `mapov` command-line entry point.
//!
//! This is the composition root (AGENTS.md §3, DIP): the only place where concrete
//! strategies, backends and I/O types are chosen and wired together.

#![forbid(unsafe_code)]
// The CLI is the one place allowed to write to the terminal directly.
#![allow(clippy::print_stdout, clippy::print_stderr)]

mod args;

use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use args::{Command, Device, MapArgs, Verbosity};
use mapov_align_cpu::{SCALAR_NAME, Saturation, ScalarStrategy, Tracer, estimate_mapq, self_test};
use mapov_core::{DeviceCapabilities, ExtensionStrategy, ScoringScheme};
use mapov_gpu::{
    BANDED_I32_NAME, BandedConfig, DeviceInfo, GpuBackend, GpuBandedI32, GpuError, VulkanBackend,
    VulkanOptions, banded_i32_requirements, list_devices,
};
use mapov_index::{MinimizerParams, ReferenceIndex};
use mapov_io::{ProgramInfo, SamWriter, SeqReader, read_reference};
use mapov_pipeline::select::{SelectOptions, StrategyOption, cached_choice, select};
use mapov_pipeline::{Engines, PipelineConfig};

const VERSION: &str = env!("CARGO_PKG_VERSION");
/// File name of the calibration cache inside the cache directory.
const CACHE_FILE: &str = "calibration.tsv";
/// Every strategy `--strategy` accepts.
const STRATEGIES: [&str; 2] = [SCALAR_NAME, BANDED_I32_NAME];

type CliResult<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    let (command, verbosity) = match args::parse(argv.get(1..).unwrap_or_default()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("mapov: {e}");
            return ExitCode::from(2);
        }
    };
    init_logging(verbosity);
    let result = match command {
        Command::Help => {
            print!("{}", args::USAGE);
            Ok(())
        }
        Command::Version => {
            println!("mapov {VERSION}");
            Ok(())
        }
        Command::ListDevices => list(),
        Command::Index { reference, output } => index(&reference, output),
        Command::Map(m) => map(m, &argv),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("mapov: error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Logs go to stderr (stdout may carry SAM), without colour codes.
fn init_logging(verbosity: Verbosity) {
    let level = match verbosity {
        Verbosity::Quiet => tracing::Level::WARN,
        Verbosity::Normal => tracing::Level::INFO,
        Verbosity::Verbose => tracing::Level::DEBUG,
    };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_max_level(level)
        .with_target(false)
        .without_time()
        .init();
}

/// The scoring scheme. Not configurable yet; part of the calibration cache key so a
/// cached choice is never reused for a scheme it was not validated with.
fn scoring() -> ScoringScheme {
    ScoringScheme::default()
}

fn scoring_key(sc: &ScoringScheme) -> String {
    format!(
        "sc{}-{}-{}-{}-{}",
        sc.match_score(),
        sc.mismatch_penalty(),
        sc.gap_open(),
        sc.gap_extend(),
        sc.ambiguous_penalty()
    )
}

/// Cache key of a device: vendor, device id, driver version, scoring (§4.4; the mapov
/// version is stored next to it).
fn device_key(info: &DeviceInfo, sc: &ScoringScheme) -> String {
    format!(
        "vulkan:{:04x}:{:04x}:{:08x}:{}",
        info.vendor_id,
        info.device_id,
        info.driver_version,
        scoring_key(sc)
    )
}

/// `MAPOV_CACHE_DIR`, else the platform's per-user cache directory; `None` if neither
/// is known (calibration then runs every time).
fn cache_file() -> Option<PathBuf> {
    let env = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let dir = env("MAPOV_CACHE_DIR").or_else(|| {
        if cfg!(windows) {
            env("LOCALAPPDATA").map(|d| d.join("mapov"))
        } else if cfg!(target_os = "macos") {
            env("HOME").map(|d| d.join("Library/Caches/mapov"))
        } else {
            env("XDG_CACHE_HOME")
                .or_else(|| env("HOME").map(|d| d.join(".cache")))
                .map(|d| d.join("mapov"))
        }
    })?;
    Some(dir.join(CACHE_FILE))
}

// ------------------------------------------------------------------------ --list-devices

fn list() -> CliResult<()> {
    let devices = match list_devices() {
        Ok(d) => d,
        Err(e) => {
            println!("No GPU acceleration: {e}. mapov runs on the CPU.");
            return Ok(());
        }
    };
    if devices.is_empty() {
        println!("No Vulkan devices. mapov runs on the CPU.");
    }
    let sc = scoring();
    let cache = cache_file();
    for (n, d) in devices.iter().enumerate() {
        match d {
            Ok(info) => {
                let key = device_key(info, &sc);
                let cached = cache
                    .as_deref()
                    .and_then(|f| cached_choice(f, &key, VERSION))
                    .map_or_else(
                        || "not calibrated".to_owned(),
                        |c| match c.as_str() {
                            mapov_pipeline::select::CACHE_NONE => "calibrated: CPU only".into(),
                            c => format!("calibrated: {c}"),
                        },
                    );
                println!(
                    "gpu:{n}  {}  ({:?}, Vulkan {}.{}, {}; {cached})",
                    info.caps.name,
                    info.kind,
                    info.api_version >> 22,
                    (info.api_version >> 12) & 0x3ff,
                    if info.caps.unified_memory {
                        "zero-copy buffers"
                    } else {
                        "staged buffers"
                    },
                );
            }
            Err(why) => println!("gpu:{n}  unusable: {why}"),
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------- index

fn index(reference: &Path, output: Option<PathBuf>) -> CliResult<()> {
    let output = output.unwrap_or_else(|| {
        let mut name = reference.as_os_str().to_owned();
        name.push(".mpi");
        PathBuf::from(name)
    });
    let start = Instant::now();
    let contigs = read_reference(reference)?;
    let index = ReferenceIndex::build(&contigs, MinimizerParams::default())?;
    index.write(&output)?;
    let bases: u64 = index.contigs().map(|(_, len)| len).sum();
    tracing::info!(
        "indexed {} contigs, {bases} bp, {} minimizer occurrences → {} ({:.2} s)",
        index.contig_count(),
        index.occurrence_count(),
        output.display(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

// ------------------------------------------------------------------------------- map

/// The accelerator for this run, or `None` for CPU-only (AGENTS.md §4.4).
fn accelerator(m: &MapArgs, sc: ScoringScheme) -> CliResult<Option<Box<dyn ExtensionStrategy>>> {
    if let Some(s) = &m.strategy {
        if !STRATEGIES.contains(&s.as_str()) {
            return Err(format!(
                "unknown strategy '{s}' (available: {})",
                STRATEGIES.join(", ")
            )
            .into());
        }
        if s == SCALAR_NAME {
            if matches!(m.device, Device::Gpu(_)) {
                return Err(format!(
                    "--strategy {s} runs on the CPU; it conflicts with --device gpu"
                )
                .into());
            }
            tracing::info!("strategy {s} forced: running on the CPU");
            return Ok(None);
        }
        if m.device == Device::Cpu {
            return Err(format!(
                "--strategy {s} is a GPU strategy; it conflicts with --device cpu"
            )
            .into());
        }
    }
    let wanted = match m.device {
        Device::Cpu => {
            tracing::info!("--device cpu: running on the CPU");
            return Ok(None);
        }
        Device::Auto => None,
        Device::Gpu(n) => Some(n),
    };
    // A GPU is required if the user asked for one (device or strategy).
    let required = wanted.is_some() || m.strategy.is_some();

    let options = VulkanOptions {
        device: wanted.flatten(),
        validation: std::env::var_os("MAPOV_VK_VALIDATION").is_some(),
        ..Default::default()
    };
    let backend = match VulkanBackend::new(options) {
        Ok(b) => b,
        Err(e @ (GpuError::Unavailable(_) | GpuError::NoDevice(_))) if !required => {
            tracing::info!("{e}; running on the CPU");
            return Ok(None);
        }
        Err(e) if !required => {
            tracing::warn!("GPU initialisation failed ({e}); running on the CPU");
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    };
    let info = backend.info().clone();
    tracing::info!("GPU: {} (gpu:{})", info.caps.name, info.index);

    // The opened backend serves the first build; later builds (if any) open the same
    // device again.
    let first = RefCell::new(Some(backend));
    let device = info.index;
    let gpu_options = VulkanOptions {
        device: Some(device),
        ..options
    };
    let option = StrategyOption {
        name: BANDED_I32_NAME.into(),
        device_key: device_key(&info, &sc),
        capabilities: DeviceCapabilities::Gpu(info.kind, info.caps.clone()),
        requirements: banded_i32_requirements(),
        build: Box::new(move || {
            let backend = match first.borrow_mut().take() {
                Some(b) => b,
                None => VulkanBackend::new(gpu_options).map_err(|e| e.to_string())?,
            };
            GpuBandedI32::new(backend, sc, BandedConfig::default())
                .map(|s| Box::new(s) as Box<dyn ExtensionStrategy>)
                .map_err(|e| e.to_string())
        }),
        validate: Box::new(move |s| {
            self_test(s, sc, Saturation::Never)
                .map(|r| format!("{} jobs identical to the CPU reference", r.jobs))
                .map_err(|m| m.to_string())
        }),
    };
    let opts = SelectOptions {
        cache_file: cache_file(),
        recalibrate: m.recalibrate,
        forced: m.strategy.clone(),
        version: VERSION.into(),
    };
    let selection = select(vec![option], &opts)?;
    if selection.strategy.is_none() && required {
        return Err("a GPU was requested, but no GPU strategy passed its self-test on it".into());
    }
    Ok(selection.strategy)
}

/// Where SAM goes: stdout, or a temporary file renamed over `-o` only after a complete
/// run, so an interrupted or failed run never leaves a truncated file behind.
enum Output {
    Stdout(BufWriter<std::io::Stdout>),
    File {
        file: BufWriter<File>,
        tmp: PathBuf,
        dest: PathBuf,
    },
}

impl Output {
    fn create(dest: Option<&Path>) -> CliResult<Self> {
        let Some(dest) = dest else {
            return Ok(Self::Stdout(BufWriter::new(std::io::stdout())));
        };
        let ext = dest
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        if let Some(ext @ ("bam" | "cram")) = ext.as_deref() {
            return Err(format!(
                "{}: .{ext} output is not supported yet; write .sam",
                dest.display()
            )
            .into());
        }
        let mut tmp = dest.as_os_str().to_owned();
        tmp.push(format!(".tmp{}", std::process::id()));
        let tmp = PathBuf::from(tmp);
        let file = File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
        Ok(Self::File {
            file: BufWriter::new(file),
            tmp,
            dest: dest.to_owned(),
        })
    }
}

impl Write for Output {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Stdout(w) => w.write(buf),
            Self::File { file, .. } => file.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Stdout(w) => w.flush(),
            Self::File { file, .. } => file.flush(),
        }
    }
}

impl Drop for Output {
    /// Removes the temporary file if the run did not complete.
    fn drop(&mut self) {
        if let Self::File { tmp, .. } = self {
            let _ = std::fs::remove_file(tmp);
        }
    }
}

fn map(m: MapArgs, argv: &[String]) -> CliResult<()> {
    let start = Instant::now();
    let sc = scoring();
    let index =
        ReferenceIndex::open(&m.index).map_err(|e| format!("{}: {e}", m.index.display()))?;
    // Open input and output before the (slower) device selection, so a typo fails fast.
    let reads = SeqReader::open(&m.reads)?;
    let output = Output::create(m.output.as_deref())?;
    let accelerator = accelerator(&m, sc)?;
    let accelerator_name = accelerator.as_ref().map(|s| s.name().to_owned());

    let threads = m.threads.unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    });
    let config = PipelineConfig {
        threads,
        ..PipelineConfig::default()
    };
    let engines = Engines {
        cpu: Box::new(move || Box::new(ScalarStrategy::new(sc))),
        accelerator,
        traceback: Box::new(move || Box::new(Tracer::new(sc))),
        mapq: Box::new(move |best, second| estimate_mapq(best, second, &sc)),
    };
    let program = ProgramInfo {
        version: VERSION.into(),
        command_line: Some(argv.join(" ")),
    };
    let mut writer = SamWriter::new(output, index.contigs(), &program)?;
    let stats = mapov_pipeline::run(&index, reads, &mut writer, &config, engines)?;

    let mut output = writer.into_inner();
    output.flush()?;
    if let Output::File { file, tmp, dest } = &mut output {
        file.get_ref().sync_all()?;
        std::fs::rename(&*tmp, &*dest)
            .map_err(|e| format!("cannot move {} to {}: {e}", tmp.display(), dest.display()))?;
    }
    let pct = |a: u64, b: u64| {
        if b == 0 {
            0.0
        } else {
            100.0 * a as f64 / b as f64
        }
    };
    let engines = match &accelerator_name {
        Some(name) => format!(
            "{name}: {}, {SCALAR_NAME}: {} ({} saturated re-runs)",
            stats.accelerator_jobs, stats.cpu_jobs, stats.reruns
        ),
        None => format!("{SCALAR_NAME}: {}", stats.cpu_jobs),
    };
    tracing::info!(
        "{} reads, {} mapped ({:.1} %), {} extension jobs ({engines}), {threads} threads, {:.2} s",
        stats.reads,
        stats.mapped,
        pct(stats.mapped, stats.reads),
        stats.jobs,
        start.elapsed().as_secs_f64()
    );
    if stats.accelerator_disabled {
        tracing::warn!("the GPU failed during the run; the rest was mapped on the CPU");
    }
    Ok(())
}
