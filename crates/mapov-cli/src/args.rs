//! Command-line parsing.
//!
//! Hand-written rather than `clap`: the grammar is tiny, and a parser library would add a
//! dozen crates (and Windows console dependencies) to every mobile build.

use std::path::PathBuf;

/// Usage text for `mapov --help`.
pub const USAGE: &str = "\
mapov — GPU-accelerated read mapper (Vulkan), FASTA/FASTQ → SAM

Usage:
  mapov index <reference.fa[.gz]> [-o <index.mpi>]
  mapov map <index.mpi> <reads.fq[.gz]|reads.fa[.gz]> [options]
  mapov --list-devices
  mapov --version | --help

index options:
  -o, --output <FILE>     Index file. Default: <reference>.mpi

map options:
  -o, --output <FILE>     Output SAM file. Default: SAM on stdout.
                          (.bam and .cram are not supported yet.)
  -t, --threads <N>       Worker threads. Default: all cores.
      --device <D>        auto | cpu | gpu | gpu:<N>. Default: auto (GPU if a usable
                          one passes its self-test, otherwise CPU).
      --strategy <NAME>   Force an extension strategy: cpu-scalar-i32 | gpu-banded-i32.
                          A GPU strategy still has to pass its self-test.
      --recalibrate       Ignore the cached GPU calibration and run it again.

common options:
  -q, --quiet             Only warnings and errors on stderr.
  -v, --verbose           More detail on stderr.

Environment:
  MAPOV_CACHE_DIR         Directory of the GPU calibration cache.
";

/// Compute device for `map`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// GPU if usable, else CPU.
    Auto,
    /// CPU only.
    Cpu,
    /// A GPU (the best one, or the one with this index); error if unusable.
    Gpu(Option<u32>),
}

/// Log verbosity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verbosity {
    /// Warnings and errors.
    Quiet,
    /// Plus progress and summary.
    Normal,
    /// Plus details.
    Verbose,
}

/// `mapov map` arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapArgs {
    pub index: PathBuf,
    pub reads: PathBuf,
    pub output: Option<PathBuf>,
    pub threads: Option<usize>,
    pub device: Device,
    pub strategy: Option<String>,
    pub recalibrate: bool,
}

/// A parsed command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    Help,
    Version,
    ListDevices,
    Index {
        reference: PathBuf,
        output: Option<PathBuf>,
    },
    Map(MapArgs),
}

/// A usage error (exit code 2).
#[derive(Debug, PartialEq, Eq)]
pub struct UsageError(pub String);

impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}\nRun 'mapov --help' for usage.", self.0)
    }
}

fn usage(msg: impl Into<String>) -> UsageError {
    UsageError(msg.into())
}

/// Splits `--name=value` into `(--name, Some(value))`.
fn split_eq(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((n, v)) if n.starts_with("--") => (n, Some(v)),
        _ => (arg, None),
    }
}

/// Parses arguments (without the program name).
pub fn parse(args: &[String]) -> Result<(Command, Verbosity), UsageError> {
    let mut verbosity = Verbosity::Normal;
    let mut positional: Vec<String> = Vec::new();
    let mut output = None;
    let mut threads = None;
    let mut device = None;
    let mut strategy = None;
    let mut recalibrate = false;
    let mut flags = Vec::new(); // command-like flags seen

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let (name, inline) = split_eq(arg);
        let mut value = |what: &str| -> Result<String, UsageError> {
            match inline {
                Some(v) => Ok(v.to_owned()),
                None => it
                    .next()
                    .cloned()
                    .ok_or_else(|| usage(format!("{name} needs a value ({what})"))),
            }
        };
        match name {
            "-h" | "--help" => flags.push("--help"),
            "-V" | "--version" => flags.push("--version"),
            "--list-devices" => flags.push("--list-devices"),
            "-q" | "--quiet" => verbosity = Verbosity::Quiet,
            "-v" | "--verbose" => verbosity = Verbosity::Verbose,
            "-o" | "--output" => output = Some(PathBuf::from(value("a file")?)),
            "-t" | "--threads" => {
                let v = value("a number")?;
                let n: usize = v
                    .parse()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| usage(format!("--threads: '{v}' is not a number >= 1")))?;
                threads = Some(n);
            }
            "--device" => {
                let v = value("auto, cpu, gpu or gpu:N")?;
                device = Some(match v.as_str() {
                    "auto" => Device::Auto,
                    "cpu" => Device::Cpu,
                    "gpu" => Device::Gpu(None),
                    other => match other.strip_prefix("gpu:").map(str::parse::<u32>) {
                        Some(Ok(n)) => Device::Gpu(Some(n)),
                        _ => {
                            return Err(usage(format!(
                                "--device: '{v}' is not auto, cpu, gpu or gpu:N"
                            )));
                        }
                    },
                });
            }
            "--strategy" => strategy = Some(value("a strategy name")?),
            "--recalibrate" => recalibrate = true,
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(usage(format!("unknown option '{arg}'")));
            }
            _ => positional.push(arg.clone()),
        }
    }

    if let Some(flag) = flags.first() {
        if !positional.is_empty() || flags.len() > 1 {
            return Err(usage(format!("{flag} takes no other arguments")));
        }
        let cmd = match *flag {
            "--help" => Command::Help,
            "--version" => Command::Version,
            _ => Command::ListDevices,
        };
        return Ok((cmd, verbosity));
    }

    let mut pos = positional.into_iter();
    let cmd = match pos.next().as_deref() {
        None => Command::Help,
        Some("help") => Command::Help,
        Some("index") => {
            let reference = pos
                .next()
                .ok_or_else(|| usage("index: missing <reference.fa>"))?;
            if threads.is_some() || device.is_some() || strategy.is_some() || recalibrate {
                return Err(usage("index only accepts -o/--output"));
            }
            Command::Index {
                reference: reference.into(),
                output,
            }
        }
        Some("map") => {
            let index = pos
                .next()
                .ok_or_else(|| usage("map: missing <index.mpi>"))?;
            let reads = pos.next().ok_or_else(|| usage("map: missing <reads.fq>"))?;
            Command::Map(MapArgs {
                index: index.into(),
                reads: reads.into(),
                output,
                threads,
                device: device.unwrap_or(Device::Auto),
                strategy,
                recalibrate,
            })
        }
        Some(other) => return Err(usage(format!("unknown command '{other}'"))),
    };
    if let Some(extra) = pos.next() {
        return Err(usage(format!("unexpected argument '{extra}'")));
    }
    Ok((cmd, verbosity))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Result<Command, UsageError> {
        let args: Vec<String> = s.split_whitespace().map(str::to_owned).collect();
        parse(&args).map(|(c, _)| c)
    }

    #[test]
    fn parses_commands_and_options() {
        assert_eq!(p("").unwrap(), Command::Help);
        assert_eq!(p("--version").unwrap(), Command::Version);
        assert_eq!(p("--list-devices").unwrap(), Command::ListDevices);
        assert_eq!(
            p("index ref.fa -o ref.mpi").unwrap(),
            Command::Index {
                reference: "ref.fa".into(),
                output: Some("ref.mpi".into())
            }
        );
        let Command::Map(m) =
            p("map i.mpi r.fq --threads=4 --device gpu:1 -o out.sam --recalibrate").unwrap()
        else {
            panic!()
        };
        assert_eq!(m.threads, Some(4));
        assert_eq!(m.device, Device::Gpu(Some(1)));
        assert_eq!(m.output, Some("out.sam".into()));
        assert!(m.recalibrate);
        let Command::Map(m) =
            p("map i.mpi r.fq -t 2 --strategy cpu-scalar-i32 --device cpu").unwrap()
        else {
            panic!()
        };
        assert_eq!((m.threads, m.device), (Some(2), Device::Cpu));
        assert_eq!(m.strategy.as_deref(), Some("cpu-scalar-i32"));
    }

    #[test]
    fn rejects_bad_input_with_a_message() {
        for (args, want) in [
            ("map i.mpi", "missing <reads.fq>"),
            ("map i.mpi r.fq extra", "unexpected argument"),
            ("map i.mpi r.fq -t 0", "not a number >= 1"),
            ("map i.mpi r.fq --device tpu", "not auto, cpu, gpu"),
            ("map i.mpi r.fq --bogus", "unknown option"),
            ("map i.mpi r.fq -o", "needs a value"),
            ("frobnicate", "unknown command"),
            ("index ref.fa -t 3", "only accepts -o"),
            ("--version map", "takes no other arguments"),
        ] {
            let e = p(args).unwrap_err().0;
            assert!(e.contains(want), "{args}: {e}");
        }
    }
}
