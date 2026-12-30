//! Strategy selection for an accelerator device (`AGENTS.md` §4.4):
//!
//! 1. **Filter** — drop strategies whose [`Requirements`] the device does not meet.
//! 2. **Validate** — run each remaining strategy's on-device self-test (the Level A
//!    check on a built-in fixture); a strategy that differs from the CPU reference in
//!    any way is disabled. This protects against driver and shader-compiler bugs.
//! 3. **Time** — run the survivors on a built-in timing batch; the fastest wins.
//! 4. **Cache** — remember the winner (or "none") per device, driver and mapov version,
//!    so later runs skip steps 2–3. `recalibrate` ignores the cache.
//!
//! If nothing survives, the run is CPU-only. Everything concrete (which strategies
//! exist, how to build and validate them) is supplied by the caller as
//! [`StrategyOption`]s, so this module depends on no GPU API (DIP, §3).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use mapov_core::{
    AlignMode, Band, DeviceCapabilities, ExtensionJob, ExtensionStrategy, PackedSeq, Requirements,
};

/// Builds a strategy instance.
pub type BuildFn = Box<dyn Fn() -> Result<Box<dyn ExtensionStrategy>, String>>;
/// Validates a strategy against the CPU reference; `Ok` carries a short summary.
pub type ValidateFn = Box<dyn Fn(&mut dyn ExtensionStrategy) -> Result<String, String>>;

/// One accelerator strategy on one device.
pub struct StrategyOption {
    /// Strategy name (as in `--strategy`).
    pub name: String,
    /// Identifies device and driver, e.g. `vulkan:1002:164c:00800117`. Part of the cache
    /// key together with the mapov version.
    pub device_key: String,
    /// What the device offers.
    pub capabilities: DeviceCapabilities,
    /// What the strategy needs.
    pub requirements: Requirements,
    /// Builds the strategy.
    pub build: BuildFn,
    /// The on-device self-test.
    pub validate: ValidateFn,
}

/// How the choice was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SelectionSource {
    /// `--strategy` named it (it still had to pass validation).
    Forced,
    /// Taken from the calibration cache.
    Cached,
    /// Validated and timed in this run.
    Calibrated,
    /// No strategy was eligible for the device.
    NoneEligible,
}

/// The outcome: an accelerator strategy, or `None` for CPU-only.
pub struct Selection {
    /// The chosen strategy, already built (and validated unless cached).
    pub strategy: Option<Box<dyn ExtensionStrategy>>,
    /// How it was chosen.
    pub source: SelectionSource,
    /// Human-readable log of the steps (also emitted through `tracing`).
    pub notes: Vec<String>,
}

/// Selection parameters.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SelectOptions {
    /// Calibration cache file; `None` disables caching.
    pub cache_file: Option<PathBuf>,
    /// Ignore the cache and calibrate again.
    pub recalibrate: bool,
    /// Use exactly this strategy (must be eligible and pass validation).
    pub forced: Option<String>,
    /// mapov version, part of the cache key.
    pub version: String,
}

/// Selection failures (only for a forced strategy; otherwise mapov falls back to CPU).
#[derive(Debug, thiserror::Error)]
pub enum SelectError {
    /// The forced strategy does not exist or the device lacks what it needs.
    #[error("strategy '{name}' is not available on this device: {reason}")]
    Unavailable {
        /// Strategy name.
        name: String,
        /// Why.
        reason: String,
    },
    /// The forced strategy could not be built or failed its self-test.
    #[error("strategy '{name}' failed: {reason}")]
    Failed {
        /// Strategy name.
        name: String,
        /// Why.
        reason: String,
    },
}

/// Cache value meaning "no accelerator strategy is usable on this device".
pub const CACHE_NONE: &str = "-";

/// The cached choice for a device key and mapov version, if any (for display, e.g.
/// `--list-devices`): a strategy name or [`CACHE_NONE`].
pub fn cached_choice(cache_file: &Path, device_key: &str, version: &str) -> Option<String> {
    read_cache(cache_file, device_key, version)
}

/// Chooses the accelerator strategy among `options` (normally all for one device).
pub fn select(
    options: Vec<StrategyOption>,
    opts: &SelectOptions,
) -> Result<Selection, SelectError> {
    let mut notes = Vec::new();

    // 1. Filter.
    let mut eligible = Vec::new();
    let mut ineligible = Vec::new();
    for o in options {
        match o.requirements.check(&o.capabilities) {
            Ok(()) => eligible.push(o),
            Err(unmet) => {
                let why = unmet
                    .iter()
                    .map(|u| u.0.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                note(
                    &mut notes,
                    format!("{}: not eligible (needs {why})", o.name),
                );
                ineligible.push((o.name, why));
            }
        }
    }

    // Forced strategy: no cache, no timing, but validation is never skipped.
    if let Some(name) = &opts.forced {
        let Some(o) = eligible.iter().find(|o| &o.name == name) else {
            let reason = ineligible.iter().find(|(n, _)| n == name).map_or_else(
                || "unknown strategy".to_owned(),
                |(_, why)| format!("needs {why}"),
            );
            return Err(SelectError::Unavailable {
                name: name.clone(),
                reason,
            });
        };
        let failed = |reason| SelectError::Failed {
            name: name.clone(),
            reason,
        };
        let mut strategy = (o.build)().map_err(failed)?;
        let summary = (o.validate)(strategy.as_mut()).map_err(failed)?;
        note(
            &mut notes,
            format!("{name}: self-test passed ({summary}); forced"),
        );
        return Ok(Selection {
            strategy: Some(strategy),
            source: SelectionSource::Forced,
            notes,
        });
    }

    if eligible.is_empty() {
        note(
            &mut notes,
            "no accelerator strategy is eligible; running on the CPU".into(),
        );
        return Ok(Selection {
            strategy: None,
            source: SelectionSource::NoneEligible,
            notes,
        });
    }
    let key = device_key(&eligible);

    // 4 (read). Cached choice.
    if let (Some(file), false) = (&opts.cache_file, opts.recalibrate) {
        match read_cache(file, &key, &opts.version).as_deref() {
            Some(CACHE_NONE) => {
                note(
                    &mut notes,
                    format!("cached: no usable accelerator strategy for {key}; running on the CPU"),
                );
                return Ok(Selection {
                    strategy: None,
                    source: SelectionSource::Cached,
                    notes,
                });
            }
            Some(name) => {
                if let Some(o) = eligible.iter().find(|o| o.name == name) {
                    match (o.build)() {
                        Ok(strategy) => {
                            note(&mut notes, format!("cached: {name} for {key}"));
                            return Ok(Selection {
                                strategy: Some(strategy),
                                source: SelectionSource::Cached,
                                notes,
                            });
                        }
                        Err(e) => note(
                            &mut notes,
                            format!("{name}: cannot build ({e}); recalibrating"),
                        ),
                    }
                }
            }
            None => {}
        }
    }

    // 2–3. Validate and time.
    let fixture = timing_fixture();
    let jobs: Vec<ExtensionJob<'_>> = fixture
        .iter()
        .filter_map(|(q, t)| {
            let band = Some(Band {
                diagonal: 16,
                half_width: 24,
            });
            ExtensionJob::new(q.view(), t.view(), AlignMode::Local, band).ok()
        })
        .collect();
    let mut best: Option<(Duration, String, Box<dyn ExtensionStrategy>)> = None;
    for o in &eligible {
        let mut strategy = match (o.build)() {
            Ok(s) => s,
            Err(e) => {
                note(
                    &mut notes,
                    format!("{}: cannot build ({e}); disabled", o.name),
                );
                continue;
            }
        };
        match (o.validate)(strategy.as_mut()) {
            Ok(summary) => note(
                &mut notes,
                format!("{}: self-test passed ({summary})", o.name),
            ),
            Err(e) => {
                tracing::warn!("{}: self-test FAILED, strategy disabled:\n{e}", o.name);
                notes.push(format!("{}: self-test failed; disabled", o.name));
                continue;
            }
        }
        match time(strategy.as_mut(), &jobs) {
            Ok(t) => {
                note(
                    &mut notes,
                    format!(
                        "{}: {} timing jobs in {:.1} ms",
                        o.name,
                        jobs.len(),
                        t.as_secs_f64() * 1e3
                    ),
                );
                if best.as_ref().is_none_or(|(bt, _, _)| t < *bt) {
                    best = Some((t, o.name.clone(), strategy));
                }
            }
            Err(e) => note(
                &mut notes,
                format!("{}: failed during timing ({e}); disabled", o.name),
            ),
        }
    }

    // 4 (write).
    let chosen = best
        .as_ref()
        .map_or(CACHE_NONE, |(_, n, _)| n.as_str())
        .to_owned();
    if let Some(file) = &opts.cache_file {
        if let Err(e) = write_cache(file, &key, &opts.version, &chosen) {
            tracing::warn!("cannot write calibration cache {}: {e}", file.display());
        }
    }
    match best {
        Some((_, name, strategy)) => {
            note(&mut notes, format!("selected {name} for {key}"));
            Ok(Selection {
                strategy: Some(strategy),
                source: SelectionSource::Calibrated,
                notes,
            })
        }
        None => {
            note(
                &mut notes,
                "no accelerator strategy passed; running on the CPU".into(),
            );
            Ok(Selection {
                strategy: None,
                source: SelectionSource::Calibrated,
                notes,
            })
        }
    }
}

/// Records a step of the selection, and logs it.
fn note(notes: &mut Vec<String>, s: String) {
    tracing::info!("{s}");
    notes.push(s);
}

/// The cache key of a set of options: their distinct device keys, in order.
fn device_key(options: &[StrategyOption]) -> String {
    let mut keys: Vec<&str> = options.iter().map(|o| o.device_key.as_str()).collect();
    keys.dedup();
    keys.join("+")
}

/// Best of three runs, so one-off start-up costs (pipeline creation, first-use page
/// faults) do not decide the choice.
fn time(
    strategy: &mut dyn ExtensionStrategy,
    jobs: &[ExtensionJob<'_>],
) -> Result<Duration, String> {
    let mut out = Vec::with_capacity(jobs.len());
    let mut best = Duration::MAX;
    for _ in 0..3 {
        out.clear();
        let start = Instant::now();
        strategy
            .extend_batch(jobs, &mut out)
            .map_err(|e| e.to_string())?;
        best = best.min(start.elapsed());
    }
    Ok(best)
}

/// Short-read-like timing batch: 2,048 reads of 150 bp against 182 bp windows with a
/// few differences. Deterministic (SplitMix64), built in, no data files.
fn timing_fixture() -> Vec<(PackedSeq, PackedSeq)> {
    let mut state: u64 = 0x6d61_706f_7674_696d; // "mapovtim"
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    (0..2048)
        .filter_map(|_| {
            let window: Vec<u8> = (0..182).map(|_| (next() % 4) as u8).collect();
            let mut read = window[16..166].to_vec();
            for _ in 0..3 {
                let p = (next() % 150) as usize;
                read[p] = (next() % 4) as u8;
            }
            Some((
                PackedSeq::from_codes(&read).ok()?,
                PackedSeq::from_codes(&window).ok()?,
            ))
        })
        .collect()
}

/// Reads the cached choice for `key` and `version`. Format: one `key<TAB>version<TAB>
/// choice` line per device; unreadable files and malformed lines are ignored.
fn read_cache(file: &Path, key: &str, version: &str) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    text.lines().find_map(|line| {
        let mut f = line.split('\t');
        match (f.next(), f.next(), f.next(), f.next()) {
            (Some(k), Some(v), Some(choice), None) if k == key && v == version => {
                Some(choice.to_owned())
            }
            _ => None,
        }
    })
}

/// Replaces the entry for `key` (any version) and writes the file atomically.
fn write_cache(file: &Path, key: &str, version: &str, choice: &str) -> std::io::Result<()> {
    let old = std::fs::read_to_string(file).unwrap_or_default();
    let mut text: String = old
        .lines()
        .filter(|l| l.split('\t').next() != Some(key) && !l.trim().is_empty())
        .map(|l| format!("{l}\n"))
        .collect();
    text.push_str(&format!("{key}\t{version}\t{choice}\n"));
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = file.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mapov_core::{
        CpuCapabilities, DeviceKind, ExtensionOutcome, GpuCapabilities, StrategyError,
    };
    use std::cell::Cell;
    use std::rc::Rc;

    /// A strategy returning nothing useful; selection never inspects results itself.
    struct Dummy(&'static str);
    impl ExtensionStrategy for Dummy {
        fn name(&self) -> &str {
            self.0
        }
        fn extend_batch(
            &mut self,
            jobs: &[ExtensionJob<'_>],
            out: &mut Vec<ExtensionOutcome>,
        ) -> Result<(), StrategyError> {
            out.extend(jobs.iter().map(|_| ExtensionOutcome::Saturated));
            Ok(())
        }
    }

    fn gpu_caps() -> DeviceCapabilities {
        DeviceCapabilities::Gpu(
            DeviceKind::IntegratedGpu,
            GpuCapabilities {
                max_workgroup_invocations: 256,
                ..Default::default()
            },
        )
    }

    fn reqs(int16: bool) -> Requirements {
        Requirements::Gpu {
            subgroup_size: None,
            subgroup_arithmetic: false,
            int16,
            int8: false,
            min_workgroup_invocations: 64,
            min_shared_memory: 0,
        }
    }

    /// An option whose self-test passes or fails; counts validations.
    fn option(
        name: &'static str,
        int16: bool,
        passes: bool,
        validations: Rc<Cell<u32>>,
    ) -> StrategyOption {
        StrategyOption {
            name: name.into(),
            device_key: "test:dev".into(),
            capabilities: gpu_caps(),
            requirements: reqs(int16),
            build: Box::new(move || Ok(Box::new(Dummy(name)) as Box<dyn ExtensionStrategy>)),
            validate: Box::new(move |_| {
                validations.set(validations.get() + 1);
                if passes {
                    Ok("ok".into())
                } else {
                    Err("mismatch".into())
                }
            }),
        }
    }

    fn cache_file(name: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("mapov-select-{}-{name}.tsv", std::process::id()));
        let _ = std::fs::remove_file(&p);
        p
    }

    #[test]
    fn filters_validates_and_caches() {
        let file = cache_file("cache");
        let opts = SelectOptions {
            cache_file: Some(file.clone()),
            version: "1.0".into(),
            ..Default::default()
        };
        let v = Rc::new(Cell::new(0));
        let options = || {
            vec![
                option("needs-int16", true, true, v.clone()),
                option("broken", false, false, v.clone()),
                option("good", false, true, v.clone()),
            ]
        };
        let s = select(options(), &opts).unwrap();
        assert_eq!(s.source, SelectionSource::Calibrated);
        assert_eq!(s.strategy.unwrap().name(), "good");
        assert_eq!(v.get(), 2, "ineligible strategy never validated");

        // Second run: from the cache, no validation.
        let s = select(options(), &opts).unwrap();
        assert_eq!(s.source, SelectionSource::Cached);
        assert_eq!(s.strategy.unwrap().name(), "good");
        assert_eq!(v.get(), 2);

        // Another mapov version or --recalibrate: calibrate again.
        let newer = SelectOptions {
            version: "1.1".into(),
            ..opts.clone()
        };
        assert_eq!(
            select(options(), &newer).unwrap().source,
            SelectionSource::Calibrated
        );
        let again = SelectOptions {
            recalibrate: true,
            ..opts.clone()
        };
        assert_eq!(
            select(options(), &again).unwrap().source,
            SelectionSource::Calibrated
        );
        let text = std::fs::read_to_string(&file).unwrap();
        assert_eq!(text.lines().count(), 1, "one entry per device: {text}");
        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn all_failing_means_cpu_and_is_cached() {
        let file = cache_file("none");
        let opts = SelectOptions {
            cache_file: Some(file.clone()),
            version: "1.0".into(),
            ..Default::default()
        };
        let v = Rc::new(Cell::new(0));
        let s = select(vec![option("broken", false, false, v.clone())], &opts).unwrap();
        assert!(s.strategy.is_none());
        let s = select(vec![option("broken", false, false, v.clone())], &opts).unwrap();
        assert!(s.strategy.is_none());
        assert_eq!(s.source, SelectionSource::Cached);
        assert_eq!(v.get(), 1);
        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn forced_strategy_is_validated_and_errors_are_explicit() {
        let v = Rc::new(Cell::new(0));
        let forced = |name: &str| SelectOptions {
            forced: Some(name.into()),
            ..Default::default()
        };
        let s = select(
            vec![option("good", false, true, v.clone())],
            &forced("good"),
        )
        .unwrap();
        assert_eq!(s.source, SelectionSource::Forced);
        assert_eq!(v.get(), 1);
        assert!(matches!(
            select(
                vec![option("broken", false, false, v.clone())],
                &forced("broken")
            ),
            Err(SelectError::Failed { .. })
        ));
        assert!(matches!(
            select(vec![option("x", true, true, v.clone())], &forced("x")),
            Err(SelectError::Unavailable { reason, .. }) if reason.contains("16-bit")
        ));
        assert!(matches!(
            select(Vec::new(), &forced("nope")),
            Err(SelectError::Unavailable { reason, .. }) if reason == "unknown strategy"
        ));
    }

    #[test]
    fn cpu_device_options_are_never_eligible_for_gpu_strategies() {
        let v = Rc::new(Cell::new(0));
        let mut o = option("good", false, true, v.clone());
        o.capabilities = DeviceCapabilities::Cpu(CpuCapabilities::default());
        let s = select(vec![o], &SelectOptions::default()).unwrap();
        assert_eq!(s.source, SelectionSource::NoneEligible);
        assert!(s.strategy.is_none());
    }
}
