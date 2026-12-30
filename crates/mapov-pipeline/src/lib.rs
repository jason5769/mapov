//! Pipeline stages, bounded channels, scheduler and device selection for mapov.
//!
//! See `AGENTS.md` §4.1 for this crate's responsibility and allowed dependencies: it
//! works only with the traits of `mapov-core`; concrete strategies, traceback and
//! writers are injected by `mapov-cli` (DIP).
//!
//! * [`mapping`]: the reader → workers → ordered writer pipeline (§4.2).
//! * [`select`]: device and strategy selection — filter, validate, time, cache (§4.4).

#![forbid(unsafe_code)]

pub mod mapping;
pub mod select;

pub use mapping::{
    Engines, MapqFn, PipelineConfig, PipelineError, PipelineStats, StrategyFactory,
    TracebackFactory, run,
};
