//! `mapov` command-line entry point.
//!
//! This is the composition root (AGENTS.md §3, DIP): the only place where concrete
//! strategies, backends and I/O types are chosen and wired together.

#![forbid(unsafe_code)]
// The CLI is the one place allowed to write to the terminal directly.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::process::ExitCode;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("--version" | "-V") => {
            println!("mapov {VERSION}");
            ExitCode::SUCCESS
        }
        _ => {
            // No subcommands exist yet (PROGRESS.md task 1.16). Fail explicitly rather than
            // pretending to work (AGENTS.md §5: no silent placeholder logic).
            eprintln!("mapov {VERSION}: no commands are implemented yet (see PROGRESS.md).");
            ExitCode::FAILURE
        }
    }
}
