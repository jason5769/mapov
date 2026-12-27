//! GPU backend abstraction, Vulkan backend and GPU alignment strategies for mapov.
//!
//! See `AGENTS.md` §4.1 for this crate's responsibility and allowed dependencies.

// The only crate where `unsafe` is permitted (AGENTS.md §2.3). Every unsafe block must
// carry a `// SAFETY:` comment; enforced by `clippy::undocumented_unsafe_blocks`.

pub mod shaders;
