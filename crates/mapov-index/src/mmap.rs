//! The only `unsafe` code in `mapov-index` (`AGENTS.md` §2.3, decision 2026-12-27):
//! memory-mapping an index file read-only.
//!
//! Mapping keeps index memory out of the heap (`AGENTS.md` §2.2): the OS pages in only
//! what lookups touch and can drop clean pages under pressure, which matters on tablets.

#![allow(unsafe_code)]

use std::fs::File;

use memmap2::Mmap;

/// A read-only mapping of a whole file.
pub(crate) struct MappedFile {
    map: Mmap,
}

impl MappedFile {
    /// Maps `file` read-only.
    pub(crate) fn map(file: &File) -> std::io::Result<Self> {
        // SAFETY: `Mmap::map` is unsafe because the mapped bytes change if another process
        // writes to or truncates the file while it is mapped, which Rust's aliasing rules
        // cannot express. mapov relies on these invariants instead:
        // * mapov never writes an index in place: `ReferenceIndex::write` writes a
        //   temporary file and renames it over the target, so a mapped file is never
        //   modified by mapov itself (on Windows the rename even fails while it is mapped);
        // * index files are build artefacts the user does not edit concurrently, as is
        //   the convention for every mmap-based genomics index (BWA, minimap2, Bowtie2);
        // * the mapping is read-only, so mapov cannot create aliasing writes.
        // All data read from the mapping is treated as untrusted and bounds-checked, so a
        // corrupt (as opposed to concurrently modified) file yields an error, never UB.
        let map = unsafe { Mmap::map(file)? };
        Ok(Self { map })
    }

    /// The mapped bytes.
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.map
    }
}
