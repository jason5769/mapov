//! FASTA/FASTQ reading and SAM/BAM/CRAM writing for mapov.

#![forbid(unsafe_code)]

pub mod sam_writer;
pub mod seq_reader;

pub use sam_writer::{OutputError, ProgramInfo, SamWriter};
pub use seq_reader::{FormatError, InputError, SeqReader, open_input, read_reference};
