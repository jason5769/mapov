//! Streaming FASTA/FASTQ reader (plain or gzip-compressed).
//!
//! Records are produced one at a time, so memory is bounded by the largest single record,
//! never by file size (`AGENTS.md` §2.2). FASTA sequence lines are fed to the 2-bit packer
//! in buffer-sized chunks, so even a single-line chromosome is never held as text.
//!
//! Every malformed-input error names the source, the line and the record (`AGENTS.md`
//! §5: no panics on malformed input).

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use flate2::bufread::MultiGzDecoder;
use mapov_core::types::MAX_PHRED;
use mapov_core::{Contig, PackedSeqBuilder, Read, SeqError};

/// Longest read name SAM allows (`QNAME`).
pub const MAX_NAME_LEN: usize = 254;

const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

/// What exactly is wrong with a malformed record.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FormatError {
    /// A record does not start with `>` or `@`.
    #[error("expected a record header starting with '>' or '@', found {0:?}")]
    BadHeader(String),
    /// The header has no name.
    #[error("record header has no name")]
    EmptyName,
    /// The name exceeds [`MAX_NAME_LEN`].
    #[error("name longer than {MAX_NAME_LEN} characters")]
    NameTooLong,
    /// The name is not printable ASCII (SAM `QNAME`/`RNAME` rule).
    #[error("name contains a character that is not printable ASCII")]
    NameNotAscii,
    /// An invalid sequence character.
    #[error("{0}")]
    Sequence(SeqError),
    /// The FASTQ separator line does not start with `+`.
    #[error("expected the '+' separator line, found {0:?}")]
    MissingPlus(String),
    /// The input ends inside a record.
    #[error("input ends inside the record (truncated file?)")]
    Truncated,
    /// The quality line length differs from the sequence length.
    #[error("{qual} quality values for {seq} bases")]
    QualityLength {
        /// Sequence length.
        seq: usize,
        /// Quality line length.
        qual: usize,
    },
    /// A quality character outside `!`..=`~`.
    #[error("invalid quality character {0:?}")]
    QualityChar(char),
    /// FASTA and FASTQ records in one input.
    #[error("FASTA and FASTQ records mixed in one input")]
    MixedFormat,
    /// A reference given as FASTQ.
    #[error("a reference must be FASTA, not FASTQ")]
    ReferenceNotFasta,
    /// Two contigs share a name.
    #[error("duplicate contig name")]
    DuplicateName,
    /// A contig without bases (SAM requires `@SQ LN >= 1`).
    #[error("contig has no bases")]
    EmptyContig,
}

/// Errors reading sequence input.
#[derive(Debug, thiserror::Error)]
pub enum InputError {
    /// The input could not be opened.
    #[error("{input}: cannot open: {error}")]
    Open {
        /// Source label (usually the path).
        input: String,
        /// Cause.
        #[source]
        error: io::Error,
    },
    /// Reading or decompressing failed.
    #[error("{input}, line {line}: read failed (corrupt or truncated compressed input?): {error}")]
    Io {
        /// Source label.
        input: String,
        /// Line being read (1-based).
        line: u64,
        /// Cause.
        #[source]
        error: io::Error,
    },
    /// A malformed record.
    #[error("{input}, line {line}, record {record}{}: {kind}", name.as_ref().map(|n| format!(" ('{n}')")).unwrap_or_default())]
    Format {
        /// Source label.
        input: String,
        /// Offending line (1-based).
        line: u64,
        /// Record number (1-based).
        record: u64,
        /// Record name, once known.
        name: Option<String>,
        /// What is wrong.
        kind: FormatError,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Fasta,
    Fastq,
}

/// A raw parsed record (shared by reads and contigs).
struct Record {
    name: String,
    seq: mapov_core::PackedSeq,
    qual: Option<Vec<u8>>,
}

/// Streaming reader of FASTA or FASTQ records; the format is detected from the first
/// record. Use it as an iterator of [`Read`]s; iteration stops after the first error.
pub struct SeqReader<R> {
    inner: R,
    input: String,
    /// Lines fully consumed so far.
    line_no: u64,
    /// Records started so far.
    record_no: u64,
    format: Option<Format>,
    buf: Vec<u8>,
    failed: bool,
}

/// Opens a file, transparently decompressing gzip (detected by magic bytes, not by
/// extension; multi-member, so BGZF works too).
pub fn open_input(path: &Path) -> Result<Box<dyn BufRead + Send>, InputError> {
    let label = path.display().to_string();
    let open_err = |error| InputError::Open {
        input: label.clone(),
        error,
    };
    let mut file = BufReader::new(File::open(path).map_err(open_err)?);
    let is_gzip = file.fill_buf().map_err(open_err)?.starts_with(&GZIP_MAGIC);
    Ok(if is_gzip {
        Box::new(BufReader::new(MultiGzDecoder::new(file)))
    } else {
        Box::new(file)
    })
}

impl SeqReader<Box<dyn BufRead + Send>> {
    /// Opens a FASTA/FASTQ file (optionally gzip-compressed).
    pub fn open(path: &Path) -> Result<Self, InputError> {
        Ok(Self::new(open_input(path)?, path.display().to_string()))
    }
}

impl<R: BufRead> SeqReader<R> {
    /// Wraps a buffered reader; `input` labels error messages (e.g. the path).
    pub fn new(inner: R, input: impl Into<String>) -> Self {
        Self {
            inner,
            input: input.into(),
            line_no: 0,
            record_no: 0,
            format: None,
            buf: Vec::new(),
            failed: false,
        }
    }

    /// Reads the next record as a [`Read`]; `Ok(None)` at end of input.
    pub fn next_read(&mut self) -> Result<Option<Read>, InputError> {
        let Some(rec) = self.next_record()? else {
            return Ok(None);
        };
        // The parser has already checked quality length and range, so this cannot fail;
        // map the error anyway rather than unwrap.
        Read::new(rec.name, rec.seq, rec.qual)
            .map(Some)
            .map_err(|e| {
                self.format_err(
                    None,
                    FormatError::BadHeader(format!("inconsistent record: {e}")),
                )
            })
    }

    fn io_err(&self, error: io::Error) -> InputError {
        InputError::Io {
            input: self.input.clone(),
            line: self.line_no + 1,
            error,
        }
    }

    fn format_err(&self, name: Option<&str>, kind: FormatError) -> InputError {
        InputError::Format {
            input: self.input.clone(),
            line: self.line_no.max(1),
            record: self.record_no,
            name: name.map(str::to_owned),
            kind,
        }
    }

    /// Reads one line into `self.buf` without the line terminator. Returns `None` at
    /// end of input and `Some(had_newline)` otherwise.
    fn read_line(&mut self) -> Result<Option<bool>, InputError> {
        self.buf.clear();
        let n = self
            .inner
            .read_until(b'\n', &mut self.buf)
            .map_err(|e| self.io_err(e))?;
        if n == 0 {
            return Ok(None);
        }
        self.line_no += 1;
        let had_newline = self.buf.last() == Some(&b'\n');
        if had_newline {
            self.buf.pop();
        }
        if self.buf.last() == Some(&b'\r') {
            self.buf.pop();
        }
        Ok(Some(had_newline))
    }

    /// Peeks the first byte of the next line, skipping blank lines.
    fn peek_line_start(&mut self) -> Result<Option<u8>, InputError> {
        loop {
            let first = match self.inner.fill_buf() {
                Ok(b) => b.first().copied(),
                Err(e) => return Err(self.io_err(e)),
            };
            match first {
                Some(b'\n') => {
                    self.inner.consume(1);
                    self.line_no += 1;
                }
                Some(b'\r') => {
                    // Blank CRLF line or stray CR: consume the line as blank.
                    self.read_line()?;
                }
                other => return Ok(other),
            }
        }
    }

    fn parse_name(&self, header: &[u8]) -> Result<String, InputError> {
        let word = header[1..]
            .split(|b| b.is_ascii_whitespace())
            .next()
            .unwrap_or_default();
        if word.is_empty() {
            return Err(self.format_err(None, FormatError::EmptyName));
        }
        if !word.iter().all(|b| b.is_ascii_graphic()) {
            return Err(self.format_err(None, FormatError::NameNotAscii));
        }
        // All bytes are ASCII, so this conversion is lossless.
        let name = String::from_utf8_lossy(word).into_owned();
        if name.len() > MAX_NAME_LEN {
            return Err(self.format_err(Some(&name), FormatError::NameTooLong));
        }
        Ok(name)
    }

    fn next_record(&mut self) -> Result<Option<Record>, InputError> {
        if self.failed {
            return Ok(None);
        }
        let result = self.parse_record();
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn parse_record(&mut self) -> Result<Option<Record>, InputError> {
        let Some(first) = self.peek_line_start()? else {
            return Ok(None);
        };
        self.record_no += 1;
        let format = match first {
            b'>' => Format::Fasta,
            b'@' => Format::Fastq,
            _ => {
                self.read_line()?;
                let shown = String::from_utf8_lossy(&self.buf)
                    .chars()
                    .take(40)
                    .collect();
                return Err(self.format_err(None, FormatError::BadHeader(shown)));
            }
        };
        if *self.format.get_or_insert(format) != format {
            self.read_line()?;
            return Err(self.format_err(None, FormatError::MixedFormat));
        }
        self.read_line()?;
        let name = self.parse_name(&self.buf)?;
        match format {
            Format::Fasta => self.parse_fasta_body(name),
            Format::Fastq => self.parse_fastq_body(name),
        }
        .map(Some)
    }

    fn parse_fasta_body(&mut self, name: String) -> Result<Record, InputError> {
        let mut seq = PackedSeqBuilder::new();
        loop {
            match self.peek_line_start()? {
                None | Some(b'>') => break,
                Some(_) => {}
            }
            // Stream one sequence line chunk by chunk into the packer.
            loop {
                let chunk = match self.inner.fill_buf() {
                    Ok(c) => c,
                    Err(e) => return Err(self.io_err(e)),
                };
                if chunk.is_empty() {
                    self.line_no += 1;
                    break;
                }
                let (part, consumed, line_done) = match chunk.iter().position(|&b| b == b'\n') {
                    Some(nl) => (&chunk[..nl], nl + 1, true),
                    None => (chunk, chunk.len(), false),
                };
                let part = part.strip_suffix(b"\r").unwrap_or(part);
                let pushed = seq.push_ascii(part);
                self.inner.consume(consumed);
                if let Err(e) = pushed {
                    self.line_no += 1;
                    return Err(self.format_err(Some(&name), FormatError::Sequence(e)));
                }
                if line_done {
                    self.line_no += 1;
                    break;
                }
            }
        }
        Ok(Record {
            name,
            seq: seq.finish(),
            qual: None,
        })
    }

    fn parse_fastq_body(&mut self, name: String) -> Result<Record, InputError> {
        let truncated = |r: &Self| r.format_err(Some(&name), FormatError::Truncated);

        if self.read_line()?.is_none() {
            return Err(truncated(self));
        }
        let mut seq = PackedSeqBuilder::with_capacity(self.buf.len());
        seq.push_ascii(&self.buf)
            .map_err(|e| self.format_err(Some(&name), FormatError::Sequence(e)))?;
        let seq = seq.finish();

        if self.read_line()?.is_none() {
            return Err(truncated(self));
        }
        if self.buf.first() != Some(&b'+') {
            let shown = String::from_utf8_lossy(&self.buf)
                .chars()
                .take(40)
                .collect();
            return Err(self.format_err(Some(&name), FormatError::MissingPlus(shown)));
        }

        let had_newline = match self.read_line()? {
            // An empty record may legitimately end the file without a quality line.
            None if seq.is_empty() => false,
            None => return Err(truncated(self)),
            Some(nl) => nl,
        };
        if self.buf.len() != seq.len() {
            return Err(if !had_newline && self.buf.len() < seq.len() {
                truncated(self)
            } else {
                self.format_err(
                    Some(&name),
                    FormatError::QualityLength {
                        seq: seq.len(),
                        qual: self.buf.len(),
                    },
                )
            });
        }
        let mut qual = Vec::with_capacity(self.buf.len());
        for &c in &self.buf {
            let q = c.wrapping_sub(b'!');
            if q > MAX_PHRED {
                return Err(self.format_err(Some(&name), FormatError::QualityChar(c as char)));
            }
            qual.push(q);
        }
        Ok(Record {
            name,
            seq,
            qual: Some(qual),
        })
    }

    /// Reads all remaining records as reference contigs.
    ///
    /// The reference must be FASTA with unique, non-empty contigs. Contigs are stored
    /// 2-bit packed, so memory is about a quarter of the reference size.
    pub fn read_contigs(&mut self) -> Result<Vec<Contig>, InputError> {
        let mut contigs: Vec<Contig> = Vec::new();
        let mut names = std::collections::HashSet::new();
        while let Some(rec) = self.next_record()? {
            if rec.qual.is_some() {
                return Err(self.format_err(Some(&rec.name), FormatError::ReferenceNotFasta));
            }
            if rec.seq.is_empty() {
                return Err(self.format_err(Some(&rec.name), FormatError::EmptyContig));
            }
            if !names.insert(rec.name.clone()) {
                return Err(self.format_err(Some(&rec.name), FormatError::DuplicateName));
            }
            contigs.push(Contig {
                name: rec.name,
                seq: rec.seq,
            });
        }
        Ok(contigs)
    }
}

impl<R: BufRead> Iterator for SeqReader<R> {
    type Item = Result<Read, InputError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_read().transpose()
    }
}

/// Reads a reference FASTA file (optionally gzip-compressed).
pub fn read_reference(path: &Path) -> Result<Vec<Contig>, InputError> {
    SeqReader::open(path)?.read_contigs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reader(text: &str) -> SeqReader<&[u8]> {
        SeqReader::new(text.as_bytes(), "test")
    }

    fn format_kind(err: InputError) -> (u64, u64, FormatError) {
        match err {
            InputError::Format {
                line, record, kind, ..
            } => (line, record, kind),
            other => panic!("expected format error, got {other}"),
        }
    }

    #[test]
    fn parses_fastq_with_crlf_blank_lines_and_empty_record() {
        let text = "@r1 desc\r\nACGN\r\n+\r\nII#!\r\n\r\n@empty\n\n+\n\n@r3\nac\n+r3\n~~";
        let reads: Vec<Read> = reader(text).collect::<Result<_, _>>().unwrap();
        assert_eq!(reads.len(), 3);
        assert_eq!(reads[0].name(), "r1");
        assert_eq!(reads[0].seq().to_ascii(), b"ACGN");
        assert_eq!(reads[0].qual(), Some(&[40, 40, 2, 0][..]));
        assert!(reads[1].is_empty());
        assert_eq!(reads[2].seq().to_ascii(), b"AC");
        assert_eq!(reads[2].qual(), Some(&[93, 93][..]));
    }

    #[test]
    fn parses_multiline_fasta() {
        let text = ">c1 first\nACGT\nNNac\n\n>c2\nGG\n>c3\n";
        let mut r = reader(text);
        let a = r.next_read().unwrap().unwrap();
        assert_eq!((a.name(), a.seq().to_ascii()), ("c1", b"ACGTNNAC".to_vec()));
        assert_eq!(a.qual(), None);
        assert_eq!(r.next_read().unwrap().unwrap().seq().to_ascii(), b"GG");
        assert!(r.next_read().unwrap().unwrap().is_empty());
        assert!(r.next_read().unwrap().is_none());
    }

    #[test]
    fn fasta_lines_larger_than_the_buffer_are_streamed() {
        let seq = "ACGT".repeat(10_000);
        let text = format!(">big\n{seq}\n>x\nA");
        let r = SeqReader::new(BufReader::with_capacity(16, text.as_bytes()), "t");
        let reads: Vec<Read> = r.collect::<Result<_, _>>().unwrap();
        assert_eq!(reads[0].seq().to_ascii(), seq.as_bytes());
        assert_eq!(reads[1].seq().to_ascii(), b"A");
    }

    #[test]
    fn errors_name_line_and_record() {
        let (line, record, kind) = format_kind(
            reader("@a\nAC\n+\nII\n@b\nAX\n+\nII\n")
                .nth(1)
                .unwrap()
                .unwrap_err(),
        );
        assert_eq!((line, record), (6, 2));
        assert_eq!(
            kind,
            FormatError::Sequence(SeqError::InvalidByte { pos: 1, byte: b'X' })
        );

        let (line, _, kind) = format_kind(reader(">a\nAC\nA-\n").next().unwrap().unwrap_err());
        assert_eq!(line, 3);
        assert!(matches!(
            kind,
            FormatError::Sequence(SeqError::InvalidByte { pos: 3, .. })
        ));

        let cases: [(&str, FormatError); 7] = [
            ("@a\nACGT\n+\nIII", FormatError::Truncated),
            (
                "@a\nACGT\n+\nIII\n",
                FormatError::QualityLength { seq: 4, qual: 3 },
            ),
            ("@a\nACGT\n-\nIIII\n", FormatError::MissingPlus("-".into())),
            ("@a\nACGT\n", FormatError::Truncated),
            ("@ x\nA\n+\nI\n", FormatError::EmptyName),
            ("@a\nA\n+\n \n", FormatError::QualityChar(' ')),
            ("ACGT\n", FormatError::BadHeader("ACGT".into())),
        ];
        for (text, expected) in cases {
            let (_, _, kind) = format_kind(reader(text).next().unwrap().unwrap_err());
            assert_eq!(kind, expected, "input {text:?}");
        }
        let (_, _, kind) = format_kind(reader("@b\nA\n+\nI\n>a\nA\n").nth(1).unwrap().unwrap_err());
        assert_eq!(kind, FormatError::MixedFormat);
    }

    #[test]
    fn iteration_stops_after_error() {
        let mut r = reader("@a\nAX\n+\nII\n@b\nAC\n+\nII\n");
        assert!(r.next().unwrap().is_err());
        assert!(r.next().is_none());
    }

    #[test]
    fn reference_rules() {
        let contigs = reader(">c1\nAC\n>c2\nGT\n").read_contigs().unwrap();
        assert_eq!(contigs.len(), 2);
        let kind = |t: &str| format_kind(reader(t).read_contigs().unwrap_err()).2;
        assert_eq!(kind(">c1\nAC\n>c1\nGT\n"), FormatError::DuplicateName);
        assert_eq!(kind(">c1\n>c2\nGT\n"), FormatError::EmptyContig);
        assert_eq!(kind("@r\nA\n+\nI\n"), FormatError::ReferenceNotFasta);
    }
}
