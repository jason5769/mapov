//! Minimizer-based, memory-mappable reference index for mapov.
//!
//! See `AGENTS.md` §4.1 for this crate's responsibility and allowed dependencies.
//!
//! One index file holds everything mapping needs: contig names and lengths, the 2-bit
//! packed reference with its ambiguity runs, and a sorted minimizer table. It is opened
//! with [`ReferenceIndex::open`], which memory-maps it (`AGENTS.md` §2.2), so heap use
//! does not grow with the reference size apart from small per-contig metadata.
//!
//! # File format (version 1)
//!
//! The file is a sequence of little-endian `u64` words, so every section is 8-byte
//! aligned and can be used in place from the mapping.
//!
//! | Section | Words | Contents |
//! | :--- | :--- | :--- |
//! | header | 12 | magic `MAPOVIDX`, version, k, w, contig count, name bytes, sequence words, run count, key count, position count, total words, reserved (0) |
//! | contigs | 6 per contig | length, first sequence word, first run, run count, name offset, name length |
//! | names | ⌈bytes / 8⌉ | UTF-8 names, concatenated, zero padded |
//! | sequence | per header | each contig's packed words ([`mapov_core::PackedSeq`] layout), starting on a word |
//! | runs | 2 per run | ambiguity runs `[start, end)`, relative to their contig |
//! | keys | 1 per key | distinct minimizer hashes, strictly increasing |
//! | offsets | keys + 1 | `positions[offsets[i]..offsets[i+1]]` belong to `keys[i]` |
//! | positions | 1 per entry | `contig << 40 \| pos << 1 \| reverse`, sorted per key |
//!
//! Building is deterministic: the same reference and parameters give a byte-identical
//! file on every platform (`AGENTS.md` §2.1).

// Unsafe is denied except in the reviewed mmap module (AGENTS.md §2.3).
#![deny(unsafe_code)]

pub mod minimizer;
mod mmap;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

use mapov_core::{AmbigRun, Contig, ContigId, PackedSeqView};

pub use minimizer::{Minimizer, MinimizerParams, MinimizerScratch, ParamError, minimizers};

/// First word of every index file: `b"MAPOVIDX"` little-endian.
pub const MAGIC: u64 = u64::from_le_bytes(*b"MAPOVIDX");
/// Current file format version.
pub const FORMAT_VERSION: u64 = 1;
/// Most contigs an index can hold (24-bit contig field in position entries).
pub const MAX_CONTIGS: usize = 1 << 24;
/// Longest contig an index can hold (39-bit position field in position entries).
pub const MAX_CONTIG_LEN: u64 = 1 << 39;

const HEADER_WORDS: usize = 12;
const CONTIG_WORDS: usize = 6;

/// Errors building, reading or using an index.
#[derive(Debug, thiserror::Error)]
pub enum IndexError {
    /// Reading or writing the file failed.
    #[error("{}: {source}", path.display())]
    Io {
        /// The file.
        path: PathBuf,
        /// The cause.
        #[source]
        source: std::io::Error,
    },
    /// The file does not start with the mapov index magic.
    #[error("not a mapov index file (wrong magic number)")]
    NotAnIndex,
    /// The file was written by an incompatible mapov version.
    #[error(
        "unsupported index format version {0} (this mapov reads version {FORMAT_VERSION}); rebuild the index"
    )]
    UnsupportedVersion(u64),
    /// The file is truncated or internally inconsistent.
    #[error("corrupt index: {0}")]
    Corrupt(&'static str),
    /// Invalid minimizer parameters.
    #[error(transparent)]
    Params(#[from] ParamError),
    /// The reference cannot be indexed.
    #[error("cannot index reference: {0}")]
    InvalidReference(String),
}

/// Where the index words live.
enum Storage {
    /// Built in memory or read with [`ReferenceIndex::read`].
    Heap(Vec<u64>),
    /// Memory-mapped file.
    Mapped(mmap::MappedFile),
}

impl Storage {
    fn words(&self) -> &[u64] {
        match self {
            Storage::Heap(v) => v,
            // Alignment and length were checked when the mapping was accepted, so the
            // cast cannot fail; the empty fallback only avoids a panic path.
            Storage::Mapped(m) => bytemuck::try_cast_slice(m.bytes()).unwrap_or(&[]),
        }
    }
}

/// Word ranges of the sections.
#[derive(Clone, Debug)]
struct Layout {
    contigs: Range<usize>,
    names: Range<usize>,
    seq: Range<usize>,
    runs: Range<usize>,
    keys: Range<usize>,
    offsets: Range<usize>,
    positions: Range<usize>,
}

impl Layout {
    /// Section ranges from the header counts; `None` on arithmetic overflow.
    fn new(
        contigs: usize,
        name_bytes: usize,
        seq: usize,
        runs: usize,
        keys: usize,
        positions: usize,
    ) -> Option<Self> {
        let mut at = HEADER_WORDS;
        let mut take = |n: usize| -> Option<Range<usize>> {
            let start = at;
            at = at.checked_add(n)?;
            Some(start..at)
        };
        Some(Self {
            contigs: take(contigs.checked_mul(CONTIG_WORDS)?)?,
            names: take(name_bytes.div_ceil(8))?,
            seq: take(seq)?,
            runs: take(runs.checked_mul(2)?)?,
            keys: take(keys)?,
            offsets: take(keys.checked_add(1)?)?,
            positions: take(positions)?,
        })
    }

    fn total(&self) -> usize {
        self.positions.end
    }
}

/// Per-contig metadata, parsed once at open.
#[derive(Clone, Debug)]
struct ContigMeta {
    name: String,
    len: u64,
    /// Absolute word range in the file.
    words: Range<usize>,
    /// Range in `ReferenceIndex::runs`.
    runs: Range<usize>,
}

/// One occurrence of a minimizer in the reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Hit {
    /// Contig.
    pub contig: ContigId,
    /// k-mer start on the contig's forward strand (0-based).
    pub pos: u64,
    /// Whether the canonical k-mer is the reverse complement of the forward string.
    pub reverse: bool,
}

/// The reference index (see the crate docs for the file format).
pub struct ReferenceIndex {
    storage: Storage,
    params: MinimizerParams,
    contigs: Vec<ContigMeta>,
    runs: Vec<AmbigRun>,
    layout: Layout,
}

impl std::fmt::Debug for ReferenceIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReferenceIndex")
            .field("params", &self.params)
            .field("contigs", &self.contigs.len())
            .field("mapped", &self.is_memory_mapped())
            .finish_non_exhaustive()
    }
}

fn entry(contig: usize, pos: u64, reverse: bool) -> u64 {
    ((contig as u64) << 40) | (pos << 1) | u64::from(reverse)
}

fn to_usize(v: u64) -> Result<usize, IndexError> {
    usize::try_from(v).map_err(|_| IndexError::Corrupt("count does not fit in memory"))
}

impl ReferenceIndex {
    /// Builds an index in memory. Contigs keep their order; their ids are their indices.
    ///
    /// Heap use during the build is about 16 bytes per minimizer occurrence (roughly
    /// 3 bytes per reference base with the default parameters).
    pub fn build(contigs: &[Contig], params: MinimizerParams) -> Result<Self, IndexError> {
        let bad = |m: String| Err(IndexError::InvalidReference(m));
        if contigs.is_empty() {
            return bad("no contigs".into());
        }
        if contigs.len() > MAX_CONTIGS {
            return bad(format!("more than {MAX_CONTIGS} contigs"));
        }
        let mut seen = std::collections::HashSet::new();
        for c in contigs {
            if c.name.is_empty() {
                return bad("contig with an empty name".into());
            }
            if !seen.insert(c.name.as_str()) {
                return bad(format!("duplicate contig name '{}'", c.name));
            }
            if c.is_empty() || c.len() as u64 >= MAX_CONTIG_LEN {
                return bad(format!(
                    "contig '{}' has length {} (must be 1..{MAX_CONTIG_LEN})",
                    c.name,
                    c.len()
                ));
            }
        }

        let mut table = Vec::with_capacity(contigs.len() * CONTIG_WORDS);
        let mut names = Vec::new();
        let mut seq = Vec::new();
        let mut runs = Vec::new();
        let mut pairs: Vec<(u64, u64)> = Vec::new();
        let mut scratch = MinimizerScratch::default();
        let mut mins = Vec::new();
        for (id, c) in contigs.iter().enumerate() {
            let c_runs = c.seq.mask().runs();
            table.extend_from_slice(&[
                c.len() as u64,
                seq.len() as u64,
                (runs.len() / 2) as u64,
                c_runs.len() as u64,
                names.len() as u64,
                c.name.len() as u64,
            ]);
            names.extend_from_slice(c.name.as_bytes());
            seq.extend_from_slice(c.seq.words());
            for r in c_runs {
                runs.extend_from_slice(&[r.start, r.end]);
            }
            mins.clear();
            minimizers(c.seq.view(), params, &mut scratch, &mut mins);
            pairs.extend(mins.iter().map(|m| (m.hash, entry(id, m.pos, m.reverse))));
        }
        pairs.sort_unstable();
        pairs.dedup();

        let mut keys = Vec::new();
        let mut offsets = Vec::new();
        let mut positions = Vec::with_capacity(pairs.len());
        for (i, &(hash, e)) in pairs.iter().enumerate() {
            if i == 0 || pairs[i - 1].0 != hash {
                keys.push(hash);
                offsets.push(positions.len() as u64);
            }
            positions.push(e);
        }
        offsets.push(positions.len() as u64);

        let mut words = vec![
            MAGIC,
            FORMAT_VERSION,
            u64::from(params.k()),
            u64::from(params.w()),
            contigs.len() as u64,
            names.len() as u64,
            seq.len() as u64,
            (runs.len() / 2) as u64,
            keys.len() as u64,
            positions.len() as u64,
            0, // total words, filled in below
            0,
        ];
        words.extend_from_slice(&table);
        words.extend(names.chunks(8).map(|c| {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            u64::from_le_bytes(b)
        }));
        words.extend_from_slice(&seq);
        words.extend_from_slice(&runs);
        words.extend_from_slice(&keys);
        words.extend_from_slice(&offsets);
        words.extend_from_slice(&positions);
        words[10] = words.len() as u64;
        // Parsing our own output validates the builder against the reader.
        Self::parse(Storage::Heap(words))
    }

    /// Opens an index file by memory-mapping it.
    ///
    /// Falls back to [`ReferenceIndex::read`] on big-endian hosts, where the
    /// little-endian file cannot be used in place.
    pub fn open(path: &Path) -> Result<Self, IndexError> {
        if cfg!(target_endian = "big") {
            return Self::read(path);
        }
        let io = |source| IndexError::Io {
            path: path.to_owned(),
            source,
        };
        let file = File::open(path).map_err(io)?;
        let map = mmap::MappedFile::map(&file).map_err(io)?;
        if bytemuck::try_cast_slice::<u8, u64>(map.bytes()).is_err() {
            return Err(IndexError::Corrupt(
                "file size is not a multiple of 8 bytes",
            ));
        }
        Self::parse(Storage::Mapped(map))
    }

    /// Reads an index file into heap memory (no mmap). For platforms or file systems
    /// where mapping is unavailable; uses memory proportional to the index size.
    pub fn read(path: &Path) -> Result<Self, IndexError> {
        let bytes = std::fs::read(path).map_err(|source| IndexError::Io {
            path: path.to_owned(),
            source,
        })?;
        if bytes.len() % 8 != 0 {
            return Err(IndexError::Corrupt(
                "file size is not a multiple of 8 bytes",
            ));
        }
        let words = bytes
            .chunks_exact(8)
            .map(|c| {
                let mut b = [0u8; 8];
                b.copy_from_slice(c);
                u64::from_le_bytes(b)
            })
            .collect();
        Self::parse(Storage::Heap(words))
    }

    /// Writes the index to `path` atomically: a temporary file next to it is written,
    /// flushed and renamed over `path`, so readers (including mapped ones) never see a
    /// partial file.
    pub fn write(&self, path: &Path) -> Result<(), IndexError> {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        let io = |p: &Path| {
            let p = p.to_owned();
            move |source| IndexError::Io { path: p, source }
        };
        let file = File::create(&tmp).map_err(io(&tmp))?;
        let mut w = BufWriter::new(file);
        for word in self.storage.words() {
            w.write_all(&word.to_le_bytes()).map_err(io(&tmp))?;
        }
        let file = w.into_inner().map_err(|e| io(&tmp)(e.into_error()))?;
        file.sync_all().map_err(io(&tmp))?;
        drop(file);
        std::fs::rename(&tmp, path).map_err(io(path))
    }

    /// Validates the header and metadata and builds the per-contig tables.
    fn parse(storage: Storage) -> Result<Self, IndexError> {
        let words = storage.words();
        if words.len() < HEADER_WORDS {
            return Err(if words.first().is_some_and(|&w| w != MAGIC) {
                IndexError::NotAnIndex
            } else {
                IndexError::Corrupt("file shorter than the header")
            });
        }
        let h = &words[..HEADER_WORDS];
        if h[0] != MAGIC {
            return Err(IndexError::NotAnIndex);
        }
        if h[1] != FORMAT_VERSION {
            return Err(IndexError::UnsupportedVersion(h[1]));
        }
        let small =
            |v: u64| u8::try_from(v).map_err(|_| IndexError::Corrupt("k or w out of range"));
        let params = MinimizerParams::new(small(h[2])?, small(h[3])?)?;
        let n_contigs = to_usize(h[4])?;
        let name_bytes = to_usize(h[5])?;
        let n_runs = to_usize(h[7])?;
        let n_positions = to_usize(h[9])?;
        let layout = Layout::new(
            n_contigs,
            name_bytes,
            to_usize(h[6])?,
            n_runs,
            to_usize(h[8])?,
            n_positions,
        )
        .ok_or(IndexError::Corrupt("section sizes overflow"))?;
        if layout.total() as u64 != h[10] || words.len() != layout.total() {
            return Err(IndexError::Corrupt(
                "file length does not match the header (truncated?)",
            ));
        }
        if n_contigs == 0 || n_contigs > MAX_CONTIGS {
            return Err(IndexError::Corrupt("contig count out of range"));
        }

        let names: Vec<u8> = words[layout.names.clone()]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .take(name_bytes)
            .collect();
        let runs: Vec<AmbigRun> = words[layout.runs.clone()]
            .chunks_exact(2)
            .map(|p| AmbigRun {
                start: p[0],
                end: p[1],
            })
            .collect();
        let seq = &words[layout.seq.clone()];
        let mut contigs = Vec::with_capacity(n_contigs);
        for rec in words[layout.contigs.clone()].chunks_exact(CONTIG_WORDS) {
            let len = rec[0];
            if len == 0 || len >= MAX_CONTIG_LEN {
                return Err(IndexError::Corrupt("contig length out of range"));
            }
            let w_start = to_usize(rec[1])?;
            let w_end = w_start
                .checked_add(to_usize(len.div_ceil(32))?)
                .filter(|&e| e <= seq.len())
                .ok_or(IndexError::Corrupt("contig sequence outside its section"))?;
            let r_start = to_usize(rec[2])?;
            let r_end = r_start
                .checked_add(to_usize(rec[3])?)
                .filter(|&e| e <= n_runs)
                .ok_or(IndexError::Corrupt("contig runs outside their section"))?;
            let n_start = to_usize(rec[4])?;
            let n_end = n_start
                .checked_add(to_usize(rec[5])?)
                .filter(|&e| e <= names.len() && e > n_start)
                .ok_or(IndexError::Corrupt("contig name outside its section"))?;
            let name = std::str::from_utf8(&names[n_start..n_end])
                .map_err(|_| IndexError::Corrupt("contig name is not UTF-8"))?
                .to_owned();
            PackedSeqView::from_parts(&seq[w_start..w_end], &runs[r_start..r_end], to_usize(len)?)
                .map_err(|_| IndexError::Corrupt("invalid contig sequence or ambiguity runs"))?;
            contigs.push(ContigMeta {
                name,
                len,
                words: layout.seq.start + w_start..layout.seq.start + w_end,
                runs: r_start..r_end,
            });
        }
        let offsets = &words[layout.offsets.clone()];
        if offsets.first() != Some(&0) || offsets.last() != Some(&(n_positions as u64)) {
            return Err(IndexError::Corrupt("minimizer offsets inconsistent"));
        }
        Ok(Self {
            storage,
            params,
            contigs,
            runs,
            layout,
        })
    }

    /// Minimizer parameters the index was built with (reads must use the same).
    pub fn params(&self) -> MinimizerParams {
        self.params
    }

    /// Whether the index is memory-mapped (as opposed to on the heap).
    pub fn is_memory_mapped(&self) -> bool {
        matches!(self.storage, Storage::Mapped(_))
    }

    /// Number of contigs.
    pub fn contig_count(&self) -> usize {
        self.contigs.len()
    }

    /// Name of a contig.
    pub fn contig_name(&self, id: ContigId) -> Option<&str> {
        self.contigs.get(id.0 as usize).map(|c| c.name.as_str())
    }

    /// Length of a contig.
    pub fn contig_len(&self, id: ContigId) -> Option<u64> {
        self.contigs.get(id.0 as usize).map(|c| c.len)
    }

    /// `(name, length)` of every contig, in id order (for the SAM header).
    pub fn contigs(&self) -> impl Iterator<Item = (&str, u64)> {
        self.contigs.iter().map(|c| (c.name.as_str(), c.len))
    }

    /// The packed sequence of a contig, borrowed from the index.
    pub fn contig_seq(&self, id: ContigId) -> Option<PackedSeqView<'_>> {
        let c = self.contigs.get(id.0 as usize)?;
        let words = self.storage.words().get(c.words.clone())?;
        PackedSeqView::from_parts(words, self.runs.get(c.runs.clone())?, c.len as usize).ok()
    }

    /// Total number of minimizer occurrences.
    pub fn occurrence_count(&self) -> usize {
        self.layout.positions.len()
    }

    /// The occurrences of a minimizer hash (empty if absent).
    pub fn lookup(&self, hash: u64) -> Result<Hits<'_>, IndexError> {
        let words = self.storage.words();
        let keys = &words[self.layout.keys.clone()];
        let Ok(i) = keys.binary_search(&hash) else {
            return Ok(Hits {
                index: self,
                entries: &[],
            });
        };
        let offsets = &words[self.layout.offsets.clone()];
        let (start, end) = (to_usize(offsets[i])?, to_usize(offsets[i + 1])?);
        let positions = &words[self.layout.positions.clone()];
        let entries = positions
            .get(start..end)
            .ok_or(IndexError::Corrupt("minimizer offsets inconsistent"))?;
        Ok(Hits {
            index: self,
            entries,
        })
    }

    /// The raw index words (the file contents), e.g. to compare two builds.
    pub fn as_words(&self) -> &[u64] {
        self.storage.words()
    }
}

/// The occurrences of one minimizer.
#[derive(Clone, Copy)]
pub struct Hits<'a> {
    index: &'a ReferenceIndex,
    entries: &'a [u64],
}

impl<'a> Hits<'a> {
    /// Number of occurrences (for repeat filtering before decoding).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Decoded occurrences; an entry pointing outside its contig is reported as corrupt.
    pub fn iter(&self) -> impl Iterator<Item = Result<Hit, IndexError>> + 'a {
        let index = self.index;
        let k = u64::from(index.params.k());
        self.entries.iter().map(move |&e| {
            let contig = (e >> 40) as usize;
            let pos = (e >> 1) & (MAX_CONTIG_LEN - 1);
            match index.contigs.get(contig) {
                Some(c) if pos + k <= c.len => Ok(Hit {
                    contig: ContigId(contig as u32),
                    pos,
                    reverse: e & 1 == 1,
                }),
                _ => Err(IndexError::Corrupt("minimizer position outside its contig")),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mapov_core::PackedSeq;

    fn contig(name: &str, seq: &[u8]) -> Contig {
        Contig {
            name: name.into(),
            seq: PackedSeq::from_ascii(seq).unwrap(),
        }
    }

    #[test]
    fn rejects_bad_references() {
        let p = MinimizerParams::default();
        assert!(ReferenceIndex::build(&[], p).is_err());
        let a = contig("a", b"ACGTACGTACGTACGTACGTACGT");
        assert!(ReferenceIndex::build(&[a.clone(), a.clone()], p).is_err());
        assert!(ReferenceIndex::build(&[contig("", b"ACGT")], p).is_err());
    }

    #[test]
    fn header_damage_is_detected() {
        let a = contig("chr", b"ACGTTGCAAGGCTTACCGATAGGCTTAACGGATCCA");
        let idx = ReferenceIndex::build(&[a], MinimizerParams::new(7, 3).unwrap()).unwrap();
        let good = idx.as_words().to_vec();
        let parse = |w: Vec<u64>| ReferenceIndex::parse(Storage::Heap(w));
        assert!(parse(good.clone()).is_ok());

        let mut w = good.clone();
        w[0] ^= 1;
        assert!(matches!(parse(w), Err(IndexError::NotAnIndex)));
        let mut w = good.clone();
        w[1] = 99;
        assert!(matches!(parse(w), Err(IndexError::UnsupportedVersion(99))));
        let mut w = good.clone();
        w.pop();
        assert!(matches!(parse(w), Err(IndexError::Corrupt(_))));
        // Contig length larger than its stored words.
        let mut w = good.clone();
        w[HEADER_WORDS] = 10_000;
        assert!(matches!(parse(w), Err(IndexError::Corrupt(_))));
        // Huge counts must not overflow or allocate.
        let mut w = good.clone();
        w[9] = u64::MAX;
        assert!(matches!(parse(w), Err(IndexError::Corrupt(_))));
        // A position entry pointing past the contig is reported at lookup.
        let mut w = good;
        let last = w.len() - 1;
        w[last] = entry(0, 1_000, false);
        let idx = parse(w).unwrap();
        let mut bad = 0;
        for &hash in idx.as_words()[idx.layout.keys.clone()].iter() {
            bad += idx
                .lookup(hash)
                .unwrap()
                .iter()
                .filter(Result::is_err)
                .count();
        }
        assert_eq!(bad, 1);
    }
}
