//! SAM output via `noodles-sam`.
//!
//! Output is deterministic: header lines and fields are written in a fixed order, and the
//! only run-dependent text is the `@PG` `CL` (command line) field, which tests ignore
//! (`AGENTS.md` §6.2).

use std::io::Write;
use std::num::NonZeroUsize;

use bstr::BString;
use mapov_core::{Alignment, CigarKind, Read, RecordWriter, Strand};
use noodles_core::Position;
use noodles_sam::alignment::RecordBuf;
use noodles_sam::alignment::io::Write as _;
use noodles_sam::alignment::record::cigar::Op;
use noodles_sam::alignment::record::cigar::op::Kind;
use noodles_sam::alignment::record::data::field::Tag;
use noodles_sam::alignment::record::{Flags, MappingQuality};
use noodles_sam::alignment::record_buf::{Cigar, Data, QualityScores, Sequence};
use noodles_sam::header::record::value::Map;
use noodles_sam::header::record::value::map::header::{Version, tag as hd_tag};
use noodles_sam::header::record::value::map::program::tag as pg_tag;
use noodles_sam::header::record::value::map::{Header as HdMap, Program, ReferenceSequence};

/// Program name in `@PG`.
pub const PROGRAM_NAME: &str = "mapov";

/// Errors writing SAM.
#[derive(Debug, thiserror::Error)]
pub enum OutputError {
    /// Writing to the destination failed.
    #[error("cannot write output: {0}")]
    Io(#[from] std::io::Error),
    /// A contig cannot be described in the header.
    #[error("contig '{name}': {reason}")]
    InvalidContig {
        /// Contig name.
        name: String,
        /// Why.
        reason: &'static str,
    },
    /// An alignment is inconsistent with its read or the reference. This indicates a bug
    /// upstream; refusing to write it keeps the output valid.
    #[error("read '{read}': invalid alignment: {reason}")]
    InvalidAlignment {
        /// Read name.
        read: String,
        /// What is inconsistent.
        reason: String,
    },
}

/// Run-specific `@PG` information.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramInfo {
    /// `VN`: mapov version.
    pub version: String,
    /// `CL`: the command line, if known.
    pub command_line: Option<String>,
}

/// Writes reads as SAM records, one primary record per read.
pub struct SamWriter<W: Write> {
    writer: noodles_sam::io::Writer<W>,
    header: noodles_sam::Header,
    contig_lens: Vec<u64>,
}

impl<W: Write> SamWriter<W> {
    /// Writes the header (`@HD VN:1.6 SO:unsorted`, one `@SQ` per contig in index order,
    /// `@PG`) and returns a writer ready for records.
    pub fn new<'a>(
        inner: W,
        contigs: impl IntoIterator<Item = (&'a str, u64)>,
        program: &ProgramInfo,
    ) -> Result<Self, OutputError> {
        let mut hd = Map::<HdMap>::new(Version::new(1, 6));
        hd.other_fields_mut()
            .insert(hd_tag::SORT_ORDER, BString::from("unsorted"));

        let mut builder = noodles_sam::Header::builder().set_header(hd);
        let mut contig_lens = Vec::new();
        for (name, len) in contigs {
            let invalid = |reason| OutputError::InvalidContig {
                name: name.to_owned(),
                reason,
            };
            let len_nz = usize::try_from(len)
                .ok()
                .and_then(NonZeroUsize::new)
                .ok_or_else(|| invalid("length must be between 1 and the platform's usize"))?;
            builder = builder.add_reference_sequence(name, Map::<ReferenceSequence>::new(len_nz));
            contig_lens.push(len);
        }

        let mut pg = Map::<Program>::default();
        pg.other_fields_mut()
            .insert(pg_tag::NAME, BString::from(PROGRAM_NAME));
        pg.other_fields_mut()
            .insert(pg_tag::VERSION, BString::from(program.version.as_str()));
        if let Some(cl) = &program.command_line {
            pg.other_fields_mut()
                .insert(pg_tag::COMMAND_LINE, BString::from(cl.as_str()));
        }
        let header = builder.add_program(PROGRAM_NAME, pg).build();

        let mut writer = noodles_sam::io::Writer::new(inner);
        writer.write_header(&header)?;
        Ok(Self {
            writer,
            header,
            contig_lens,
        })
    }

    /// Returns the underlying writer (after [`RecordWriter::finish`]).
    pub fn into_inner(self) -> W {
        self.writer.into_inner()
    }

    fn check(&self, read: &Read, a: &Alignment) -> Result<(), OutputError> {
        let invalid = |reason: String| OutputError::InvalidAlignment {
            read: read.name().to_owned(),
            reason,
        };
        let Some(&contig_len) = self.contig_lens.get(a.contig.0 as usize) else {
            return Err(invalid(format!("unknown contig id {}", a.contig.0)));
        };
        if a.query_len() != read.len() as u64 {
            return Err(invalid(format!(
                "CIGAR covers {} bases, read has {}",
                a.query_len(),
                read.len()
            )));
        }
        let ref_len = a.reference_len();
        if ref_len == 0 {
            return Err(invalid("CIGAR has no M or D operation".into()));
        }
        if a.pos.0 + ref_len > contig_len {
            return Err(invalid(format!(
                "alignment ends at {} beyond contig length {contig_len}",
                a.pos.0 + ref_len
            )));
        }
        if a.mapq == 255 {
            return Err(invalid("MAPQ 255 means unavailable".into()));
        }
        if a.cigar.iter().any(|op| op.len == 0) {
            return Err(invalid("zero-length CIGAR operation".into()));
        }
        Ok(())
    }
}

fn kind(k: CigarKind) -> Kind {
    match k {
        CigarKind::Match => Kind::Match,
        CigarKind::Insertion => Kind::Insertion,
        CigarKind::Deletion => Kind::Deletion,
        CigarKind::SoftClip => Kind::SoftClip,
    }
}

impl<W: Write> RecordWriter for SamWriter<W> {
    type Error = OutputError;

    fn write_record(
        &mut self,
        read: &Read,
        alignment: Option<&Alignment>,
    ) -> Result<(), OutputError> {
        let reverse = alignment.is_some_and(|a| a.strand == Strand::Reverse);
        // SAM stores reverse-strand reads reverse-complemented, qualities reversed.
        let (seq, qual) = if reverse {
            let mut q = read.qual().map(<[u8]>::to_vec);
            if let Some(q) = q.as_mut() {
                q.reverse();
            }
            (read.seq().reverse_complement().to_ascii(), q)
        } else {
            (read.seq().to_ascii(), read.qual().map(<[u8]>::to_vec))
        };

        let mut b = RecordBuf::builder()
            .set_name(read.name())
            .set_sequence(Sequence::from(seq))
            .set_quality_scores(QualityScores::from(qual.unwrap_or_default()));

        b = match alignment {
            None => b
                .set_flags(Flags::UNMAPPED)
                // BWA and minimap2 write MAPQ 0 for unmapped reads, not 255.
                .set_mapping_quality(MappingQuality::MIN),
            Some(a) => {
                self.check(read, a)?;
                let invalid = |reason: &str| OutputError::InvalidAlignment {
                    read: read.name().to_owned(),
                    reason: reason.to_owned(),
                };
                let pos = usize::try_from(a.pos.0 + 1)
                    .ok()
                    .and_then(|p| Position::try_from(p).ok())
                    .ok_or_else(|| invalid("position out of range"))?;
                let mapq = MappingQuality::new(a.mapq).ok_or_else(|| invalid("invalid MAPQ"))?;
                let cigar: Cigar = a
                    .cigar
                    .iter()
                    .map(|op| Op::new(kind(op.kind), op.len as usize))
                    .collect();
                let data: Data = [
                    (Tag::EDIT_DISTANCE, a.edit_distance.into()),
                    (Tag::ALIGNMENT_SCORE, a.score.into()),
                ]
                .into_iter()
                .collect();
                b.set_flags(if reverse {
                    Flags::REVERSE_COMPLEMENTED
                } else {
                    Flags::empty()
                })
                .set_reference_sequence_id(a.contig.0 as usize)
                .set_alignment_start(pos)
                .set_mapping_quality(mapq)
                .set_cigar(cigar)
                .set_data(data)
            }
        };
        self.writer
            .write_alignment_record(&self.header, &b.build())?;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), OutputError> {
        self.writer.get_mut().flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mapov_core::{CigarOp, ContigId, PackedSeq, RefPos};

    fn read(name: &str, seq: &[u8], qual: Option<Vec<u8>>) -> Read {
        Read::new(name.into(), PackedSeq::from_ascii(seq).unwrap(), qual).unwrap()
    }

    fn writer() -> SamWriter<Vec<u8>> {
        SamWriter::new(
            Vec::new(),
            [("ctg1", 100), ("ctg2", 50)],
            &ProgramInfo {
                version: "0.1.0".into(),
                command_line: Some("mapov map ref.idx reads.fq".into()),
            },
        )
        .unwrap()
    }

    fn aln(strand: Strand, cigar: Vec<CigarOp>) -> Alignment {
        Alignment {
            contig: ContigId(1),
            pos: RefPos(9),
            strand,
            mapq: 60,
            cigar,
            score: 3,
            edit_distance: 1,
        }
    }

    const fn op(kind: CigarKind, len: u32) -> CigarOp {
        CigarOp { kind, len }
    }

    #[test]
    fn writes_header_and_records_exactly() {
        let mut w = writer();
        w.write_record(&read("u1", b"ACGN", Some(vec![30, 31, 32, 2])), None)
            .unwrap();
        let cigar = vec![op(CigarKind::SoftClip, 1), op(CigarKind::Match, 3)];
        w.write_record(
            &read("f1", b"ACGT", Some(vec![10, 20, 30, 40])),
            Some(&aln(Strand::Forward, cigar.clone())),
        )
        .unwrap();
        w.write_record(
            &read("r1", b"AACG", Some(vec![10, 20, 30, 40])),
            Some(&aln(Strand::Reverse, cigar)),
        )
        .unwrap();
        w.write_record(&read("e1", b"", None), None).unwrap();
        w.finish().unwrap();
        let text = String::from_utf8(w.into_inner()).unwrap();
        let expected = "\
@HD\tVN:1.6\tSO:unsorted
@SQ\tSN:ctg1\tLN:100
@SQ\tSN:ctg2\tLN:50
@PG\tID:mapov\tPN:mapov\tVN:0.1.0\tCL:mapov map ref.idx reads.fq
u1\t4\t*\t0\t0\t*\t*\t0\t0\tACGN\t?@A#
f1\t0\tctg2\t10\t60\t1S3M\t*\t0\t0\tACGT\t+5?I\tNM:i:1\tAS:i:3
r1\t16\tctg2\t10\t60\t1S3M\t*\t0\t0\tCGTT\tI?5+\tNM:i:1\tAS:i:3
e1\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*
";
        assert_eq!(text, expected);
    }

    #[test]
    fn rejects_inconsistent_alignments() {
        let mut w = writer();
        let r = read("x", b"ACGT", None);
        let bad = [
            aln(Strand::Forward, vec![op(CigarKind::Match, 3)]),
            aln(Strand::Forward, vec![op(CigarKind::SoftClip, 4)]),
            aln(
                Strand::Forward,
                vec![op(CigarKind::Match, 4), op(CigarKind::Deletion, 40)],
            ),
            Alignment {
                contig: ContigId(2),
                ..aln(Strand::Forward, vec![op(CigarKind::Match, 4)])
            },
        ];
        for a in bad {
            assert!(matches!(
                w.write_record(&r, Some(&a)),
                Err(OutputError::InvalidAlignment { .. })
            ));
        }
        assert!(
            SamWriter::new(
                Vec::new(),
                [("c", 0)],
                &ProgramInfo {
                    version: "x".into(),
                    command_line: None
                }
            )
            .is_err()
        );
    }
}
