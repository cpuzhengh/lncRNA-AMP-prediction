#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Map candidate peptide sequences to GENCODE v47 lncRNA transcripts and GRCh38.

Use the command-line options to choose alternate input files. The script uses
only the Python standard library. It reads a GENCODE transcript FASTA, matches
each peptide in all six translation frames, maps every nucleotide to exon
coordinates from the GTF, and validates the resulting genomic segments against
the reference genome FASTA. A FASTA .fai index is required (samtools faidx).
"""

from __future__ import annotations

import argparse
import csv
import os
import hashlib
from itertools import product
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
AA_STRING = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON = {"".join(c): aa for c, aa in zip(product("TCAG", repeat=3), AA_STRING)}
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def translate(seq: str) -> str:
    seq = seq.upper().replace("U", "T")
    return "".join(CODON.get(seq[i:i+3], "X") for i in range(0, len(seq)-2, 3))


def parse_attrs(s: str) -> dict[str, str]:
    return {k: v for k, v in re.findall(r'([\w]+) "([^"]*)"', s)}


def read_peptides(path: Path):
    peptides = []
    with path.open(encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, 1):
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            seq = raw.split(",", 1)[0].strip().upper()
            if seq.lower() in {"peptide", "sequence", "peptide_sequence"}:
                continue
            if not seq or not set(seq) <= VALID_AA:
                raise ValueError(f"Invalid peptide at line {lineno}: {raw}")
            peptides.append((seq, raw))
    return peptides


def read_fasta(path: Path):
    header, parts = None, []
    with path.open(encoding="ascii", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts).upper()
                header, parts = line[1:], []
            else:
                parts.append(line)
        if header is not None:
            yield header, "".join(parts).upper()


def parse_header(header: str):
    fields = header.split("|")
    return {
        "transcript": fields[0] if fields else "",
        "gene": fields[1] if len(fields) > 1 else "",
        "transcript_name": fields[4] if len(fields) > 4 else "",
        "gene_name": fields[5] if len(fields) > 5 else "",
    }


def read_exons(gtf: Path):
    tx_exons = defaultdict(list)
    with gtf.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) != 9 or f[2] != "exon":
                continue
            a = parse_attrs(f[8])
            tx = a.get("transcript_id")
            if not tx:
                continue
            tx_exons[tx].append({"chrom": f[0], "start": int(f[3])-1,
                                 "end": int(f[4]), "strand": f[6],
                                 "gene": a.get("gene_id", ""),
                                 "gene_name": a.get("gene_name", "")})
    for tx, exons in tx_exons.items():
        strand = exons[0]["strand"]
        exons.sort(key=lambda x: x["start"], reverse=(strand == "-"))
    return tx_exons


class IndexedFasta:
    """Small .fai reader; fetches only queried genome intervals."""
    def __init__(self, fasta: Path):
        self.fasta = fasta
        self.index = Path(str(fasta) + ".fai")
        if not self.index.exists():
            raise FileNotFoundError(f"Missing {self.index}; create it with: samtools faidx {fasta}")
        self.entries = {}
        with self.index.open() as fh:
            for line in fh:
                name, length, offset, line_bases, line_width = line.rstrip("\n").split("\t")[:5]
                self.entries[name] = tuple(map(int, (length, offset, line_bases, line_width)))
        self.handle = self.fasta.open("rb")

    def fetch(self, chrom: str, start: int, end: int) -> str:
        if chrom not in self.entries:
            aliases = {chrom.removeprefix("chr"), "chr" + chrom.removeprefix("chr")}
            chrom = next((a for a in aliases if a in self.entries), chrom)
        if chrom not in self.entries:
            raise KeyError(f"Chromosome {chrom!r} is absent from {self.index}")
        length, offset, line_bases, line_width = self.entries[chrom]
        if start < 0 or end > length or start >= end:
            raise ValueError(f"Invalid interval {chrom}:{start}-{end}")
        out = bytearray()
        pos = start
        while pos < end:
            line_pos = pos % line_bases
            take = min(end-pos, line_bases-line_pos)
            byte_pos = offset + (pos // line_bases)*line_width + line_pos
            self.handle.seek(byte_pos)
            out.extend(self.handle.read(take))
            pos += take
        return out.decode("ascii").upper()

    def close(self):
        self.handle.close()


def map_tx_interval(exons, start0, end0, mapping_strand):
    """Map a half-open transcript interval into ordered genomic exon pieces."""
    pieces, tx_pos = [], 0
    for exon in exons:
        elen = exon["end"] - exon["start"]
        lo, hi = max(start0, tx_pos), min(end0, tx_pos + elen)
        if lo < hi:
            a, b = lo-tx_pos, hi-tx_pos
            # The searched sequence can be the transcript sequence or its
            # reverse complement. Use the genomic orientation of that searched
            # sequence, not always the GTF annotation strand.
            if mapping_strand == "+":
                gs, ge = exon["start"] + a, exon["start"] + b
            else:
                gs, ge = exon["end"] - b, exon["end"] - a
            pieces.append({**exon, "start": gs, "end": ge, "tx_start": lo, "tx_end": hi})
        tx_pos += elen
        if tx_pos >= end0:
            break
    if sum(p["tx_end"]-p["tx_start"] for p in pieces) != end0-start0:
        return []
    return pieces


BASE = Path(__file__).resolve().parent
RIBO_DIR = BASE / "04_riboseq"
REF = Path(os.environ.get("AMP_LNCRNA_REFERENCE_DIR", Path(os.environ.get("AMP_LNCRNA_RIBOSEQ_DIR", RIBO_DIR)) / "ref")).expanduser().resolve()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peptide-csv", type=Path, default=BASE.parent / "02_peptide_screening/scores/selected_50_sequences.txt")
    parser.add_argument("--transcript-fasta", type=Path, default=REF / "gencode_lncRNA_transcripts(release 47(GRCh38.p14)).fa")
    parser.add_argument("--genome-fasta", type=Path, default=REF / "GRCh38.primary_assembly.genome.fa")
    parser.add_argument("--gtf", type=Path, default=REF / "gencode.v47.annotation.gtf")
    parser.add_argument("--output-dir", type=Path, default=BASE / "candidate_mappings")
    args = parser.parse_args()
    PEPTIDE_CSV = args.peptide_csv.expanduser().resolve()
    TRANSCRIPT_FASTA = args.transcript_fasta.expanduser().resolve()
    GENOME_FASTA = args.genome_fasta.expanduser().resolve()
    GTF = args.gtf.expanduser().resolve()
    OUTDIR = args.output_dir.expanduser().resolve()
    for p in (PEPTIDE_CSV, TRANSCRIPT_FASTA, GTF, GENOME_FASTA):
        if not p.exists():
            raise FileNotFoundError(f"Input not found: {p}")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    peptides = read_peptides(PEPTIDE_CSV)
    exons_by_tx = read_exons(GTF)
    genome = IndexedFasta(GENOME_FASTA)
    by_seq = defaultdict(list)
    for seq, raw in peptides:
        by_seq[seq].append(raw)
    hits = defaultdict(list)
    seen_tx = set()
    n_transcripts = 0

    for header, seq in read_fasta(TRANSCRIPT_FASTA):
        n_transcripts += 1
        info = parse_header(header)
        tx = info["transcript"]
        exons = exons_by_tx.get(tx)
        if not exons:
            continue
        if exons[0]["gene"] and info["gene"] and exons[0]["gene"].split(".")[0] != info["gene"].split(".")[0]:
            continue
        tx_strand = exons[0]["strand"]
        for orientation, oriented in (("+", seq), ("-", revcomp(seq))):
            genomic_strand = tx_strand if orientation == "+" else ("-" if tx_strand == "+" else "+")
            oriented_exons = exons if orientation == "+" else list(reversed(exons))
            for frame in range(3):
                aa = translate(oriented[frame:])
                for peptide in by_seq:
                    offset = 0
                    while True:
                        idx = aa.find(peptide, offset)
                        if idx < 0:
                            break
                        nt_start = frame + idx*3
                        nt_end = nt_start + len(peptide)*3
                        pieces = map_tx_interval(oriented_exons, nt_start, nt_end, genomic_strand)
                        if pieces:
                            genomic_parts = []
                            for p in pieces:
                                gseq = genome.fetch(p["chrom"], p["start"], p["end"])
                                genomic_parts.append(gseq if genomic_strand == "+" else revcomp(gseq))
                            reconstructed = "".join(genomic_parts)
                            verified = translate(reconstructed) == peptide
                            segments = ";".join(
                                f'{p["chrom"]}:{p["start"]+1}-{p["end"]}' for p in pieces
                            )
                            gene = info["gene"] or pieces[0]["gene"]
                            gene_name = info["gene_name"] or pieces[0]["gene_name"]
                            key = (peptide, tx, genomic_strand, frame+1, nt_start)
                            if key not in seen_tx:
                                seen_tx.add(key)
                                hits[peptide].append({
                                    "peptide": peptide, "ENSG": gene, "gene_name": gene_name,
                                    "ENST": tx, "chrom": pieces[0]["chrom"], "strand": genomic_strand,
                                    "frame": frame+1, "aa_start_1based": idx+1,
                                    "transcript_nt_start_0based": nt_start,
                                    "transcript_nt_end_0based_exclusive": nt_end,
                                    "n_segments": len(pieces), "genomic_segments_1based": segments,
                                    "genome_translation_verified": verified,
                                })
                        offset = idx + 1

    genome.close()
    out_tsv = OUTDIR / "peptide_genomic_matches_50.tsv"
    out_seg = OUTDIR / "peptide_genomic_segments_50.tsv"
    fields = ["peptide", "ENSG", "gene_name", "ENST", "chrom", "strand", "frame",
              "aa_start_1based", "transcript_nt_start_0based", "transcript_nt_end_0based_exclusive",
              "n_segments", "genomic_segments_1based", "genome_translation_verified"]
    with out_tsv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for peptide, _ in peptides:
            rows = hits.get(peptide, [])
            if rows:
                for row in rows:
                    w.writerow(row)
            else:
                w.writerow({"peptide": peptide, "ENSG": "NA", "ENST": "NA", "genome_translation_verified": "NA"})
    with out_seg.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["peptide", "ENSG", "ENST", "chrom", "strand", "segment_index", "start_1based", "end_1based_inclusive"])
        for peptide in dict.fromkeys(s for s, _ in peptides):
            for row in hits.get(peptide, []):
                mapped_exons = exons_by_tx[row["ENST"]]
                if row["strand"] != mapped_exons[0]["strand"]:
                    mapped_exons = list(reversed(mapped_exons))
                for i, p in enumerate(map_tx_interval(mapped_exons,
                        row["transcript_nt_start_0based"], row["transcript_nt_end_0based_exclusive"], row["strand"]), 1):
                    w.writerow([peptide, row["ENSG"], row["ENST"], p["chrom"], row["strand"], i, p["start"]+1, p["end"]])

    n_unique = len(set(s for s, _ in peptides))
    n_any = sum(bool(hits.get(s)) for s, _ in peptides)
    n_verified = sum(any(r["genome_translation_verified"] for r in hits.get(s, []))
                     for s in set(seq for seq, _ in peptides))
    n_verified_rows = sum(sum(bool(r["genome_translation_verified"]) for r in rows)
                          for rows in hits.values())
    qc = OUTDIR / "mapping_run_summary.txt"
    with qc.open("w", encoding="utf-8") as fh:
        fh.write(f"Candidate rows: {len(peptides)}\nUnique peptide sequences: {n_unique}\n")
        fh.write(f"Transcript FASTA records scanned: {n_transcripts}\n")
        fh.write(f"Unique peptides with >=1 transcript/genome candidate match: {n_any}/{n_unique}\n")
        fh.write(f"Unique peptides with >=1 genome-translation-verified match: {n_verified}/{n_unique}\n")
        fh.write(f"Genome-translation-verified mapping rows: {n_verified_rows}\n")
        fh.write(f"All matching transcript/reading-frame records: {sum(map(len, hits.values()))}\n")
        fh.write(f"Input candidate CSV: {PEPTIDE_CSV}\nTranscript FASTA: {TRANSCRIPT_FASTA}\n")
        fh.write(f"Annotation GTF: {GTF}\nGenome FASTA: {GENOME_FASTA}\n")
        fh.write("Coordinates in segments TSV are 1-based inclusive; transcript intervals in matches TSV are 0-based half-open.\n")
        fh.write("A verified match means the genome-derived exon sequence translates to the candidate peptide; it is sequence mapping, not evidence of in-vivo translation.\n")
    print(f"Wrote {out_tsv}")
    print(f"Wrote {out_seg}")
    print(f"Wrote {qc}")
    print(f"Any candidate match: {n_any}/{n_unique}; genome-verified: {n_verified}/{n_unique}; scanned {n_transcripts} transcripts.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
