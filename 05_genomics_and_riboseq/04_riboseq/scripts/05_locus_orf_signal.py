"""Enumerate complete AUG ORFs on annotated transcripts and count Ribo-seq signal."""
import bisect
import importlib
import re
from collections import defaultdict

import pysam

signal = importlib.import_module("03_candidate_region_signal")
ROOT, MODULE = signal.ROOT, signal.MODULE
REF = signal.REFERENCE_DIR
GTF = REF / "gencode.v47.annotation.gtf"
FASTA = REF / "GRCh38.primary_assembly.genome.fa"
OUT = MODULE / "outputs/05_locus_orf_signal"
STOPS = {"TAA", "TAG", "TGA"}
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def transcript_exons(targets):
    exons = defaultdict(list)
    with GTF.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            chrom, _, feature, left, right, _, strand, _, attrs = line.rstrip().split("\t", 8)
            if feature != "exon":
                continue
            identifiers = dict(re.findall(r'(gene_id|transcript_id) "([^"]+)"', attrs))
            gid = identifiers.get("gene_id", "")
            if gid.split(".")[0] in targets:
                exons[gid, identifiers["transcript_id"], chrom, strand].append((int(left)-1, int(right)))
    return exons


def orfs(seq):
    for frame in range(3):
        starts = []
        for i in range(frame, len(seq)-2, 3):
            codon = seq[i:i+3]
            if codon in STOPS:
                for start in starts:
                    yield frame, start, i
                starts.clear()
            elif codon == "ATG":
                starts.append(i)
            elif any(base not in "ACGT" for base in codon):
                starts.clear()


def records(exons, genome):
    for (gid, tx, chrom, strand), intervals in sorted(exons.items()):
        intervals = sorted(set(intervals), reverse=strand == "-")
        pieces, ends = [], [0]
        for left, right in intervals:
            seq = genome.fetch(chrom, left, right).upper()
            pieces.append(seq if strand == "+" else seq.translate(COMPLEMENT)[::-1])
            ends.append(ends[-1] + len(seq))
        for frame, start, stop in orfs("".join(pieces)):
            segments = []
            for i in range(bisect.bisect_right(ends, start)-1, len(intervals)):
                if ends[i] >= stop:
                    break
                a, b = max(start, ends[i])-ends[i], min(stop, ends[i+1])-ends[i]
                left, right = intervals[i]
                lo, hi = (left+a, left+b) if strand == "+" else (right-b, right-a)
                segments.append(f"{chrom}:{lo+1}-{hi}")
            yield (f"{tx}:{start+1}-{stop}", gid, tx, chrom, strand, frame,
                   start+1, stop, stop+1, len(segments), ";".join(segments), stop-start, "true")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    targets = {row["ENSG"].split(".")[0] for row in signal.read_rows(signal.MATCHES)
               if row["genome_translation_verified"].lower() == "true"}
    exons = transcript_exons(targets)
    missing = targets - {gid.split(".")[0] for gid, _, _, _ in exons}
    if missing:
        raise ValueError(f"Missing GTF transcripts for: {sorted(missing)}")
    print(f"{len(targets)} target loci; {len(exons)} annotated transcripts", flush=True)
    catalog = OUT / "orf_catalog.tsv"
    with pysam.FastaFile(str(FASTA)) as genome:
        signal.write_rows(catalog, ["peptide", "ENSG", "ENST", "chrom", "strand", "frame",
                                   "aa_start_1based", "tx_coding_end_1based", "tx_stop_start_1based",
                                   "n_segments", "genomic_segments_1based", "coding_length_nt",
                                   "genome_translation_verified"], records(exons, genome))
    signal.main(matches=catalog, out=OUT)
    summary = []
    for row in signal.read_rows(OUT / "candidate_region_signal.tsv"):
        if int(row["psite_total"]) > 0:
            summary.append(row)
    with (OUT / "orfs_with_psites.tsv").open("w", newline="") as handle:
        import csv
        fields = ["SRR", "region_id", "offset_mode", "overlapping_reads", "covered_nt",
                  "region_nt", "covered_fraction", "psite_total"]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
