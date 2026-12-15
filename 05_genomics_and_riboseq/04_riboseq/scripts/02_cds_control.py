"""Report per-length P-site frames and an LTM start-codon profile."""
import csv
import importlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import pysam

MODULE = Path(__file__).resolve().parents[1]
signal = importlib.import_module("03_candidate_region_signal")
GTF = signal.REFERENCE_DIR / "gencode.v47.annotation.gtf"
OFFSETS = signal.OFFSETS
BIN = 256
WINDOW = 30


def annotation():
    cds, starts = defaultdict(set), defaultdict(set)
    with GTF.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            chrom, _, feature, left, right, _, strand, phase, attrs = line.rstrip().split("\t", 8)
            if feature not in {"CDS", "start_codon"} or not re.search(r'transcript_type "protein_coding"', attrs):
                continue
            left, right = int(left) - 1, int(right)
            if feature == "CDS" and phase != ".":
                for block in range(left // BIN, (right - 1) // BIN + 1):
                    cds[chrom, strand, block].add((left, right, int(phase)))
            elif feature == "start_codon" and right - left == 3:
                anchor = left if strand == "+" else right - 1
                for block in range((anchor - WINDOW) // BIN, (anchor + WINDOW) // BIN + 1):
                    starts[chrom, strand, block].add(anchor)
    return cds, starts


def write_table(path, header, rows):
    with path.open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    with OFFSETS.open() as handle:
        offsets = {int(r["read_length"]): int(r["offset"]) for r in csv.DictReader(handle, delimiter="\t")}
    with signal.SAMPLE_SHEET.open() as handle:
        samples = list(csv.DictReader(handle, delimiter="\t"))
    out = MODULE / "outputs/02_cds_control"
    out.mkdir(parents=True, exist_ok=True)
    cds, starts = annotation()
    for sample in samples:
        srr = sample["SRR"]
        mode = sample["offset_mode"]
        print(f"{srr}: {mode}", flush=True)
        frames, profile, qc = Counter(), Counter(), Counter()
        with pysam.AlignmentFile(str(signal.DATA_DIR / sample["bam"]), "rb") as bam:
            for read in bam.fetch(until_eof=True):
                if read.is_unmapped or read.is_secondary or read.is_supplementary or read.is_qcfail:
                    continue
                qc["primary_mapped"] += 1
                if not read.has_tag("NH") or read.get_tag("NH") != 1:
                    continue
                qc["unique_NH1"] += 1
                length = read.query_length
                offset = offsets.get(length) if mode == "by_length" else 12
                if offset is None or length <= offset:
                    continue
                qc["eligible_length"] += 1
                positions = read.get_reference_positions(full_length=True)
                pos = positions[-1 - offset if read.is_reverse else offset]
                if pos is None:
                    continue
                qc["resolved_psite"] += 1
                strand = "-" if read.is_reverse else "+"
                key = (read.reference_name, strand, pos // BIN)
                found = {
                    ((pos - left if strand == "+" else right - 1 - pos) - phase) % 3
                    for left, right, phase in cds.get(key, ()) if left <= pos < right
                }
                if len(found) == 1:
                    frames[length, found.pop()] += 1
                elif found:
                    qc["ambiguous_CDS_frame"] += 1
                if sample["condition"] == "Jurkat_LTM":
                    for start in starts.get(key, ()):
                        distance = (pos - start) * (1 if strand == "+" else -1)
                        if abs(distance) <= WINDOW:
                            profile[length, distance] += 1
        write_table(out / f"{srr}.cds_frames.tsv", ["read_length", "frame0", "frame1", "frame2", "frame0_fraction"],
                    ((n, frames[n, 0], frames[n, 1], frames[n, 2],
                      frames[n, 0] / sum(frames[n, f] for f in range(3))) for n in sorted({n for n, _ in frames})))
        write_table(out / f"{srr}.qc.tsv", ["metric", "reads"], sorted(qc.items()))
        if sample["condition"] == "Jurkat_LTM":
            write_table(out / f"{srr}.start_profile.tsv", ["read_length", "distance_nt", "counts"],
                        ((n, d, profile[n, d]) for n in sorted(offsets) for d in range(-WINDOW, WINDOW + 1)))


if __name__ == "__main__":
    main()
