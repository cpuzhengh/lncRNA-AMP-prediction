"""Count strand-specific read overlap and P-sites in verified candidate regions."""
import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

import pysam

MODULE = Path(__file__).resolve().parents[1]
ROOT = MODULE.parent.parent
MATCHES = MODULE.parent / "candidate_mappings/peptide_genomic_matches_50.tsv"
DATA_DIR = Path(os.environ.get("AMP_LNCRNA_RIBOSEQ_DIR", MODULE)).expanduser().resolve()
REFERENCE_DIR = Path(os.environ.get("AMP_LNCRNA_REFERENCE_DIR", DATA_DIR / "ref")).expanduser().resolve()
OFFSETS = Path(os.environ.get("AMP_LNCRNA_PSITE_OFFSETS", MODULE / "inputs/psite_offsets_Gawron_Jurkat.tsv")).expanduser().resolve()
SAMPLE_SHEET = Path(os.environ.get("AMP_LNCRNA_SAMPLE_SHEET", MODULE / "samples.tsv")).expanduser().resolve()
BIN = 256


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_rows(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def load_regions(matches=MATCHES):
    regions, links, index, bounds = {}, [], defaultdict(list), {}
    for row in read_rows(matches):
        if row["genome_translation_verified"].lower() != "true":
            continue
        chrom, strand = row["chrom"], row["strand"]
        segments = []
        for part in row["genomic_segments_1based"].split(";"):
            contig, span = part.rsplit(":", 1)
            left, right = map(int, span.split("-"))
            if contig != chrom or left < 1 or right < left:
                raise ValueError(f"Invalid segment: {part}")
            segments.append((left - 1, right))
        segments.sort(reverse=strand == "-")
        width = sum(right - left for left, right in segments)
        genomic_order = sorted(segments)
        if (strand not in {"+", "-"} or width != (int(row["coding_length_nt"]) if "coding_length_nt" in row else 3 * len(row["peptide"]))
                or len(segments) != int(row["n_segments"])
                or any(a[1] > b[0] for a, b in zip(genomic_order, genomic_order[1:]))):
            raise ValueError(f"Invalid coding coordinates: {row}")
        key = chrom, strand, tuple(segments)
        if key not in regions:
            rid = f"R{len(regions) + 1:04d}"
            regions[key] = rid
            prefix = 0
            for left, right in segments:
                for block in range(left // BIN, (right - 1) // BIN + 1):
                    index[chrom, strand, block].append((rid, left, right, prefix))
                prefix += right - left
                start, end = bounds.get(chrom, (left, right))
                bounds[chrom] = min(start, left), max(end, right)
        links.append((regions[key], row["peptide"], row["ENSG"], row["ENST"],
                      row["frame"], row["aa_start_1based"]))
    if not regions:
        raise ValueError("No verified candidate regions")
    return regions, links, index, bounds


def count_sample(sample, offsets, index, bounds):
    overlap, psites = Counter(), Counter()
    covered = defaultdict(set)
    mode = sample["offset_mode"]
    if mode not in {"by_length", "fixed_12"}:
        raise ValueError(f"Unknown offset mode: {mode}")
    with pysam.AlignmentFile(str(DATA_DIR / sample["bam"]), "rb") as bam:
        missing = set(bounds) - set(bam.references)
        if missing:
            raise ValueError(f"{sample['SRR']}: candidate contigs absent from BAM: {sorted(missing)}")
        for chrom, (start, end) in sorted(bounds.items()):
            for read in bam.fetch(chrom, start, end):
                if (read.is_unmapped or read.is_secondary or read.is_supplementary
                        or read.is_qcfail or not read.has_tag("NH") or read.get_tag("NH") != 1):
                    continue
                strand = "-" if read.is_reverse else "+"
                hit_regions = set()
                for left, right in read.get_blocks():
                    for block in range(left // BIN, (right - 1) // BIN + 1):
                        for rid, a, b, _ in index.get((chrom, strand, block), ()):
                            lo, hi = max(left, a, block * BIN), min(right, b, (block + 1) * BIN)
                            if lo < hi:
                                hit_regions.add(rid)
                                covered[rid].update(range(lo, hi))
                overlap.update(hit_regions)
                length = read.query_length
                offset = offsets.get(length) if mode == "by_length" else 12
                if not hit_regions or offset is None or length <= offset:
                    continue
                pos = read.get_reference_positions(full_length=True)[-1-offset if read.is_reverse else offset]
                if pos is None:
                    continue
                for rid, left, right, prefix in index.get((chrom, strand, pos // BIN), ()):
                    if left <= pos < right:
                        nt = pos - left if strand == "+" else right - 1 - pos
                        psites[rid, length, (prefix + nt) % 3] += 1
    return overlap, covered, psites


def main(matches=MATCHES, out=None):
    regions, links, index, bounds = load_regions(matches)
    offsets = {int(r["read_length"]): int(r["offset"]) for r in read_rows(OFFSETS)}
    out = out or MODULE / "outputs/03_candidate_region_signal"
    out.mkdir(parents=True, exist_ok=True)
    widths = {rid: sum(b - a for a, b in segments) for (_, _, segments), rid in regions.items()}
    write_rows(out / "regions.tsv", ["region_id", "chrom", "strand", "segments_1based", "length_nt"],
               ((rid, chrom, strand, ";".join(f"{a+1}-{b}" for a, b in segments), widths[rid])
                for (chrom, strand, segments), rid in regions.items()))
    write_rows(out / "region_match_links.tsv", ["region_id", "peptide", "ENSG", "ENST", "frame", "aa_start_1based"], links)
    signals, frame_rows = [], []
    print(f"{len(links)} verified mappings; {len(regions)} unique regions", flush=True)
    for sample in read_rows(SAMPLE_SHEET):
        srr = sample["SRR"]
        print(f"Counting {srr} ({sample['offset_mode']})", flush=True)
        overlap, covered, counts = count_sample(sample, offsets, index, bounds)
        totals = Counter()
        for rid, length in sorted({(rid, length) for rid, length, _ in counts}):
            frames = [counts[rid, length, f] for f in range(3)]
            frame_rows.append((srr, rid, length, *frames))
            totals[rid] += sum(frames)
        for rid, width in widths.items():
            signals.append((srr, rid, sample["offset_mode"], overlap[rid],
                            len(covered[rid]), width, len(covered[rid]) / width, totals[rid]))
    write_rows(out / "candidate_region_signal.tsv",
               ["SRR", "region_id", "offset_mode", "overlapping_reads", "covered_nt", "region_nt", "covered_fraction", "psite_total"], signals)
    write_rows(out / "candidate_region_frames_by_length.tsv",
               ["SRR", "region_id", "read_length", "frame0", "frame1", "frame2"], frame_rows)
    print(f"Done: {out}", flush=True)


if __name__ == "__main__":
    main()
