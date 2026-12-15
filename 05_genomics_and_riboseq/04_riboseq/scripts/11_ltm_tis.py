"""Quantify LTM P-sites around unique ORF starts and annotate model hits."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import importlib

signal = importlib.import_module("03_candidate_region_signal")
OUT = signal.MODULE / "outputs"
SRR = "SRR2732970"


def annotate(source, dest, starts, metrics):
    with source.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [{**row, **metrics[starts[row["region_id"]]]} for row in reader]
        fields = reader.fieldnames + list(next(iter(metrics.values())))
    with dest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()
    window = args.window
    if window < 1:
        parser.error("--window must be positive")

    starts = {}
    index = defaultdict(set)
    for row in signal.read_rows(OUT / "05_locus_orf_signal/regions.tsv"):
        left, right = map(int, row["segments_1based"].split(";")[0].split("-"))
        strand = row["strand"]
        key = row["chrom"], strand, (left if strand == "+" else right) - 1
        starts[row["region_id"]] = key
    passed = {r["region_id"] for r in signal.read_rows(
        OUT / "06_locus_orf_periodicity/CDS_filtered.tsv") if r["status"] == "passed"}
    starts = {rid: starts[rid] for rid in sorted(passed)}
    for chrom, strand, pos in starts.values():
        index[chrom, strand].add(pos)
    ordered = {key: sorted(values) for key, values in index.items()}
    counts = {key: Counter() for key in set(starts.values())}
    offsets = {int(r["read_length"]): int(r["offset"]) for r in signal.read_rows(signal.OFFSETS)}
    sample = next(r for r in signal.read_rows(signal.SAMPLE_SHEET) if r["SRR"] == SRR)

    with signal.pysam.AlignmentFile(str(signal.DATA_DIR / sample["bam"]), "rb") as bam:
        for chrom in sorted({key[0] for key in ordered}):
            print(f"Counting {SRR} {chrom}", flush=True)
            for read in bam.fetch(chrom):
                if (read.is_unmapped or read.is_secondary or read.is_supplementary
                        or read.is_qcfail or not read.has_tag("NH") or read.get_tag("NH") != 1):
                    continue
                offset = offsets.get(read.query_length)
                if offset is None or read.query_length <= offset:
                    continue
                strand = "-" if read.is_reverse else "+"
                pos = read.get_reference_positions(full_length=True)[-1-offset if read.is_reverse else offset]
                if pos is None:
                    continue
                anchors = ordered.get((chrom, strand), ())
                lo = bisect_left(anchors, pos - window)
                hi = bisect_right(anchors, pos + window)
                for start in anchors[lo:hi]:
                    distance = pos - start if strand == "+" else start - pos
                    counts[chrom, strand, start][distance] += 1

    dest = OUT / "10_ltm_tis"
    dest.mkdir(parents=True, exist_ok=True)
    regions = defaultdict(list)
    for rid, key in starts.items():
        regions[key].append(rid)
    metrics = {}
    aggregate = Counter()
    total_zero = sum(profile[0] for profile in counts.values())
    for key, profile in sorted(counts.items()):
        chrom, strand, start = key
        total = sum(profile.values())
        anchors = ordered[chrom, strand]
        neighbors = bisect_right(anchors, start + 2 * window) - bisect_left(anchors, start - 2 * window) - 1
        metrics[key] = {
            "ltm_tis_id": f"{chrom}:{start + 1}:{strand}",
            "ltm_tis_1based": start + 1,
            "ltm_psites_0nt": profile[0],
            "ltm_psites_window": total,
            "ltm_signal": "at_start" if profile[0] else ("window_only" if total else "no_window_psites"),
            "ltm_overlapping_windows": neighbors,
            "ltm_zero_peak_fraction": profile[0] / total_zero if total_zero else 0,
        }
        aggregate.update(profile)
    fields = ["chrom", "strand", "region_ids", *next(iter(metrics.values()))]
    signal.write_rows(dest / "tis_counts.tsv", fields, (
        (chrom, strand, ";".join(regions[key]), *metrics[key].values())
        for key in metrics for chrom, strand, _ in [key]
    ))
    distances = range(-window, window + 1)
    cds = Counter()
    for row in signal.read_rows(OUT / f"02_cds_control/{SRR}.start_profile.tsv"):
        cds[int(row["distance_nt"])] += int(row["counts"])
    signal.write_rows(dest / "metagene.tsv", ["distance_nt", "orf_psites", "cds_control_psites"], (
        (d, aggregate[d], cds.get(d, "NA")) for d in distances
    ))
    for label in ("13mer", "full_short_orf"):
        annotate(OUT / "09_predicted_peptide_mapping" / f"{label}_genomic_locations.csv",
                 dest / f"{label}_with_ltm_tis.csv", starts, metrics)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    for ax, title, profile in zip(axes, ("Candidate ORF starts", "Known CDS controls"), (aggregate, cds)):
        ax.plot(list(distances), [profile.get(d, float("nan")) if profile is cds
                                 else profile[d] for d in distances])
        ax.axvline(0, color="gray", linestyle="--")
        ax.set_title(title)
        ax.set_ylabel("P-site counts")
    axes[-1].set_xlabel("Strand-oriented genomic distance from start (nt)")
    fig.tight_layout()
    fig.savefig(dest / "metagene.png", dpi=200)
    plt.close(fig)
    print(f"{len(starts)} ORF regions, {len(metrics)} unique starts; {total_zero} assignments at 0 nt")


if __name__ == "__main__":
    main()
