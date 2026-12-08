"""One-sided frame-0 exact tests with BH correction within each analysis."""
import argparse
import csv
from collections import defaultdict
from math import comb
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"
SIGNAL = OUT / "03_candidate_region_signal"
MIN_PSITES = 10
CDS_MIN_COUNT = 100
CDS_MIN_FRAME0 = 0.5


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def save(path, header, records):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(records)


def main(signal_dir=SIGNAL, dest=OUT / "04_candidate_periodicity"):
    dest.mkdir(exist_ok=True)
    signals = rows(signal_dir / "candidate_region_signal.tsv")
    allowed = set()
    qc = []
    for srr in sorted({r["SRR"] for r in signals}):
        for row in rows(OUT / "02_cds_control" / f"{srr}.cds_frames.tsv"):
            length = int(row["read_length"])
            total = sum(int(row[f"frame{i}"]) for i in range(3))
            proportion = float(row["frame0_fraction"])
            keep = total >= CDS_MIN_COUNT and proportion >= CDS_MIN_FRAME0
            if keep:
                allowed.add((srr, length))
            qc.append((srr, length, total, proportion, keep))
    save(dest / "cds_read_length_rule.tsv", ["SRR", "read_length", "CDS_count", "CDS_frame0_fraction", "selected"], qc)
    counts = defaultdict(lambda: [0, 0, 0])
    for row in rows(signal_dir / "candidate_region_frames_by_length.tsv"):
        srr, rid, length = row["SRR"], row["region_id"], int(row["read_length"])
        modes = ["all"] + (["CDS_filtered"] if (srr, length) in allowed else [])
        for mode in modes:
            for i in range(3):
                counts[mode, srr, rid][i] += int(row[f"frame{i}"])
    for mode in ("all", "CDS_filtered"):
        records, tested = [], []
        for r in signals:
            srr, rid = r["SRR"], r["region_id"]
            frames = counts[mode, srr, rid]
            total = sum(frames)
            status = "no_overlap" if not int(r["overlapping_reads"]) else "no_eligible_psite"
            if total:
                status = "insufficient_psites"
            record = [srr, rid, *frames, total, status, "", ""]
            if total >= MIN_PSITES:
                p = sum(comb(total, k) * 2**(total-k) for k in range(frames[0], total+1)) / 3**total
                record[-2] = p
                tested.append(record)
            records.append(record)
        previous = 1.0
        for rank, record in reversed(list(enumerate(sorted(tested, key=lambda r: r[-2]), 1))):
            previous = min(previous, record[-2] * len(tested) / rank)
            record[-1] = previous
            record[-3] = "passed" if previous <= 0.05 else "tested_not_passed"
        save(dest / f"{mode}.tsv", ["SRR", "region_id", "frame0", "frame1", "frame2",
                                   "psites", "status", "p_value", "BH_q_value"], records)
        print(f"{mode}: {len(tested)} tested, {sum(r[-3] == 'passed' for r in tested)} passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orfs", action="store_true", help="Test the ORF signal tables from step 05")
    if parser.parse_args().orfs:
        main(OUT / "05_locus_orf_signal", OUT / "06_locus_orf_periodicity")
    else:
        main()
