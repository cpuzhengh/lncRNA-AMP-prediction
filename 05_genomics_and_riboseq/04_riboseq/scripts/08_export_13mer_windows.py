"""Export overlapping 13-aa windows as a headerless single-column CSV."""
import argparse
import csv
from pathlib import Path

EXPORTS = Path(__file__).resolve().parents[1] / "outputs" / "07_passed_orf_export"
WINDOW_SIZE = 13


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("CDS_filtered", "all"), default="CDS_filtered")
    parser.add_argument("--max-orf-aa", type=int, help="Maximum full ORF length, inclusive")
    args = parser.parse_args()
    if args.max_orf_aa is not None and args.max_orf_aa < 1:
        parser.error("--max-orf-aa must be positive")
    directory = EXPORTS / args.mode
    source = directory / "passed_orfs.csv"
    with source.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        records = list(reader)

    suffix = ""
    if args.max_orf_aa is not None:
        suffix = f"_max{args.max_orf_aa}aa"
        records = [
            row for row in records
            if len(row["amino_acid_sequence"]) <= args.max_orf_aa
        ]
        with (directory / f"passed_orfs{suffix}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    output = directory / f"orf_13mer_stride1{suffix}.csv"
    sequences = [row["amino_acid_sequence"] for row in records]

    count = 0
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        for sequence in sequences:
            for start in range(len(sequence) - WINDOW_SIZE + 1):
                writer.writerow([sequence[start:start + WINDOW_SIZE]])
                count += 1
    short = sum(len(sequence) < WINDOW_SIZE for sequence in sequences)
    print(f"{args.mode}: {count} windows from {len(sequences)} ORF regions ({short} shorter than 13 aa)")
    print(output)


if __name__ == "__main__":
    main()
