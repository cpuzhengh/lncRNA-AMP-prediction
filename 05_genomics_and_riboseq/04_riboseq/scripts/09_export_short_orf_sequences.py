"""Export complete ORF translations of at most 50 aa for direct prediction."""
import argparse
import csv
from pathlib import Path

EXPORTS = Path(__file__).resolve().parents[1] / "outputs" / "07_passed_orf_export"
MAX_LENGTH_AA = 50


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("CDS_filtered", "all"), default="CDS_filtered")
    args = parser.parse_args()
    directory = EXPORTS / args.mode

    with (directory / "passed_orfs.csv").open(newline="") as handle:
        sequences = [
            row["amino_acid_sequence"]
            for row in csv.DictReader(handle)
            if 0 < len(row["amino_acid_sequence"]) <= MAX_LENGTH_AA
        ]

    output = directory / "short_orf_full_sequences_max50aa.csv"
    with output.open("w", newline="") as handle:
        csv.writer(handle).writerows([sequence] for sequence in sequences)
    print(f"{args.mode}: {len(sequences)} complete ORF sequences")
    print(output)


if __name__ == "__main__":
    main()
