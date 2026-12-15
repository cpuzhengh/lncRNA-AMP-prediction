"""Export ORF regions with significant frame-0 enrichment as FASTA and CSV."""
import argparse
import csv
import importlib
from collections import defaultdict
from itertools import product
from textwrap import fill

import pysam

orf_signal = importlib.import_module("05_locus_orf_signal")
read_rows = orf_signal.signal.read_rows
OUTPUTS = orf_signal.MODULE / "outputs"
CODONS = dict(zip(
    map("".join, product("TCAG", repeat=3)),
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
))


def export(mode):
    passing = defaultdict(list)
    for row in read_rows(OUTPUTS / "06_locus_orf_periodicity" / f"{mode}.tsv"):
        if row["status"] == "passed":
            passing[row["region_id"]].append(row)
    signal_dir = OUTPUTS / "05_locus_orf_signal"
    links = defaultdict(list)
    for row in read_rows(signal_dir / "region_match_links.tsv"):
        if row["region_id"] in passing:
            links[row["region_id"]].append(row)

    records = []
    with pysam.FastaFile(str(orf_signal.FASTA)) as genome:
        for row in read_rows(signal_dir / "regions.tsv"):
            rid = row["region_id"]
            if rid not in passing:
                continue
            pieces = []
            for segment in row["segments_1based"].split(";"):
                left, right = map(int, segment.split("-"))
                piece = genome.fetch(row["chrom"], left - 1, right).upper()
                if row["strand"] == "-":
                    piece = piece.translate(orf_signal.COMPLEMENT)[::-1]
                pieces.append(piece)
            nt = "".join(pieces)
            if len(nt) != int(row["length_nt"]) or len(nt) % 3 or not nt.startswith("ATG"):
                raise ValueError(f"{rid}: invalid coding length or start codon")
            aa = "".join(CODONS.get(nt[i:i + 3], "X") for i in range(0, len(nt), 3))
            if "*" in aa or "X" in aa or not links[rid]:
                raise ValueError(f"{rid}: stop or ambiguous codon, or missing annotation")
            evidence = passing[rid]
            records.append({
                **row,
                "length_aa": len(aa),
                "ENSG": ";".join(sorted({link["ENSG"] for link in links[rid]})),
                "ENST": ";".join(sorted({link["ENST"] for link in links[rid]})),
                "passing_samples": ";".join(sorted({hit["SRR"] for hit in evidence})),
                "min_BH_q_value": min(float(hit["BH_q_value"]) for hit in evidence),
                "coding_sequence": nt,
                "amino_acid_sequence": aa,
            })

    if {row["region_id"] for row in records} != passing.keys():
        raise ValueError("Passing region IDs are missing from regions.tsv")
    dest = OUTPUTS / "07_passed_orf_export" / mode
    dest.mkdir(parents=True, exist_ok=True)
    fields = [
        "region_id", "chrom", "strand", "segments_1based", "length_nt", "length_aa",
        "ENSG", "ENST", "passing_samples", "min_BH_q_value",
        "coding_sequence", "amino_acid_sequence",
    ]
    with (dest / "passed_orfs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    for suffix, sequence_field in (("aa", "amino_acid_sequence"), ("nt", "coding_sequence")):
        with (dest / f"passed_orfs_{suffix}.fasta").open("w") as handle:
            for row in records:
                handle.write(f">{row['region_id']}\n{fill(row[sequence_field], width=60)}\n")
    print(f"{mode}: exported {len(records)} ORF regions to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("CDS_filtered", "all"), default="CDS_filtered")
    export(parser.parse_args().mode)
