#!/usr/bin/env python3
"""Reproduce the strand audit for peptides excluded from region analysis."""
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

module = Path(__file__).resolve().parent.parent
ribo_dir = Path(os.environ.get("AMP_LNCRNA_RIBOSEQ_DIR", module.parent / "04_riboseq")).expanduser()
ref = Path(os.environ.get("AMP_LNCRNA_REFERENCE_DIR", ribo_dir / "ref")).expanduser().resolve()
gtf = ref / "gencode.v47.annotation.gtf"

def read_tsv(path):
    with (module / path).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))

selected = {
    row["peptide"] for row in read_tsv("outputs/peptide_region_selection.tsv")
}
excluded = defaultdict(list)
for row in read_tsv("inputs/peptide_genomic_matches_50.tsv"):
    if row["genome_translation_verified"].lower() == "true" and row["peptide"] not in selected:
        excluded[row["peptide"]].append(row)
transcripts = {row["ENST"] for rows in excluded.values() for row in rows}
annotation = {}
with gtf.open() as stream:
    for line in stream:
        fields = line.split("\t")
        if len(fields) == 9 and fields[2] == "transcript":
            match = re.search(r'transcript_id "([^"]+)"', fields[8])
            if match and match[1] in transcripts:
                annotation[match[1]] = fields[6]

with (module / "outputs/excluded_peptide_strand_audit.tsv").open("w") as stream:
    writer = csv.writer(stream, delimiter="\t")
    writer.writerow([
        "peptide", "verified_matches", "match_plus_gtf_minus",
        "match_minus_gtf_plus", "same_strand", "missing_gtf",
    ])
    for peptide, rows in sorted(excluded.items()):
        directions = [(row["strand"], annotation.get(row["ENST"])) for row in rows]
        writer.writerow([
            peptide, len(rows), directions.count(("+", "-")), directions.count(("-", "+")),
            sum(hit == annotated for hit, annotated in directions),
            sum(annotated is None for _, annotated in directions),
        ])
