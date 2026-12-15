#!/usr/bin/env python3
# Export verified peptide-to-genome hits as the module's annotation table.
import csv
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1]
ROOT = MODULE.parent
MATCHES = ROOT / "candidate_mappings/peptide_genomic_matches_50.tsv"
OUT = MODULE / "outputs/verified_orf_annotations.tsv"

FIELDS = ["peptide", "ENSG", "gene_name", "ENST", "chrom", "strand", "frame",
          "aa_start_1based", "transcript_nt_start_0based", "transcript_nt_end_0based_exclusive",
          "n_segments", "genomic_segments_1based", "genome_translation_verified"]

def main():
    if not MATCHES.is_file():
        raise FileNotFoundError(MATCHES)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    with MATCHES.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row.get("genome_translation_verified", "").lower() == "true":
                kept.append({k: row.get(k, "") for k in FIELDS})
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t")
        w.writeheader(); w.writerows(kept)
    print(f"Verified match rows: {len(kept)}; wrote {OUT}")

if __name__ == "__main__":
    main()
