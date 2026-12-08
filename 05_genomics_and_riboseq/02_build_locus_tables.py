#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build gene-level and genomic-coordinate tables from peptide→transcript hits.

Use --matches, --gtf and --output-dir to select inputs and output location.
"""
import argparse
import csv
import os
import re
from collections import defaultdict
from pathlib import Path




def attrs(text):
    return dict(re.findall(r'([\w]+) "([^"]*)"', text))


def base_id(value):
    return value.split(".", 1)[0]


BASE = Path(__file__).resolve().parent
RIBO_DIR = BASE / "04_riboseq"
REF = Path(os.environ.get("AMP_LNCRNA_REFERENCE_DIR", Path(os.environ.get("AMP_LNCRNA_RIBOSEQ_DIR", RIBO_DIR)) / "ref")).expanduser().resolve()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, default=BASE / "candidate_mappings/peptide_genomic_matches_50.tsv")
    parser.add_argument("--gtf", type=Path, default=REF / "gencode.v47.annotation.gtf")
    parser.add_argument("--output-dir", type=Path, default=BASE / "candidate_mappings")
    args = parser.parse_args()
    MATCH_FILE = args.matches.expanduser().resolve()
    GTF_FILE = args.gtf.expanduser().resolve()
    OUTDIR = args.output_dir.expanduser().resolve()
    if not MATCH_FILE.is_file():
        raise FileNotFoundError(f"Match table not found: {MATCH_FILE}")
    if not GTF_FILE.is_file():
        raise FileNotFoundError(f"GENCODE GTF not found: {GTF_FILE}")
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # Keep all distinct peptide/ENST associations. Drop exact duplicate rows.
    by_gene = defaultdict(lambda: {"peptides": set(), "transcripts": set(),
                                  "tx_peptide_counts": defaultdict(set), "rows": []})
    with MATCH_FILE.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        required = {"peptide", "ENST", "ENSG"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Expected tab-separated columns {sorted(required)} in {MATCH_FILE}")
        seen = set()
        for row in reader:
            if not row.get("ENSG") or row["ENSG"] == "NA" or not row.get("ENST") or row["ENST"] == "NA":
                continue
            key = (row["peptide"].strip(), row["ENST"].strip(), base_id(row["ENSG"].strip()))
            if key in seen:
                continue
            seen.add(key)
            pep, tx, gene = key
            rec = by_gene[gene]
            rec["peptides"].add(pep)
            rec["transcripts"].add(tx)
            rec["tx_peptide_counts"][tx].add(pep)
            rec["rows"].append(row)

    # Coordinates and annotation chain come from GTF gene features, not the
    # strand field in the six-frame peptide matching table.
    genes_gtf = {}
    transcript_names = {}
    with GTF_FILE.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) != 9:
                continue
            a = attrs(f[8])
            # The genomic match TSV has no transcript_name column. Recover it
            # from the corresponding GENCODE v47 transcript feature.
            if f[2] == "transcript":
                tx_id = a.get("transcript_id", "")
                tx_name = a.get("transcript_name", "")
                if tx_id and tx_name:
                    transcript_names[tx_id] = tx_name
                continue
            if f[2] != "gene":
                continue
            gid = a.get("gene_id", "")
            if not gid:
                continue
            genes_gtf[base_id(gid)] = {
                "ENSG": gid, "chr": f[0], "start": int(f[3]), "end": int(f[4]),
                "strand": f[6], "gene_type": a.get("gene_type", a.get("gene_biotype", "")),
                "gene_name": a.get("gene_name", "")
            }

    gene_path = OUTDIR / "gene_loci_50.tsv"
    coord_path = OUTDIR / "transcript_coordinates_50.csv"
    gene_fields = ["ENSG", "gene_name", "ENST", "transcript_name", "strand", "hits",
                   "n_peptides", "n_transcripts_hit", "peptides"]
    coord_fields = ["ENSG", "gene_name", "ENST", "transcript_name", "strand", "hits",
                    "n_peptides", "n_transcripts_hit", "peptides", "ENSG_base", "chr",
                    "start", "end", "gene_type", "gene_name_gtf"]

    gene_rows, coord_rows, missing = [], [], []
    for gene in sorted(by_gene):
        rec = by_gene[gene]
        if gene not in genes_gtf:
            missing.append(gene)
            continue
        # Representative transcript: most distinct candidate peptides; tie-break lexically.
        tx = sorted(rec["tx_peptide_counts"], key=lambda t: (-len(rec["tx_peptide_counts"][t]), t))[0]
        selected = next((r for r in rec["rows"] if r["ENST"] == tx), rec["rows"][0])
        peptide_list = ";".join(sorted(rec["peptides"]))
        locus = genes_gtf[gene]
        row = {
            "ENSG": locus["ENSG"], "gene_name": locus["gene_name"] or selected.get("gene_name", ""),
            "ENST": tx, "transcript_name": selected.get("transcript_name", "") or transcript_names.get(tx, ""),
            "strand": locus["strand"], "hits": len(rec["peptides"]),
            "n_peptides": len(rec["peptides"]), "n_transcripts_hit": len(rec["transcripts"]),
            "peptides": peptide_list,
        }
        gene_rows.append(row)
        coord_rows.append({**row, "ENSG_base": gene, "chr": locus["chr"],
                           "start": locus["start"], "end": locus["end"],
                           "gene_type": locus["gene_type"], "gene_name_gtf": locus["gene_name"]})

    with gene_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=gene_fields, delimiter="\t")
        w.writeheader(); w.writerows(gene_rows)
    with coord_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=coord_fields)
        w.writeheader(); w.writerows(coord_rows)

    assoc = sum(len(v["peptides"]) for v in by_gene.values())
    print(f"Unique peptide-ENST-gene records: {sum(len(v['rows']) for v in by_gene.values())}")
    print(f"Peptide-gene associations: {assoc}")
    print(f"Genes with matches and GTF gene features: {len(gene_rows)}")
    print(f"Wrote: {gene_path}")
    print(f"Wrote: {coord_path}")
    if missing:
        print("WARNING: genes absent from GTF gene features: " + ",".join(missing))
    print("Check expected project totals (report reference: 70 associations, 61 loci); do not plot if totals differ.")


if __name__ == "__main__":
    main()
