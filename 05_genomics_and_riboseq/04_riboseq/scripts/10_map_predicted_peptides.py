"""Map model intersection peptides to every matching input ORF position."""
import csv
import importlib
from decimal import Decimal

import pysam

export = importlib.import_module("07_export_passed_orfs")
orf_signal = export.orf_signal
OUTPUTS = orf_signal.MODULE / "outputs"
PREDICTIONS = OUTPUTS / "08_orf_model_scores"
SOURCE = OUTPUTS / "07_passed_orf_export/CDS_filtered/passed_orfs.csv"
DEST = OUTPUTS / "09_predicted_peptide_mapping"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def project(orf, start_nt, end_nt):
    """Project a zero-based half-open ORF span to one-based closed intervals."""
    offset = 0
    blocks = []
    for segment in orf["segments_1based"].split(";"):
        left, right = map(int, segment.split("-"))
        length = right - left + 1
        start = max(start_nt - offset, 0)
        end = min(end_nt - offset, length)
        if start < end:
            if orf["strand"] == "+":
                blocks.append((left + start, left + end - 1))
            else:
                blocks.append((right - end + 1, right - start))
        offset += length
    return blocks


def locate(orfs, candidates, full_length, genome):
    matched = set()
    for orf in orfs:
        aa = orf["amino_acid_sequence"]
        windows = [(0, aa)] if full_length else (
            (start, aa[start:start + 13]) for start in range(len(aa) - 12)
        )
        for start, peptide in windows:
            if peptide not in candidates:
                continue
            matched.add(peptide)
            end = start + len(peptide)
            blocks = project(orf, 3 * start, 3 * end)
            chrom, strand = orf["chrom"], orf["strand"]
            pieces = [genome.fetch(chrom, left - 1, right).upper() for left, right in blocks]
            if strand == "-":
                pieces = [piece.translate(orf_signal.COMPLEMENT)[::-1] for piece in pieces]
            nt = "".join(pieces)
            translated = "".join(export.CODONS[nt[i:i + 3]] for i in range(0, len(nt), 3))
            if nt != orf["coding_sequence"][3 * start:3 * end] or translated != peptide:
                raise ValueError(f"Reference sequence mismatch in {orf['region_id']} at aa {start + 1}")
            yield {
                **candidates[peptide],
                **{key: orf[key] for key in ("region_id", "ENSG", "ENST", "chrom", "strand",
                                             "passing_samples", "min_BH_q_value")},
                "orf_aa_start_1based": start + 1,
                "orf_aa_end_1based": end,
                "peptide_genomic_segments_1based": ";".join(
                    f"{chrom}:{left}-{right}" for left, right in blocks
                ),
                "orf_genomic_segments_1based": orf["segments_1based"],
            }
    if candidates.keys() - matched:
        raise ValueError(f"{len(candidates.keys() - matched)} intersection sequences have no ORF match")


def main():
    orfs = read_csv(SOURCE)
    fields = [
        "sequence", "tf_prob", "cnn_prob", "cnn_class", "highest_intersection_threshold",
        "region_id", "ENSG", "ENST", "chrom", "strand", "orf_aa_start_1based", "orf_aa_end_1based",
        "peptide_genomic_segments_1based", "orf_genomic_segments_1based",
        "passing_samples", "min_BH_q_value",
    ]
    DEST.mkdir(parents=True, exist_ok=True)
    with pysam.FastaFile(str(orf_signal.FASTA)) as genome:
        for lane, label, cutoffs in (
            ("13mer", "13mer", ("0.999", "0.9999", "0.99999", "0.999999")),
            ("full_orf", "full_short_orf", ("0.99",)),
        ):
            candidates = {}
            for cutoff in cutoffs:
                path = PREDICTIONS / (
                    f"consensus_{lane}_{cutoff.replace('.', 'p')}.csv"
                )
                for row in read_csv(path):
                    if min(Decimal(row["tf_prob"]), Decimal(row["cnn_prob"])) < Decimal(cutoff):
                        raise ValueError(f"Score below threshold in {path.name}")
                    candidates[row["sequence"]] = {**row, "highest_intersection_threshold": cutoff}
            records = list(locate(orfs, candidates, label == "full_short_orf", genome))
            with (DEST / f"{label}_genomic_locations.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
            print(f"{label}: {len(candidates)} unique sequences, {len(records)} ORF hits")


if __name__ == "__main__":
    main()
