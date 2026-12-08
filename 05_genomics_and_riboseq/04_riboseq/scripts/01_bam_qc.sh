#!/usr/bin/env bash
set -euo pipefail
module=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
data_dir=${AMP_LNCRNA_RIBOSEQ_DIR:-"$module"}
sample_sheet=${AMP_LNCRNA_SAMPLE_SHEET:-"$module/samples.tsv"}
command -v samtools >/dev/null || { echo 'samtools is required' >&2; exit 1; }
out="$module/outputs/01_bam_qc"
mkdir -p "$out"
samtools --version > "$out/samtools_version.txt"
while IFS=$'\t' read -r srr gse condition offset_mode bam; do
    [[ "$bam" = /* ]] || bam="$data_dir/$bam"
    test -s "$bam.bai"
    echo "Checking $srr ($gse, $condition, $offset_mode)"
    samtools quickcheck -v "$bam"
    samtools view -H "$bam" > "$out/$srr.header.sam"
    samtools idxstats "$bam" > "$out/$srr.idxstats.tsv"
    samtools flagstat "$bam" > "$out/$srr.flagstat.txt"
    {
        printf 'read_length\tprimary_mapped_reads\n'
        samtools view -F 2308 "$bam" |
            awk '$10 != "*" {count[length($10)]++} END {for (n in count) print n "\t" count[n]}' |
            sort -n
    } > "$out/$srr.read_lengths.tsv"
done < <(tail -n +2 "$sample_sheet")
