"""Prepare manuscript panels from the original archived ORF analysis."""
from collections import Counter, defaultdict
import csv
import os
from importlib import import_module
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pysam

HERE = Path(__file__).resolve().parent
RIBO = HERE.parent
ROOT = RIBO.parent.parent
DEST = Path(os.environ.get("AMP_LNCRNA_FIG67_OUTPUT", ROOT / "runs/figures_6_7")).expanduser().resolve()
DATA = RIBO / "outputs"
sys.dont_write_bytecode = True
sys.path.insert(0, str(RIBO / "scripts"))
export = import_module("07_export_passed_orfs")

RUNS = {
    "SRR2732970": "Jurkat LTM", "SRR2733100": "Jurkat CHX", "SRR20106168": "THP-1",
    "SRR15324714": "HBEC mock", "SRR15324723": "HBEC infected",
}
LTM, CHX = tuple(RUNS)[:2]
MODES = {"all": "All lengths", "CDS_filtered": "CDS-filtered"}
REP = ("R0798", "R1885")
REGION_STATES = ("no_overlap", "no_eligible_psite", "insufficient_psites", "tested_not_passed", "passed")
FRAMES = ("#237991", "#d59447", "#8c5577")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def read(path, sep="\t"):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=sep))


def save_table(name, rows):
    with (DEST / name).open("w", newline="") as handle:
        w = csv.DictWriter(handle, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def figure(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(DEST / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)


def intervals(text):
    return [tuple(map(int, block.split("-"))) for block in text.split(";")]


def ordered_positions(blocks, strand):
    return [p for a, b in blocks
            for p in (range(a, b + 1) if strand == "+" else range(b, a - 1, -1))]


def base_gene(ensg):
    return ensg.split(".")[0]


def join(items):
    return ";".join(sorted(set(items)))


def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)


def fig6(passed, starts):
    cohorts, detail, candidates, frames = [], [], [], []
    cover = {(r["SRR"], r["region_id"]): r for r in read(DATA / "03_candidate_region_signal/candidate_region_signal.tsv")}
    for mode in MODES:
        original = read(DATA / f"04_candidate_periodicity/{mode}.tsv")
        for r in original:
            raw = cover[r["SRR"], r["region_id"]]
            detail.append({"mode": mode, "sample": RUNS[r["SRR"]], **r,
                           "same_strand_overlapping_reads": raw["overlapping_reads"],
                           "covered_nt_all_lengths": raw["covered_nt"],
                           "covered_fraction_all_lengths": raw["covered_fraction"]})
        whole = read(DATA / f"06_locus_orf_periodicity/{mode}.tsv")
        for sample in (*RUNS, "ALL"):
            original_set = [r for r in original if sample == "ALL" or r["SRR"] == sample]
            counts = Counter(r["status"] for r in original_set)
            candidates.append({"mode": mode, "SRR": sample, "sample": RUNS.get(sample, "All runs"),
                               "sample_region_pairs": len(original_set),
                               "same_strand_overlap": len(original_set) - counts["no_overlap"],
                               **{k: counts[k] for k in REGION_STATES},
                               "with_eligible_psite": sum(int(r["psites"]) > 0 for r in original_set),
                               "tested": sum(bool(r["p_value"]) for r in original_set)})
            cohort = [r for r in whole if sample == "ALL" or r["SRR"] == sample]
            yes = {r["region_id"] for r in cohort if r["status"] == "passed"}
            cohorts.append({"mode": mode, "SRR": sample, "sample": RUNS.get(sample, "All runs"),
                            "pairs_screened": len(cohort),
                            "pairs_with_psite": sum(int(r["psites"]) > 0 for r in cohort),
                            "pairs_tested": sum(bool(r["p_value"]) for r in cohort),
                            "pairs_passed": sum(r["status"] == "passed" for r in cohort),
                            "unique_orf_regions_passed": len(yes),
                            "passing_loci_CDS_filtered": len({base_gene(g) for rid in yes
                                                              for g in passed[rid]["ENSG"].split(";")}) if mode == "CDS_filtered" else "NA",
                            "passing_TIS_CDS_filtered": len({starts[rid]["ltm_tis_id"] for rid in yes})
                            if mode == "CDS_filtered" else "NA"})
    for sample, name in RUNS.items():
        n = Counter()
        for r in read(DATA / f"02_cds_control/{sample}.cds_frames.tsv"):
            for i in range(3):
                n[i] += int(r[f"frame{i}"])
        frames.append({"SRR": sample, "sample": name, **{f"frame{i}": n[i] for i in range(3)},
                       "frame0_fraction": n[0] / sum(n.values())})
    genes = defaultdict(set)
    for rid, row in passed.items():
        for gene in row["ENSG"].split(";"):
            genes[base_gene(gene)].add(rid)
    gene_rows = [{"ENSG": gene, "unique_passed_ORFs": len(ids),
                  "unique_TIS": len({starts[r]["ltm_tis_id"] for r in ids}),
                  **{f"{s}_passed_ORFs": sum(s in passed[r]["passing_samples"].split(";") for r in ids)
                     for s in RUNS}, "region_ids": join(ids)}
                 for gene, ids in sorted(genes.items(), key=lambda p: (-len(p[1]), p[0]))]
    tis_rows = []
    for row in sorted({r["ltm_tis_id"]: r for r in starts.values()}.values(), key=lambda r: r["ltm_tis_id"]):
        ids = row["region_ids"].split(";")
        tis_rows.append({**row, "n_orfs": len(ids), "ENSG": join(base_gene(g) for i in ids for g in passed[i]["ENSG"].split(";")),
                         **{f"{s}_passed_ORFs": sum(s in passed[i]["passing_samples"].split(";") for i in ids) for s in RUNS}})
    for name, rows in (("Table_S6a_original_region_pairs.tsv", detail),
                       ("Table_S6b_original_region_summary.tsv", candidates),
                       ("Table_S6c_complete_ORF_screen.tsv", cohorts),
                       ("Table_S6d_passing_ORFs_by_locus.tsv", gene_rows),
                       ("Table_S6e_passing_ORFs_by_TIS.tsv", tis_rows),
                       ("Table_S6f_known_CDS_frames.tsv", frames)):
        save_table(name, rows)
    totals = [r for r in cohorts if r["SRR"] == "ALL"]
    assert [(r["pairs_tested"], r["pairs_passed"], r["unique_orf_regions_passed"]) for r in totals] == [
        (2498, 1115, 730), (1904, 999, 649)]
    assert len(cover) == 310 and len(passed) == 649 and len(tis_rows) == 169 and len(genes) == 24

    fig, axs = plt.subplots(2, 3, figsize=(12.2, 7.7), layout="constrained")
    a, b, c, d, e, f = axs.flat
    panels = ("Known-CDS frame preference", "Original intervals · coverage and testing",
              "Complete-ORF screen", "Passing ORFs by run", "Top loci with passing ORFs",
              "LTM coverage at unique starts")
    for i, (ax, title) in enumerate(zip(axs.flat, panels)):
        ax.set_title(f"{chr(97+i)}  {title}", loc="left", fontweight="bold", pad=10)
    names = list(RUNS.values())
    x = np.arange(5)
    y = [100 * r["frame0_fraction"] for r in frames]
    a.barh(x, y, color="#237991")
    a.set_yticks(x, names)
    a.invert_yaxis()
    a.axvline(100/3, ls="--", color="#5f6970", lw=1)
    a.bar_label(a.containers[0], fmt="%.1f%%", padding=2, fontsize=8)
    a.set(xlabel="P-sites in frame 0 (%)", xlim=(0, 80))

    mat = np.array([[r["no_overlap"], r["no_eligible_psite"], r["insufficient_psites"], r["tested"]]
                    for r in candidates if r["SRR"] != "ALL"])
    b.imshow(np.log1p(mat), aspect="auto", cmap="Blues", vmin=0, vmax=np.log1p(65))
    for (i, j), n in np.ndenumerate(mat):
        b.text(j, i, str(n), ha="center", va="center", color="white" if n >= 30 else "#233246", fontsize=8)
    b.set_xticks(range(4), ("No overlap", "No P-site", "1–9", "Tested"), fontsize=8)
    b.set_yticks(range(10), [f"{name} · {mode}" for mode in ("all", "CDS") for name in names], fontsize=7)
    b.axhline(4.5, color="#768592", lw=1)
    b.tick_params(length=0)
    b.set_xlabel("Sample–region pairs")

    metrics = ("pairs_tested", "pairs_passed", "unique_orf_regions_passed")
    x = np.arange(len(metrics))
    for j, row in enumerate(totals):
        bars = c.bar(x + (-0.18 if j == 0 else 0.18), [row[m] for m in metrics], width=0.34,
                     color=("#9fb8ca", "#237991")[j], label=MODES[row["mode"]])
        c.bar_label(bars, labels=[f"{row[m]:,}" for m in metrics], fontsize=7.5, padding=2)
    c.set_xticks(x, ("Tested\npairs", "Passing\npairs", "Passing\nregions"))
    c.set_ylim(0, 3100)
    c.legend(frameon=False, fontsize=8, loc="upper right")
    c.set_ylabel("Count")

    byrun = [r for r in cohorts if r["mode"] == "CDS_filtered" and r["SRR"] != "ALL"]
    y = np.arange(5)
    d.barh(y, [r["unique_orf_regions_passed"] for r in byrun], color="#237991")
    d.set_yticks(y, names)
    d.invert_yaxis()
    d.bar_label(d.containers[0], padding=3)
    d.set(xlabel="Passing regions within each run", xlim=(0, 445))
    top = gene_rows[:6]
    y = np.arange(len(top))
    e.barh(y, [r["unique_passed_ORFs"] for r in top], color="#47728b")
    e.set_yticks(y, [r["ENSG"] for r in top], fontsize=8)
    e.invert_yaxis()
    e.bar_label(e.containers[0], padding=3)
    e.set(xlabel="Passing regions linked to locus", xlim=(0, 120))

    start_counts = Counter(r["ltm_signal"] for r in tis_rows)
    f.barh(range(3), [start_counts[k] for k in ("at_start", "window_only", "no_window_psites")],
           color=("#237991", "#87a8b9", "#bdc9d0"))
    f.set_yticks(range(3), ("P-site at 0 nt", "Elsewhere in window only", "No window P-site"), fontsize=8)
    f.invert_yaxis()
    f.bar_label(f.containers[0], padding=3)
    f.set(xlabel="Unique starts (n = 169)", xlim=(0, 70))
    figure(fig, "Figure_06_ribosome_coverage")
    return cohorts, gene_rows


def annotation(selected):
    tx_map = {min(r["ENST"].split(";")): rid for rid, r in selected.items()}
    tx_exons, cds = defaultdict(list), []
    loci = {r["chrom"]: r for r in selected.values()}
    with export.orf_signal.GTF.open() as handle:
        for line in handle:
            chrom = line.split("\t", 1)[0]
            if chrom not in loci:
                continue
            _, _, feature, lo, hi, _, strand, _, attrs = line.rstrip("\n").split("\t", 8)
            region = loci[chrom]
            if feature == "exon":
                for tx in tx_map:
                    if f'transcript_id "{tx}"' in attrs:
                        tx_exons[tx_map[tx]].append((int(lo), int(hi)))
            elif feature == "CDS" and strand == region["strand"]:
                start = int(region["ltm_tis_1based"])
                spans = intervals(region["orf_genomic_segments_1based"])
                spans.append((start-50, start+50))
                block = int(lo), int(hi)
                if any(overlap(block, x) for x in spans):
                    ids = dict(re.findall(r'(gene_id|transcript_id) "([^"]+)"', attrs))
                    cds.append((region["region_id"], chrom, strand, block, ids))
    return {rid: (tx, sorted(tx_exons[rid], reverse=selected[rid]["strand"] == "-"))
            for tx, rid in tx_map.items()}, cds


def plot_counts(sample, row, span, offsets, permitted):
    chrom, strand = row["chrom"], row["strand"]
    counts = Counter()
    with pysam.AlignmentFile(str(export.orf_signal.signal.DATA_DIR / sample["bam"]), "rb") as bam:
        for read in bam.fetch(chrom, span[0] - 1, span[1]):
            if (read.is_unmapped or read.is_secondary or read.is_supplementary or read.is_qcfail
                    or read.is_reverse != (strand == "-")
                    or not read.has_tag("NH") or read.get_tag("NH") != 1):
                continue
            length = read.query_length
            off = offsets.get(length)
            if off is None or length <= off or (permitted is not None and length not in permitted):
                continue
            p = read.get_reference_positions(full_length=True)[-1-off if strand == "-" else off]
            if p is not None and span[0] <= p + 1 <= span[1]:
                counts[p + 1] += 1
    return counts


def local_tracks(short, period):
    selected = {rid: short[rid] for rid in REP}
    features, cds = annotation(selected)
    qc, peaks, cdsrows, chxrows, ltmrows, track = [], [], [], [], [], {}
    samples = {r["SRR"]: r for r in read(export.orf_signal.signal.SAMPLE_SHEET)}
    offsets = {int(r["read_length"]): int(r["offset"]) for r in read(export.orf_signal.signal.OFFSETS)}
    permitted = {int(r["read_length"]) for r in read(DATA / "06_locus_orf_periodicity/cds_read_length_rule.tsv")
                 if r["SRR"] == CHX and r["selected"] == "True"}
    with pysam.FastaFile(str(export.orf_signal.FASTA)) as genome:
        for rid, row in selected.items():
            chrom, strand = row["chrom"], row["strand"]
            blocks = intervals(row["orf_genomic_segments_1based"])
            positions = ordered_positions(blocks, strand)
            start = int(row["ltm_tis_1based"])
            tx, exons = features[rid]
            tx_positions = ordered_positions(exons, strand)
            i = tx_positions.index(start)
            assert tx_positions[i:i+len(positions)] == positions, f"Splice mismatch for {rid}"
            next_bases = tx_positions[i+len(positions):i+len(positions)+3]
            def bases(coords):
                sequence = "".join(genome.fetch(chrom, p-1, p).upper() for p in coords)
                return sequence if strand == "+" else sequence.translate(export.orf_signal.COMPLEMENT)
            nt, stop = bases(positions), bases(next_bases)
            assert len(next_bases) == 3 and nt[:3] == "ATG" and stop in export.orf_signal.STOPS
            assert "".join(export.CODONS[nt[j:j+3]] for j in range(0,len(nt),3)) == row["sequence"]
            counts = plot_counts(samples[CHX], row, (min(positions), max(positions)), offsets, permitted)
            chx_counts = [counts[p] for p in positions]
            frames = [sum(chx_counts[j::3]) for j in range(3)]
            assert frames == [int(period[CHX, rid][f"frame{j}"]) for j in range(3)]
            ltm = plot_counts(samples[LTM], row, (start-50, start+50), offsets, None)
            ltm_counts = [ltm[start+d if strand == "+" else start-d] for d in range(-50,51)]
            assert ltm_counts[50] == int(row["ltm_psites_0nt"]) and sum(ltm_counts) == int(row["ltm_psites_window"])
            peaks.append({"region_id": rid, "CHX_frame0_total": frames[0],
                          "CHX_Psites_0nt": chx_counts[0],
                          "CHX_frame0_excluding_0nt": frames[0] - chx_counts[0],
                          "CHX_all_frames_excluding_0nt": sum(chx_counts) - chx_counts[0],
                          "LTM_Psites_0nt": ltm_counts[50],
                          "LTM_Psites_window": sum(ltm_counts), "LTM_peak_count": max(ltm_counts),
                          "LTM_peak_offsets_nt": ";".join(str(d) for d,n in enumerate(ltm_counts,-50)
                                                         if n == max(ltm_counts))})
            for j, (p, n) in enumerate(zip(positions, chx_counts)):
                chxrows.append({"region_id": rid, "SRR": CHX, "chrom": chrom, "strand": strand,
                                "pos_1based": p, "ORF_offset_0based": j, "frame": j%3, "psites": n})
            for d, n in enumerate(ltm_counts, -50):
                ltmrows.append({"region_id": rid, "SRR": LTM, "chrom": chrom, "strand": strand,
                                "pos_1based": start+d if strand == "+" else start-d,
                                "offset_from_start": d, "psites": n})
            overlaps = [(block, ids) for r, _, _, block, ids in cds if r == rid]
            relevant_exons = [e for e in exons if any(overlap(e, x) for x in blocks)]
            for index, (b, a) in enumerate(zip(blocks, relevant_exons), 1):
                assert overlap(b,a) == b[1]-b[0]+1
                qc.append({"region_id": rid, "transcript": tx, "ENSG": row["ENSG"], "chrom": chrom,
                           "strand": strand, "coding_segment_number": index,
                           "exon_start_1based": a[0], "exon_end_1based": a[1],
                           "ORF_segment_start": b[0], "ORF_segment_end": b[1],
                           "start_codon": nt[:3], "downstream_stop_excluded_from_ORF": stop,
                           "translation_verified": True,
                           "same_strand_CDS_features_overlapping_ORF": sum(any(overlap(x,c) for x in blocks) for c,_ in overlaps),
                           "same_strand_CDS_features_overlapping_LTM_window": sum(bool(overlap((start-50,start+50),c)) for c,_ in overlaps),
                           "other_same_strand_TIS_windows_overlapping": row["ltm_overlapping_windows"]})
            for block, ids in overlaps:
                cdsrows.append({"region_id": rid, "chrom": chrom, "strand": strand, "CDS_start": block[0],
                                "CDS_end": block[1], **ids,
                                "ORF_overlap_nt": sum(overlap(block,x) for x in blocks),
                                "LTM_window_overlap_nt": overlap(block,(start-50,start+50))})
            track[rid] = (tx, blocks, relevant_exons, strand, chx_counts, ltm_counts, frames)
    save_table("Table_S7b_locus_annotation_QC.tsv", qc)
    save_table("Table_S7c_peak_distribution_QC.tsv", peaks)
    if cdsrows:
        save_table("additional_same_strand_CDS_overlaps.tsv", cdsrows)
    save_table("Table_S7d_CHX_positional_Psites.tsv", chxrows)
    save_table("Table_S7e_LTM_positional_Psites.tsv", ltmrows)
    return track, qc


def representative_axes(fig, slot, rid, row, track, letter, chx_max, ltm_max):
    tx, blocks, exons, strand, chx, ltm, frames = track[rid]
    sub = slot.subgridspec(3, 1, height_ratios=(1.15, 1.45, 1.9), hspace=0.24)
    model = fig.add_subplot(sub[0])
    psite = fig.add_subplot(sub[1], sharex=model)
    init = fig.add_subplot(sub[2])
    model.set_title(f"{letter}  {rid} · {base_gene(row['ENSG'])} · {len(row['sequence'])} aa", loc="left", fontweight="bold")
    block_widths = [hi-lo+1 for lo,hi in blocks]
    # Plot the ORF-bearing parts of the two exons at nucleotide scale with a fixed inter-exon gap.
    cursor, positions = 0, []
    for i, ((a,b),(lo,hi), width) in enumerate(zip(blocks, exons, block_widths)):
        five = min(12, a-lo if strand == "+" else hi-b)
        three = min(12, hi-b if strand == "+" else a-lo)
        start = cursor + five
        model.add_patch(Rectangle((cursor,0.27), five+width+three, 0.45, facecolor="#d7e1e9", edgecolor="#849bad"))
        model.add_patch(Rectangle((start,0.37), width, 0.25, facecolor="#237991", edgecolor="none"))
        model.text(cursor+(five+width+three)/2, 0.07, f"ORF-bearing exon {i+1}", ha="center", fontsize=7)
        positions.extend(start+j+0.5 for j in range(width))
        end = start+width+three
        if i < len(blocks)-1:
            model.plot([end, end+8], [0.5,0.5], color="#7b8a94", ls="--", lw=1.2)
        cursor = end + 8
    model.set(xlim=(-1,cursor-7), ylim=(0,1.3))
    model.text(0.01,0.86,f"{tx} · {row['chrom']} ({strand}) · 5′ → 3′",
               transform=model.transAxes, fontsize=7.4)
    model.text(0.99,0.86,"ORF in teal", transform=model.transAxes, ha="right", fontsize=7, color="#237991")
    model.axis("off")

    for j in range(3):
        psite.bar(positions[j::3], chx[j::3], width=0.84, color=FRAMES[j], label=f"F{j}")
    psite.axvline(positions[0], ls=":", color="#6c777e", lw=1, alpha=0.85)
    psite.set(ylabel="CHX P-sites", ylim=(0,chx_max*1.32))
    psite.tick_params(axis="x", bottom=False, labelbottom=False)
    psite.legend(frameon=False, loc="upper right", ncol=3, fontsize=7)
    psite.text(0.01,0.87,f"F0 / F1 / F2: {' / '.join(map(str,frames))}", transform=psite.transAxes, fontsize=7.5)

    init.bar(range(-50,51), ltm, color=["#b65e3a" if i==0 else "#7095ad" for i in range(-50,51)], width=0.95)
    init.axvline(0, ls="--", color="#b65e3a", lw=1, alpha=0.85)
    init.set(xlim=(-52,52), ylim=(0,ltm_max*1.28), ylabel="LTM P-sites",
             xlabel="Genomic distance from ATG first base (nt)")
    init.text(0.98,0.89,f"0 nt: {ltm[50]}   |   Window total: {sum(ltm)}",
              transform=init.transAxes, ha="right", fontsize=7.5)
    peak_offset = ltm.index(max(ltm)) - 50
    init.text(peak_offset, max(ltm) + 0.8, f"{peak_offset:+d} nt", ha="center", va="bottom", fontsize=7)


def fig7(short, period, track):
    table = []
    pair_order = ("R0798","R1863","R1885","R1886")
    for rid in pair_order:
        s = short[rid]
        for sample in RUNS:
            p = period[sample,rid]
            table.append({"region_id": rid, "ENSG": s["ENSG"], "sequence": s["sequence"],
                          "length_aa":len(s["sequence"]), "sample": RUNS[sample], **p,
                          "TIS_ID_Jurkat_LTM":s["ltm_tis_id"],
                          "LTM_psites_at_0nt":s["ltm_psites_0nt"] if sample==LTM else "NA",
                          "LTM_psites_in_window":s["ltm_psites_window"] if sample==LTM else "NA",
                          "shared_TIS_with": {"R1863":"R1886", "R1886":"R1863"}.get(rid,"NA"),
                          "synthesis": "Synthesized; MIC pending" if rid in REP else "Outside this synthesis batch"})
    save_table("Table_S7a_four_short_ORFs_by_sample.tsv", table)
    current = read(DATA / "10_ltm_tis/metagene.tsv")
    save_table("Table_S7f_aggregate_LTM_profile.tsv", current)
    score_dir = DATA / "08_orf_model_scores"
    thresholds = ("0p999", "0p9999", "0p99999", "0p999999")
    counts = [len(read(score_dir / f"consensus_13mer_{t}.csv", ","))
              for t in thresholds]
    assert counts == [200,48,15,1] and len(short) == 4
    fig = plt.figure(figsize=(10.6,8.7), layout="constrained")
    grid = fig.add_gridspec(2,2,height_ratios=(1,1.95))
    a, b = fig.add_subplot(grid[0,0]), fig.add_subplot(grid[0,1])
    bars = a.bar(range(5), counts + [len(short)], color=["#237991"]*4+["#b65e3a"])
    a.set(yscale="log", ylim=(0.8,400), ylabel="Unique sequences (log scale)", xlabel="Threshold in both AMP models")
    a.set_xticks(range(5), tuple(f">{t.replace('p','.')}" for t in thresholds) + (">0.99\nFull ORF",), fontsize=8)
    a.bar_label(bars, padding=2, fontsize=8)
    a.set_title("a  Dual-model consensus", loc="left", fontweight="bold")
    for key,label,color in (("orf_psites","169 ORF starts","#237991"),
                            ("cds_control_psites","Known CDS starts","#b65e3a")):
        points=[(int(r["distance_nt"]),int(r[key])) for r in current if r[key] != "NA"]
        peak=max(n for _,n in points)
        b.plot([d for d,_ in points],[n/peak for _,n in points], label=label, color=color)
    b.axvline(0, color="#757e84", ls="--", lw=0.9)
    b.set(xlabel="Genomic distance from start (nt)", ylabel="Fraction of each profile maximum", xlim=(-50,50))
    b.set_title("b  Jurkat LTM start profiles", loc="left", fontweight="bold")
    b.legend(frameon=False, fontsize=8)
    chx_max = max(max(t[4]) for t in track.values())
    ltm_max = max(max(t[5]) for t in track.values())
    for i, rid in enumerate(REP):
        representative_axes(fig,grid[1,i],rid,short[rid],track,f"{chr(99+i)}",chx_max,ltm_max)
    figure(fig,"Figure_07_orf_evidence")


def main():
    passed = {r["region_id"]:r for r in read(DATA / "07_passed_orf_export/CDS_filtered/passed_orfs.csv", ",")}
    starts = {rid:r for r in read(DATA / "10_ltm_tis/tis_counts.tsv") for rid in r["region_ids"].split(";")}
    assert passed.keys() == starts.keys()
    fig6(passed, starts)
    short = {r["region_id"]:r for r in read(DATA / "10_ltm_tis/full_short_orf_with_ltm_tis.csv", ",")}
    period = {(r["SRR"],r["region_id"]):r for r in read(DATA / "06_locus_orf_periodicity/CDS_filtered.tsv")
              if r["region_id"] in short}
    track, qc = local_tracks(short, period)
    fig7(short,period,track)
    for rid in REP:
        print(rid, track[rid][0], track[rid][-1], track[rid][5][50], sum(track[rid][5]))
        print([r for r in qc if r["region_id"] == rid][0])


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    main()
