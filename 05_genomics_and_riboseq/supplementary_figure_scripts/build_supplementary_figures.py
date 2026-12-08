"""Draw Supplementary Figs. 9–14 from verified archived results."""
import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
import numpy as np

FIGURE_NAMES = {9: 'genomic_mapping', 10: 'exon_mappability', 11: 'local_conservation', 12: 'ribosome_coverage', 13: 'passing_orfs', 14: 'positional_footprints'}

REVISION = Path(__file__).resolve().parent
OUT = Path(os.environ.get("AMP_LNCRNA_SUPPLEMENT_OUTPUT", REVISION.parent.parent / "runs/supplementary_figures")).expanduser().resolve()
ROOT = REVISION.parent
MAP = ROOT / "candidate_mappings"
CONS = ROOT / "03_sequence_conservation/outputs"
RIBO = ROOT / "04_riboseq/outputs"
FOLLOWUP = ROOT / "04_riboseq/figures_6_7_source_data"
GREEN, BLUE, GREY, ORANGE = "#20766b", "#2b7695", "#a9b5bc", "#b95d37"
FRAME_COLOURS = [BLUE, "#cc983e", "#915777"]
SPECIES = ("chimpanzee", "macaque", "dog", "cow", "mouse", "chicken", "zebrafish")
RUNS = ("Jurkat LTM", "Jurkat CHX", "THP-1", "HBEC mock", "HBEC infected")
SRRS = ("SRR2732970", "SRR2733100", "SRR20106168", "SRR15324714", "SRR15324723")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.titleweight": "bold"})


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="," if path.suffix == ".csv" else "\t"))


def export(fig, number):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"Supplementary_Figure_{number:02}_{FIGURE_NAMES[number]}.{ext}", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def fig9():
    matches = read(MAP / "peptide_genomic_matches_50.tsv")
    counts = (len({r["peptide"] for r in matches}), len(matches),
              len({(r["peptide"], r["ENSG"].split(".")[0]) for r in matches}),
              len({r["ENSG"].split(".")[0] for r in matches}))
    assert counts == (50, 380, 70, 61)
    target = "ENST00000716970.1"
    segments = [r for r in read(MAP / "peptide_genomic_segments_50.tsv") if r["ENST"] == target]
    positions = [(99273391, 99273423), (99277539, 99277544)]
    source_peptide = next(r["peptide"] for r in segments if int(r["start_1based"]) == positions[0][0])
    blocks = [r for r in segments if r["peptide"] == source_peptide]
    assert [(int(r["start_1based"]), int(r["end_1based_inclusive"])) for r in blocks] == positions
    fig, (a,b,c,d) = plt.subplots(4, 1, figsize=(9, 8.1), layout="constrained")
    a.set_axis_off()
    a.set_title("a   Units in the verified genomic mapping", loc="left")
    labels = ("Unique candidate\npeptides", "Verified transcript-\nframe matches",
              "Unique peptide–\ngene associations", "Mapped\nlncRNA loci")
    for x,n,label in zip((.125,.375,.625,.875), counts, labels):
        a.text(x,.64,str(n),ha="center", transform=a.transAxes, fontsize=24, color=GREEN, weight="bold")
        a.text(x,.46,label,ha="center",va="top", transform=a.transAxes, color="#3e535c")
    b.set_axis_off()
    b.set_title("b   An exon-spanning match at ENSG00000293560", loc="left")
    b.plot([.23,.77],[.57,.57],transform=b.transAxes,linestyle="--",color=GREY,zorder=0)
    for left, (start,end) in zip((.09,.63), positions):
        b.add_patch(plt.Rectangle((left,.46),.28,.22,transform=b.transAxes,color=GREEN))
        b.text(left+.14,.57,f"{end-start+1} nt",ha="center",va="center",transform=b.transAxes,color="white")
        b.text(left+.14,.30,f"chr7:{start}–{end}",ha="center",transform=b.transAxes,fontsize=9)
    b.text(.5,.07,"ENST00000716970.1 · plus strand · GRCh38 · exon and intron widths schematic",
           ha="center",transform=b.transAxes,fontsize=9,color="#3e535c")

    candidates = {
        "TFWGWPILKFGRW": "13-42", "WGWPILKFGRWPV": "13-18", "FWKPWAKLFYCLK": "13-25",
        "RKLFKIHQLRIIK": "13-38", "FWPPIIRAVRRIF": "13-45",
    }
    loci = (
        (c, "c   ENSG00000287277 · ENST00000715179.1", "ENST00000715179.1",
         ("TFWGWPILKFGRW", "WGWPILKFGRWPV", "FWKPWAKLFYCLK"), "−", "chr10"),
        (d, "d   ALMS1P1 · ENST00000652439.1", "ENST00000652439.1",
         ("RKLFKIHQLRIIK", "FWPPIIRAVRRIF"), "+", "chr2"),
    )
    for ax, title, transcript, peptides, annotated_strand, chrom in loci:
        hits = {r["peptide"]: r for r in matches if r["ENST"] == transcript}
        coordinates = []
        for peptide in peptides:
            hit = hits[peptide]
            assert hit["genome_translation_verified"] == "True" and hit["n_segments"] == "1"
            block_chrom, span = hit["genomic_segments_1based"].split(":")
            start, end = map(int, span.split("-"))
            assert block_chrom == chrom and end - start + 1 == 3 * len(peptide)
            coordinates.append((peptide, hit["strand"], start, end))
        low = min(start for _, _, start, _ in coordinates)
        high = max(end for _, _, _, end in coordinates)
        padding = (high - low) * .15
        ax.set_title(title, loc="left")
        ax.set_xlim(low-padding, high+padding)
        ax.set_ylim(-.38, 1.65)
        ax.set_yticks([0, 1], [f"− strand", f"+ strand"])
        ax.text(.99,.93,f"Annotated transcript: {annotated_strand} strand",
                transform=ax.transAxes,ha="right",fontsize=9,color="#3e535c")
        for y in (0, 1):
            ax.axhline(y, color=GREY, lw=1, zorder=0)
        for peptide, strand, start, end in coordinates:
            y = 1 if strand == "+" else 0
            # Offset only the second of the two overlapping chr10 intervals vertically.
            stacked = peptide == "WGWPILKFGRWPV"
            level = y - .25 if stacked else y
            colour = BLUE if strand == "+" else ORANGE
            ax.barh(level, end+1-start, left=start, height=.15, color=colour)
            ax.text((start+end)/2, level+(-.14 if stacked else .14), candidates[peptide],
                    ha="center",va="top" if stacked else "bottom",fontsize=9,color=colour)
        ax.ticklabel_format(axis="x",useOffset=False,style="plain")
        ax.set_xlabel(f"GRCh38 {chrom} coordinate (nt)", fontsize=9)
    export(fig,9)


def fig10():
    rows = read(CONS / "exon_retention_matrix.tsv")
    values = [[float(r[species]) for r in rows] for species in SPECIES]
    assert len(rows) == 61
    fig, ax = plt.subplots(figsize=(8.7, 3.65), layout="constrained")
    rng = np.random.default_rng(20)
    for i, vector in enumerate(values, 1):
        ax.scatter(i + rng.uniform(-.12,.12,len(vector)),vector,color=BLUE,s=9,alpha=.38,zorder=2)
    ax.boxplot(values,widths=.47,showfliers=False,medianprops={"color":ORANGE,"linewidth":2},zorder=3)
    ax.set(ylim=(-.04,1.05), ylabel="Fraction of exon records projected",
           title="Per-locus exon mappability across seven vertebrate assemblies")
    ax.set_xticks(range(1,8),[s.capitalize() for s in SPECIES])
    ax.grid(axis="y",alpha=.15)
    export(fig,10)


def fig11():
    observed = read(CONS/"peptide_region_identity.tsv")
    null = {r["peptide"]:r for r in read(CONS/"peptide_region_null_identity.tsv")}
    phy = read(CONS/"peptide_phyloP_host_background.tsv")
    delta = [[float(r[s]) - float(null[r["peptide"]][s]) for r in observed
              if r[s] and null[r["peptide"]][s]] for s in SPECIES]
    assert [len(d) for d in delta] == [29,28,22,19,12,12,9]
    assert len(phy) == 32
    fig, (a,b) = plt.subplots(1,2,figsize=(10.1,3.55),layout="constrained",width_ratios=(1.85,1))
    rng = np.random.default_rng(20)
    for i,d in enumerate(delta,1):
        a.scatter(i + rng.uniform(-.11,.11,len(d)),d,color=BLUE,s=16,alpha=.64)
        a.hlines(np.median(d),i-.26,i+.26,color=ORANGE,linewidth=2,zorder=3)
    a.set_xticks(range(1,8),[f"{s.capitalize()}\nn={len(d)}" for s,d in zip(SPECIES,delta)],rotation=27,ha="right")
    a.set(ylabel="Identity difference",title="a   Candidate minus matched background")
    difference = sorted(float(r["peptide_phyloP_mean"])-float(r["host_exon_phyloP_mean"]) for r in phy)
    b.scatter(range(1,33),difference,color=GREEN,s=19)
    b.set(xlabel="Candidate regions, ranked by difference",ylabel="Mean phyloP difference",
          title="b   Candidate minus host exon")
    for ax in (a,b):
        ax.axhline(0,color="#7c868e",linestyle="--",linewidth=.85)
        ax.grid(axis="y",alpha=.13)
    export(fig,11)


def fig12():
    rows = read(FOLLOWUP/"Table_S6a_original_region_pairs.tsv")
    lookup = {(r["mode"],r["sample"],r["region_id"]):r for r in rows}
    regions = sorted({r["region_id"] for r in rows})
    assert len(regions)==62 and len(lookup)==620
    fig, axes = plt.subplots(2,1,figsize=(10.5,4.1),layout="constrained")
    cmap = ListedColormap(["#e9eff1","#a8b6c0","#7eb8a8","#2e7978","#b95d37"])
    states = ("No same-strand overlap","Overlap, 0 P-sites","1–4 P-sites","5–9 P-sites","≥10 P-sites")
    bounds = BoundaryNorm(np.arange(6)-.5, cmap.N)
    for ax,mode,title in zip(axes,("all","CDS_filtered"),("a   All read lengths","b   CDS-retained lengths")):
        values = []
        for run in RUNS:
            stripe = []
            for region in regions:
                row = lookup[mode,run,region]
                n = int(row["psites"])
                stripe.append(4 if n >= 10 else 3 if n >= 5 else 2 if n else
                              1 if int(row["same_strand_overlapping_reads"]) else 0)
            values.append(stripe)
        region_edges = np.arange(len(regions) + 1) - 0.5
        run_edges = np.arange(len(RUNS) + 1) - 0.5
        plot = ax.pcolormesh(region_edges, run_edges, values, cmap=cmap, norm=bounds, shading="flat")
        ax.invert_yaxis()
        ax.set_yticks(range(5),RUNS)
        ticks = [0,12,19,29,39,49,61]
        ax.set_xticks(ticks,[regions[i] for i in ticks],fontsize=8)
        ax.set_title(title,loc="left")
        ax.tick_params(length=0)
        for side in ("left","bottom"):
            ax.spines[side].set_visible(False)
    bar = fig.colorbar(plot,ax=axes, ticks=range(5),shrink=.92,pad=.02)
    bar.ax.set_yticklabels(states,fontsize=8)
    export(fig,12)


def fig13():
    passed = defaultdict(set)
    for row in read(RIBO/"06_locus_orf_periodicity/CDS_filtered.tsv"):
        if row["status"] == "passed":
            passed[row["region_id"]].add(row["SRR"])
    assert len(passed) == 649
    cohorts = Counter(tuple(name for srr,name in zip(SRRS,RUNS) if srr in group)
                      for group in passed.values())
    ordered = cohorts.most_common()
    loci = read(FOLLOWUP/"Table_S6d_passing_ORFs_by_locus.tsv")
    assert len(loci)==24
    fig,(a,b) = plt.subplots(1,2,figsize=(10.6,6.4),layout="constrained",width_ratios=(.95,1.23))
    bars = a.barh(range(len(ordered)),[n for _,n in ordered],color=BLUE)
    a.set_yticks(range(len(ordered)),[" +\n".join(group) for group,_ in ordered],fontsize=8.3)
    a.bar_label(bars,padding=2)
    a.set(xlabel="Distinct passing ORF regions",title="a   Exact combinations of passing runs",xlim=(0,max(cohorts.values())*1.22))
    coord = np.arange(len(loci))
    b.barh(coord+.18,[int(r["unique_passed_ORFs"]) for r in loci],height=.35,color=GREEN,label="ORF regions")
    b.barh(coord-.18,[int(r["unique_TIS"]) for r in loci],height=.35,color=GREY,label="Unique starts")
    b.set_yticks(coord,[r["ENSG"] for r in loci],fontsize=7.3)
    b.set(xlabel="Count associated with locus",title="b   Distribution across all 24 loci")
    b.legend(loc="lower right",frameon=False,fontsize=8.5)
    for ax in (a,b):
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.14)
    export(fig,13)


def fig14():
    chx = read(FOLLOWUP/"Table_S7d_CHX_positional_Psites.tsv")
    ltm = read(FOLLOWUP/"Table_S7e_LTM_positional_Psites.tsv")
    qc = {r["region_id"]:r for r in read(FOLLOWUP/"Table_S7c_peak_distribution_QC.tsv")}
    fig,axes = plt.subplots(2,2,figsize=(10.2,5.4),layout="constrained",sharey="row")
    for i,rid in enumerate(("R0798","R1885")):
        a,b = axes[:,i]
        frame = [r for r in chx if r["region_id"]==rid]
        start = [r for r in ltm if r["region_id"]==rid]
        assert len(start)==101
        assert sum(int(r["psites"]) for r in start)==int(qc[rid]["LTM_Psites_window"])
        for j,colour in enumerate(FRAME_COLOURS):
            by_frame = [r for r in frame if int(r["frame"])==j]
            a.bar([int(r["ORF_offset_0based"]) for r in by_frame],[int(r["psites"]) for r in by_frame],
                  color=colour,width=.9,label=f"Frame {j}")
        a.set(title=f"{chr(97+i)}   {rid} · CDS-filtered CHX",xlabel="Offset in spliced coding sequence (nt)")
        a.set_xticks([0,10,20,30,40,50])
        a.set_xlim(-2,55)
        if i == 0:
            a.set_ylabel("P-sites")
            a.legend(frameon=False,fontsize=8)
        x=[int(r["offset_from_start"]) for r in start]
        y=[int(r["psites"]) for r in start]
        b.bar(x,y,color=[GREEN if p==0 else GREY for p in x],width=.9)
        peak=int(qc[rid]["LTM_peak_offsets_nt"])
        b.annotate(f"Peak at {peak:+} nt",(peak,max(y)),xytext=(0,4),textcoords="offset points",ha="center",fontsize=8)
        b.set(title=f"{chr(99+i)}   {rid} · Jurkat LTM", xlabel="Genomic offset from start (nt)",xlim=(-51,51),ylim=(0,34))
        b.axvline(0,linestyle=":",color=GREEN,linewidth=.8)
        if i == 0:
            b.set_ylabel("P-sites")
    export(fig,14)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (fig9,fig10,fig11,fig12,fig13,fig14):
        draw()
