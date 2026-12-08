#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
chromosome_map_v2.py —— lncRNA基因座染色体分布图（v2）

相对v1的改动：
  1) 配色/形状改为与R版一致：按"出现次数"（异构体命中数 n_transcripts_hit）
     分级 —— 1次=灰蓝圆点, 2次=橙三角, 3次=珊瑚红菱形, >=4次=深紫星形；
  2) 解决标记重合：同一染色体同一链上距离过近的基因座自动扇形错开；
  3) 编码>=2条肽的7个位点自动标注基因名（带引导线，交替上下，不重叠）。

输入（与本脚本同目录）：
  ../gene_level_dedup_50.txt        基因层面去重表（需含 n_peptides, n_transcripts_hit）
  ../transcript_coordinates_50.csv  坐标表（需含 ENSG, chr, start, end, strand）
输出：
  chromosome_distribution_50_v2.png / .pdf
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
plt.rcParams['svg.fonttype'] = 'none'

BASE = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.abspath(os.path.join(BASE, ".."))
OUTDIR = os.path.join(MODULE_DIR, "outputs")
os.makedirs(OUTDIR, exist_ok=True)

# ---------------- 数据 ----------------
g = pd.read_csv(os.path.join(MODULE_DIR, "../candidate_mappings/gene_loci_50.tsv"), sep="\t")
c = pd.read_csv(os.path.join(MODULE_DIR, "../candidate_mappings/transcript_coordinates_50.csv"))
# 注意：必须用GTF注释链（c表）。g表里的strand是肽段命中链，不是基因注释链，弃用。
g = g.drop(columns=["strand"], errors="ignore")
df = g.merge(c[["ENSG", "chr", "start", "end", "strand"]], on="ENSG")
df["occ"] = df["n_transcripts_hit"]
df["cat"] = pd.cut(df["occ"], bins=[0, 1, 2, 3, np.inf],
                   labels=["1", "2", "3", ">=4"]).astype(str)
df["mid"] = (df["start"] + df["end"]) / 2
print(f"载入 {len(df)} 个基因座；出现次数分布: "
      + ", ".join(f"{k}次x{v}" for k, v in df["cat"].value_counts().sort_index().items()))

# ---------------- 核型 ----------------
chrlen = {"chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555,
          "chr5": 181538259, "chr6": 170805979, "chr7": 159345973, "chr8": 145138636,
          "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
          "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345,
          "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
          "chr21": 46709983, "chr22": 50818468, "chrX": 156040895, "chrY": 57227415}
centro = {"chr1": 125000000, "chr2": 98000000, "chr3": 90000000, "chr4": 51000000,
          "chr5": 49000000, "chr6": 60000000, "chr7": 62000000, "chr8": 46000000,
          "chr9": 49000000, "chr10": 42000000, "chr11": 55000000, "chr12": 38000000,
          "chr13": 18000000, "chr14": 19000000, "chr15": 21000000, "chr16": 37000000,
          "chr17": 25000000, "chr18": 19000000, "chr19": 29000000, "chr20": 28100000,
          "chr21": 14000000, "chr22": 16000000, "chrX": 62000000, "chrY": 12500000}
order = ["chr%d" % i for i in range(1, 23)] + ["chrX", "chrY"]
row1, row2 = order[:12], order[12:]

# 与R版一致的分级配色和形状
STYLE = {"1": ("#9AA5B1", "o"), "2": ("#F2A65A", "^"),
         "3": ("#E76F51", "D"), ">=4": ("#6D597A", "*")}

GAP = 0.012          # 染色体间隔（坐标轴比例）
FAN = 0.012          # 重合判定/散开间距（坐标轴比例）
bar_h, y_up, y_dn = 0.13, 0.30, -0.30

fig, axes = plt.subplots(2, 1, figsize=(13, 6.0), dpi=300)
label_jobs = []      # 待标注的多肽位点: (axis, x_frac, y_base, name, n_pep)

for ax, row in zip(axes, [row1, row2]):
    ax.set_xlim(0, 1); ax.set_ylim(-0.72, 0.72); ax.axis("off")
    scale = (0.985 - GAP * (len(row) - 1)) / sum(chrlen[x] for x in row)
    xoff = 0.005
    for chrom in row:
        L = chrlen[chrom]; w = L * scale
        cy = 0.0
        ax.add_patch(FancyBboxPatch((xoff, cy - bar_h / 2), w, bar_h,
                     boxstyle="round,pad=0,rounding_size=0.01",
                     fc="#EFEFEF", ec="#999999", lw=0.6, zorder=1))
        cp = centro[chrom] * scale
        pinch = 0.018
        ax.add_patch(Polygon([[xoff + cp - pinch, cy - bar_h / 2],
                              [xoff + cp + pinch, cy - bar_h / 2],
                              [xoff + cp, cy - bar_h * 0.06]],
                             closed=True, fc="#999999", zorder=2))
        ax.text(xoff + w / 2, cy - bar_h / 2 - 0.03, chrom.replace("chr", ""),
                ha="center", va="top", fontsize=9, fontweight="bold")

        # ---- 该染色体上的点：先算坐标轴比例位置 ----
        sub = df[df["chr"] == chrom]
        if len(sub):
            pts = []
            for _, r in sub.iterrows():
                xf = xoff + r["mid"] * scale
                yb = y_up if r["strand"] == "+" else y_dn   # 链决定面板
                pts.append([xf, yb, r])
            pts.sort(key=lambda p: p[0])

            # ---- 重合检测：同链上间距 < FAN 的点编成一组扇形错开 ----
            for strand_y in (y_up, y_dn):
                group = [p for p in pts if p[1] == strand_y]
                clusters, cur = [], [group[0]] if group else []
                for p in group[1:]:
                    if p[0] - cur[-1][0] < FAN:
                        cur.append(p)
                    else:
                        clusters.append(cur); cur = [p]
                if cur:
                    clusters.append(cur)
                for cl in clusters:
                    k = len(cl)
                    if k > 1:   # 扇形散开（保持组内中点不变）
                        offs = (np.arange(k) - (k - 1) / 2) * FAN
                        for p, dxf in zip(cl, offs):
                            p[0] += dxf
                            p.append(0.045 * (1 if k >= 3 else 0))  # 组内垂直微错
                    for p in cl:
                        xf, yb, r = p[0], p[1], p[2]
                        dy = p[3] if len(p) > 3 else 0.0
                        col, mk = STYLE[r["cat"]]
                        ax.scatter([xf], [yb + dy], s=46, marker=mk, c=col,
                                   zorder=3, edgecolors="white", linewidths=0.4)
                        if int(r["n_peptides"]) >= 2:   # 多肽位点登记标注
                            label_jobs.append((ax, xf, yb + dy,
                                               str(r["gene_name"]), int(r["n_peptides"])))
        xoff += w + GAP

# ---------------- 多肽位点标注（交替上下+引导线，天然防重叠）----------------
by_ax = {}
for job in label_jobs:
    by_ax.setdefault(job[0], []).append(job)
LABEL_W = 0.075    # 估算标注文字宽度（坐标轴比例），小于此间距则换层
LEVELS = [0.32, 0.48]   # 标注高度层（距点）
for ax, jobs in by_ax.items():
    jobs.sort(key=lambda j: j[1])          # 按x排序
    placed = [[] for _ in LEVELS]          # 每层已放置的x
    for a, xf, yb, name, npep in jobs:
        lvl = 0
        while lvl < len(LEVELS) - 1 and \
                any(abs(xf - px) < LABEL_W for px in placed[lvl]):
            lvl += 1
        placed[lvl].append(xf)
        up = yb > 0
        yt = yb + (LEVELS[lvl] if up else -LEVELS[lvl])
        va = "bottom" if up else "top"
        a.plot([xf, xf], [yb, yt], color="#888888", lw=0.5, zorder=2)
        a.text(xf, yt + (0.02 if up else -0.02), name,
               ha="center", va=va, fontsize=6.5, color="#333333", zorder=4)

# ---------------- 图例 ----------------
counts = df["cat"].value_counts().sort_index()
legend_elems = [
    Line2D([0], [0], marker=STYLE[k][1], color="w", markerfacecolor=STYLE[k][0],
           markeredgecolor="white", markersize=9,
           label=f"{k} occurrence" + ("" if counts.get(k, 0) == 1 else "s")
                  + f" (n={counts.get(k, 0)})")
    for k in ["1", "2", "3", ">=4"]]
legend_elems.append(Line2D([0], [0], marker="$\\|$", color="#888888", markersize=8,
                           label="gene name: loci encoding \u22652 peptides"))
axes[0].legend(handles=legend_elems, loc="lower right", frameon=False, fontsize=9,
               bbox_to_anchor=(1.0, 1.02), ncol=5, columnspacing=1.0, handletextpad=0.4)
axes[0].set_title("Genomic distribution of %d lncRNA loci encoding candidate active peptides "
                  "(GENCODE v47, GRCh38.p14)" % len(df), fontsize=11, pad=32)

# ---- 图下备注：解释标记编码方式，审稿人/读者不用回正文找 ----
fig.text(0.03, 0.005,
         "Note: markers above/below each chromosome denote plus-/minus-strand loci. Marker color and shape "
         "indicate the number of supporting transcript isoforms (grey circle = 1, orange triangle = 2, "
         "coral diamond = 3, purple star = \u22654). Closely spaced loci are slightly fanned apart for clarity. "
         "Grey triangles mark the approximate positions of centromeres.",
         ha="left", va="bottom", fontsize=6.5, color="#555555")

plt.subplots_adjust(hspace=0.15, left=0.03, right=0.995, top=0.85, bottom=0.05)
out = os.path.join(OUTDIR, "chromosome_distribution_50")
plt.savefig(out + ".png", dpi=300, bbox_inches="tight")
plt.savefig(out + ".pdf", bbox_inches="tight")
plt.savefig(out + ".svg", bbox_inches="tight")   # 矢量图，Illustrator可直接编辑
print("已生成: " + out + ".png / .pdf / .svg")
