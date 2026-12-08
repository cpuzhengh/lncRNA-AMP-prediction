# -*- coding: utf-8 -*-
"""Plot holdout PPV and counts for Fig. 1d. See --help for input and output options."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# ★ 字体：Arial 优先，缺失时回退 Liberation Sans（与 Arial 度量一致）
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'

runs = Path(__file__).resolve().parents[2] / "runs/benchmark"
parser = argparse.ArgumentParser(description="Plot the threshold and precision trade-off.")
parser.add_argument("--predictions", type=Path, default=Path(__file__).resolve().with_name("holdout_scores.csv"))
parser.add_argument("--output-dir", type=Path, default=runs)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
CSV = args.predictions
OUT = args.output_dir / "Fig1d_threshold_tradeoff"

df = pd.read_csv(CSV)
y = df["label"].values
s1, s2 = df["score1"].values, df["score2"].values

# 阈值网格：0.5–0.99 线性 + 0.99–0.99999 对数密集（高分段变化剧烈）
ts = np.concatenate([np.linspace(0.5, 0.9, 60),
                     np.linspace(0.9, 0.99, 60),
                     1 - np.logspace(-3, -5.2, 60)])
ts = np.unique(ts)


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


names = ["CNN", "Transformer", "Union", "Intersection"]
curves = {r: {"ppv": [], "lo": [], "hi": [], "pool": []} for r in names}
for t in ts:
    p1, p2 = s1 >= t, s2 >= t
    for nm, p in zip(names, [p1, p2, p1 | p2, p1 & p2]):
        tp = int((p & (y == 1)).sum())
        fp = int((p & (y == 0)).sum())
        lo, hi = wilson(tp, tp + fp)
        curves[nm]["ppv"].append(tp / (tp + fp) if tp + fp else np.nan)
        curves[nm]["lo"].append(lo)
        curves[nm]["hi"].append(hi)
        curves[nm]["pool"].append(tp + fp)

# x 轴用 -log10(1-t) 变换，否则所有动作都挤在 0.99 右边看不见
x = -np.log10(1 - ts)
colors = {"CNN": "#6baed6", "Transformer": "#fdd05f",
          "Union": "#8c8c8c", "Intersection": "#cb4c4c"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
for nm in names:
    axes[0].plot(x, curves[nm]["ppv"], color=colors[nm], lw=2, label=nm)
    axes[0].fill_between(x, curves[nm]["lo"], curves[nm]["hi"],
                         color=colors[nm], alpha=0.15)
axes[0].set_xlabel("Decision threshold  t", fontsize=10)
axes[0].set_ylabel("PPV (Wilson 95% CI)", fontsize=10)
axes[0].set_title("a", loc="left", fontweight="bold")
axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

for nm in names:
    axes[1].plot(x, curves[nm]["pool"], color=colors[nm], lw=2, label=nm)
axes[1].set_xlabel("Decision threshold  t", fontsize=10)
axes[1].set_ylabel("Candidates retained (n)", fontsize=10)
axes[1].set_title("b", loc="left", fontweight="bold")
axes[1].legend(frameon=False, fontsize=8.5)

ticks = [0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999]
for ax in axes:
    ax.set_xticks(-np.log10(1 - np.array(ticks)))
    ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=9)
    ax.axvline(-np.log10(1 - 0.999), color="#cb4c4c", ls="--", lw=1, alpha=0.6)

fig.tight_layout()
for ext in ["png", "pdf", "svg"]:
    fig.savefig(f"{OUT}.{ext}", bbox_inches="tight")
plt.close(fig)

# 终端自检：三个操作点的交集规则数字应与 Suppl. Table 1 完全一致
print(f"图已保存: {OUT}.png/.pdf/.svg\n")
print("三个操作点自检（Intersection 规则，应等于 Suppl. Table 1 末行）:")
for t in [0.5, 0.999, 0.99999]:
    p = (s1 >= t) & (s2 >= t)
    tp = int((p & (y == 1)).sum())
    fp = int((p & (y == 0)).sum())
    fn = int((~p & (y == 1)).sum())
    print(f"  t={t:<8g} pool={tp + fp:<5d} PPV={tp / (tp + fp):.3f} "
          f"recall={tp / (tp + fn):.3f}")