# -*- coding: utf-8 -*-
"""Evaluate the four selection rules on labelled holdout predictions. See --help for input and output options."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# ★ PDF/PS 导出设置：文字保持文本对象（不转曲），TrueType 嵌入，Illustrator 可编辑
# 加在文件顶部 import matplotlib.pyplot 之后：
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'  # SVG 文字保持文本对象，AI 可编辑

# ============================ 配置区 ============================
CONFIG = {
    "csv_path":  "test_predictions.csv",   # 验证集预测结果文件
    "label_col": "label",      # 真实标签列：1=阳性(AMP), 0=阴性
    "pred1_col": "pred1",      # 模型A二分类预测列（若无则用打分列）
    "pred2_col": "pred2",      # 模型B二分类预测列
    "score1_col": "score1",    # 模型A连续打分列（可选）
    "score2_col": "score2",    # 模型B连续打分列（可选）
    "THRESHOLDS": [0.5, 0.999, 0.99999],  # 逐一评估的判定阈值
    "out_metrics": "consensus_metrics_t{}.csv",
    "out_figure":  "consensus_comparison_t{}.png",
    "modelA_name": "CNN",
    "modelB_name": "Transformer",
}
# ================================================================

def wilson_ci(k, n, z=1.959964):
    """Precision 的 Wilson 95% 置信区间（小样本下比正态近似稳健）"""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (center - half, center + half)

def get_scores(df):
    """从 CSV 中取两个模型的连续打分；若没有打分列则返回 None"""
    c = CONFIG
    if c["score1_col"] in df.columns and c["score2_col"] in df.columns:
        return df[c["score1_col"]].values, df[c["score2_col"]].values
    return None

def get_binary_preds(df, thresh):
    c = CONFIG
    scores = get_scores(df)
    if scores is not None:
        s1, s2 = scores
    else:
        s1, s2 = df[c["pred1_col"]].values, df[c["pred2_col"]].values
        return (s1 == 1).astype(int), (s2 == 1).astype(int)
    return (s1 >= thresh).astype(int), (s2 >= thresh).astype(int)

def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    TP = int(np.sum((y_pred == 1) & (y_true == 1)))
    FP = int(np.sum((y_pred == 1) & (y_true == 0)))
    TN = int(np.sum((y_pred == 0) & (y_true == 0)))
    FN = int(np.sum((y_pred == 0) & (y_true == 1)))
    prec = TP / (TP + FP) if TP + FP else np.nan
    rec  = TP / (TP + FN) if TP + FN else np.nan
    spec = TN / (TN + FP) if TN + FP else np.nan
    f1   = 2 * prec * rec / (prec + rec) if prec + rec else np.nan
    acc  = (TP + TN) / len(y_true) if len(y_true) else np.nan
    denom = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc  = (TP * TN - FP * FN) / denom if denom else np.nan
    lo, hi = wilson_ci(TP, TP + FP)
    return dict(TP=TP, FP=FP, TN=TN, FN=FN, Pool=TP + FP,
                Precision=round(prec, 3), PPV_95CI=f"[{lo:.3f}, {hi:.3f}]",
                Recall=round(rec, 3), Specificity=round(spec, 3),
                F1=round(f1, 3), Accuracy=round(acc, 3), MCC=round(mcc, 3))

def run_threshold(df, y, thresh):
    c = CONFIG
    p1, p2 = get_binary_preds(df, thresh)
    strategies = {
        c["modelA_name"]:         p1,
        c["modelB_name"]:         p2,
        "Union (A OR B)":         ((p1 == 1) | (p2 == 1)).astype(int),
        "Intersection (A AND B)": ((p1 == 1) & (p2 == 1)).astype(int),
    }
    rows = {name: compute_metrics(y, pred) for name, pred in strategies.items()}
    table = pd.DataFrame(rows).T

    tag = str(thresh)
    print(f"\n{'='*70}\n阈值 = {thresh}   验证集样本数: {len(df)}"
          f" (阳性 {int(y.sum())} / 阴性 {int((y==0).sum())})\n")
    print(table.to_string())
    small = table["Pool"] < 30
    if small.any():
        print(f"\n注意: {list(table.index[small])} 在该阈值下阳性池 < 30，"
              f"PPV 估计的置信区间会很宽，解读时宜作描述性参考。")
    table.to_csv(c["out_metrics"].format(tag))

    # ---------------- 画图 ----------------
    names = list(strategies.keys())
    short = {"Union (A OR B)": "Union", "Intersection (A AND B)": "Intersection"}
    disp = [short.get(n, n) for n in names]
    metrics = ["Precision", "Recall", "F1"]
    # 低饱和协调配色
    colors = {"Precision": "#78B6C8", "Recall": "#F2D98E", "F1": "#E48578"}
    BAR = "#BEE4E0"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4), dpi=300)

    x = np.arange(len(names)); w = 0.25
    for i, m in enumerate(metrics):
        vals = [rows[n][m] for n in names]
        bars = ax1.bar(x + (i - 1) * w, vals, w, label=m, color=colors[m],
                       edgecolor="white", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=7.8, color="#333333")
    ax1.set_xticks(x); ax1.set_xticklabels(disp, fontsize=9.5)
    ax1.set_ylim(0, 1.15); ax1.set_ylabel("Score", fontsize=10)
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.spines[["top", "right"]].set_visible(False)
    # 面板标置于坐标轴外左上角，不压图形
    ax1.text(-0.07, 1.05, "a", transform=ax1.transAxes, fontsize=12,
             fontweight="bold", va="bottom")
    # 图例置于坐标轴上方右侧，与图形无重叠
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False,
               fontsize=8.5, handlelength=1.2, columnspacing=1.2)

    pool = [rows[n]["Pool"] for n in names]
    prec = [rows[n]["Precision"] for n in names]
    bars = ax2.bar(disp, pool, color=BAR, width=0.55,
                   label="Candidates retained")
    for b, v in zip(bars, pool):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(pool, default=1) * 0.015,
                 str(v), ha="center", va="bottom", fontsize=8.5, color="#555555")
    ax2.set_ylabel("Candidates retained", fontsize=10)
    ax2.set_ylim(0, max(pool, default=1) * 1.35)
    ax2.spines[["top"]].set_visible(False)
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.set_xticklabels(disp, fontsize=9.5)
    ax2.text(-0.07, 1.05, "b", transform=ax2.transAxes, fontsize=12,
             fontweight="bold", va="bottom")

    ax2b = ax2.twinx()
    ax2b.plot(disp, prec, "o-", color="#8C5A52", linewidth=1.6, markersize=5.5,
              markerfacecolor="white", markeredgewidth=1.4, label="Precision (PPV)")
    for i, v in enumerate(prec):
        ax2b.text(i, v + 0.025, f"{v:.2f}", ha="center", fontsize=8.5, color="#8C5A52")
    ax2b.set_ylim(0, 1.25)
    ax2b.set_ylabel("Precision (PPV)", fontsize=10, color="#8C5A52")
    ax2b.tick_params(axis="y", labelsize=8.5, colors="#8C5A52")
    ax2b.spines[["top"]].set_visible(False)
    ax2b.spines["right"].set_color("#8C5A52")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", bbox_to_anchor=(1.0, 1.0),
               ncol=2, frameon=False, fontsize=8.5, handlelength=1.4)

    fig.tight_layout()
    out = c["out_figure"].format(tag)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace('.png', '.pdf'), bbox_inches="tight")
    fig.savefig(out.replace('.png', '.svg'), bbox_inches="tight")
    plt.close(fig)
    print(f"\n图已保存: {out}  指标表已保存: {c['out_metrics'].format(tag)}")

def main():
    runs = Path(__file__).resolve().parents[2] / "runs/benchmark"
    parser = argparse.ArgumentParser(description="Evaluate CNN, Transformer, union and intersection.")
    parser.add_argument("--predictions", type=Path, default=Path(__file__).resolve().with_name("holdout_scores.csv"))
    parser.add_argument("--output-dir", type=Path, default=runs)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    CONFIG["csv_path"] = args.predictions
    for key in ("out_metrics", "out_figure"):
        CONFIG[key] = str(args.output_dir / CONFIG[key])
    df = pd.read_csv(CONFIG["csv_path"])
    y = df[CONFIG["label_col"]].astype(int).values
    for t in CONFIG["THRESHOLDS"]:
        run_threshold(df, y, t)

if __name__ == "__main__":
    main()