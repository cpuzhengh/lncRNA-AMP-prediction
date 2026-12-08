
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Window and stride calibration on 100 fixed-seed target intervals in unmodified ORFs.
prepare takes --amp, --orf and --outdir. Use --dedup exact to reproduce the archived fragment set.
analyze reads fragment_intervals.tsv and target_intervals.json from --outdir and probabilities from --scores.
The recall field is the fraction of target intervals with at least 80% coverage by positive fragments.
"""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Nature 双栏图版式：Arial 7 pt，刻度朝内，0.5 pt 轴线
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 5.5,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "lines.linewidth": 0.9,
    "lines.markersize": 2.5,
    "savefig.dpi": 300,
    "svg.fonttype": "none",  # SVG文字保持文本对象，AI可编辑
})

LENGTHS = [12, 13, 15, 18, 20]
STEPS = [1, 3, 5, 7, 9]
COVER_THRESH = 0.80
SEED = 42

# ---------------------------------------------------------------- 文件读写

def read_fasta(path):
    seqs, name, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            elif line:
                buf.append(line.upper())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def write_fasta(seqs, path):
    with open(path, "w") as fh:
        for k, v in seqs.items():
            fh.write(f">{k}\n{v}\n")


def assign_intervals(amps, orfs, seed=SEED):
    """Place one AMP-length interval per original ORF using the fixed seed."""
    rng = random.Random(seed)
    orf_ids = list(orfs)
    records = []
    for k, (amp_id, amp_seq) in enumerate(amps.items()):
        orf_id = orf_ids[k % len(orf_ids)]
        orf_seq = orfs[orf_id]
        pos = rng.randint(0, max(0, len(orf_seq) - len(amp_seq)))
        records.append(dict(amp_id=amp_id, amp_len=len(amp_seq),
                            orf_id=orf_id, insert_pos=pos,
                            amp_seq=amp_seq, orf_seq=orf_seq))
    return records


def tile(seq, L, S):
    for i in range(0, len(seq) - L + 1, S):
        yield i, seq[i:i + L]


def dedup_cdhit(seqs, workdir):
    """调用外部 cd-hit；失败退回内置去重并提示。"""
    inp = os.path.join(workdir, "_all_frags_raw.fasta")
    outp = os.path.join(workdir, "_all_frags_cdhit")
    write_fasta({f"frag{i:07d}": s for i, s in enumerate(seqs)}, inp)
    try:
        subprocess.run(["cd-hit", "-i", inp, "-o", outp, "-c", "0.9",
                        "-n", "5", "-s", "0.9"],
                       check=True, capture_output=True)
        kept = list(read_fasta(outp).values())
        print("  CD-HIT去冗余完成")
        return kept
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("  [warn] 未检测到可用的cd-hit，退回内置完全去重；"
              "本地复现请安装cd-hit: conda install -c bioconda cd-hit")
        return sorted(set(seqs))

# ------------------------------------------------------------------ prepare

def cmd_prepare(args):
    os.makedirs(args.outdir, exist_ok=True)
    amps = read_fasta(args.amp)
    orfs = read_fasta(args.orf)
    print(f"AMP: {len(amps)}条, ORF: {len(orfs)}条")
    records = assign_intervals(amps, orfs)
    lens = sorted(len(r["orf_seq"]) for r in records)
    print(f"参与切割的{len(records)}条ORF长度: min={lens[0]}, "
          f"median={lens[len(lens)//2]}, max={lens[-1]}")

    with open(os.path.join(args.outdir, "target_intervals.json"), "w") as fh:
        json.dump([{k: r[k] for k in ("amp_id", "amp_len", "orf_id",
                                      "insert_pos")} for r in records],
                  fh, indent=1)

    # 25组切割：在原始 ORF 上切割，并记录片段与目标区间的相对坐标
    frag_map = {}   # frag_seq -> list of (L, S, amp_id, amp_len, rel_start, rel_end)
    n_raw = 0
    for L in LENGTHS:
        for S in STEPS:
            for r in records:
                for st, frag in tile(r["orf_seq"], L, S):
                    rs = st - r["insert_pos"]
                    re_ = rs + L
                    if re_ > 0 and rs < r["amp_len"]:   # 与目标区间有重叠
                        frag_map.setdefault(frag, []).append(
                            (L, S, r["amp_id"], r["amp_len"],
                             max(rs, 0), min(re_, r["amp_len"])))
                        n_raw += 1
    print(f"25组切割共产生 {n_raw} 个片段（含重复）")

    uniq = sorted(frag_map) if args.dedup == "exact" else dedup_cdhit(list(frag_map), args.outdir)
    print(f"去冗余后唯一片段: {len(uniq)}条")

    write_fasta({f"frag{i:07d}": s for i, s in enumerate(uniq)},
                os.path.join(args.outdir, "all_frags.fasta"))
    with open(os.path.join(args.outdir, "fragment_intervals.tsv"), "w") as fh:
        fh.write("frag_seq\tlength\tstep\tamp_id\tamp_len\trel_start\trel_end\n")
        for frag, hits in frag_map.items():
            for (L, S, amp_id, alen, rs, re_) in hits:
                fh.write(f"{frag}\t{L}\t{S}\t{amp_id}\t{alen}\t{rs}\t{re_}\n")

    print(f"\n已输出: {args.outdir}/all_frags.fasta, fragment_intervals.tsv, "
          f"target_intervals.json")
    print("下一步请在AMP_Scanner2的conda环境中运行，例如：")
    print(f"  python AMPscanner2.py -i {args.outdir}/all_frags.fasta "
          f"-o {args.outdir}/amp_scanner_out")
    print(f"  python calibrate_windows.py analyze "
          f"--scores {args.outdir}/amp_scanner_out.tsv --outdir {args.outdir}")

# ------------------------------------------------------------------- analyze

def load_scores(path):
    """读取AMP_Scanner2输出，自动识别分隔符与列名。
    兼容列名: Sequence/seq/sequence, Probability of AMP/probability/score..."""
    df = pd.read_csv(path, sep=None, engine="python")
    cols = {c.lower(): c for c in df.columns}
    seq_col = next((cols[c] for c in
                    ("sequence", "seq", "fragment", "frag") if c in cols),
                   df.columns[0])
    # 分数列：优先含"prob"的列（兼容 prediction_probability 等写法），
    # 其次含 score/amp 但排除 class 列
    sc_col = next((cols[c] for c in cols if "prob" in c), None)
    if sc_col is None:
        sc_col = next((cols[c] for c in cols
                       if ("score" in c or "amp" in c) and "class" not in c),
                      df.columns[1])
    scores = {}
    for seq, s in zip(df[seq_col], df[sc_col]):
        try:
            scores[str(seq).strip().upper()] = float(s)
        except (TypeError, ValueError):
            continue
    print(f"读取预测分数: {len(scores)}条 (序列列='{seq_col}', 分数列='{sc_col}')")
    return scores


def covered_frac(intervals, total):
    if not intervals:
        return 0.0
    iv = sorted(intervals)
    merged = [list(iv[0])]
    for s, e in iv[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return min(sum(e - s for s, e in merged), total) / total


CAPTION_EN = (
    "Target-interval recovery across 25 window-length and stride combinations. "
    "Lengths of 100 known AMPs defined intervals placed once in original ORFs (seed 42). "
    "An interval was recovered if fragments scoring at least the prediction threshold "
    "jointly covered at least 80% of its length."
)
CAPTION_ZH = (
    "固定种子 42，在原始 ORF 上按 100 条已知 AMP 的长度确定目标区间。"
    "比较 25 种窗口与步长组合。阳性片段的并集覆盖目标区间至少 80% 时计为找回。"
)


def write_caption(outdir):
    path = os.path.join(outdir, "figure_caption.txt")
    with open(path, "w") as fh:
        fh.write(CAPTION_EN + "\n\n" + CAPTION_ZH + "\n")
    print(f"saved: {path}")


def cmd_analyze(args):
    scores = load_scores(args.scores)
    meta = pd.read_csv(os.path.join(args.outdir, "fragment_intervals.tsv"), sep="\t")
    intervals = Path(args.outdir) / "target_intervals.json"
    if not intervals.exists():
        intervals = intervals.with_name("insert_records.json")  # Legacy output from prepare
    with intervals.open() as handle:
        recs = json.load(handle)
    n_total = len(recs)   # 分母为目标区间数

    # 阳性片段（分数按序列内容匹配）
    meta["score"] = meta["frag_seq"].map(scores)
    n_scored = meta["frag_seq"].map(scores).notna().sum()
    if n_scored == 0:
        sys.exit("没有任何片段匹配到预测分数！请检查AMP_Scanner2输出的"
                 "序列列是否包含all_frags.fasta中的序列。")
    pos = meta[meta["score"] >= args.threshold]
    print(f"分数匹配: {n_scored}/{len(meta)}条片段, "
          f"阳性片段: {len(pos)}条 (阈值={args.threshold})")

    rows = []
    for L in LENGTHS:
        for S in STEPS:
            sub = pos[(pos["length"] == L) & (pos["step"] == S)]
            hits = {amp_id: covered_frac(list(zip(g["rel_start"],
                                                 g["rel_end"])),
                                         g["amp_len"].iloc[0])
                    for amp_id, g in sub.groupby("amp_id")}
            n_hit = sum(1 for v in hits.values() if v >= COVER_THRESH)
            rows.append(dict(length=L, step=S, n_hit=n_hit, n_amp=n_total,
                             recall=n_hit / n_total))
            print(f"  L={L:>2} S={S}: 阳性{len(sub)}条 -> 与目标区间重叠的"
                  f"{len(hits)}条 -> 召回 {n_hit}/{n_total} "
                  f"= {rows[-1]['recall']:.3f}")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.outdir, "interval_recovery.csv")
    df.to_csv(csv_path, index=False)

    piv = df.pivot(index="step", columns="length",
                   values="recall").loc[STEPS, LENGTHS]

    # Nature 双栏幅面 183 mm x 70 mm
    fig = plt.figure(figsize=(7.2, 2.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.45)

    # (a) 召回率热图：步长 x 长度
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(piv.values, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(LENGTHS)))
    ax.set_xticklabels([str(L) for L in LENGTHS])
    ax.set_yticks(range(len(STEPS)))
    ax.set_yticklabels([str(s) for s in STEPS])
    ax.set_xlabel("Fragment length (aa)")
    ax.set_ylabel("Stride")
    ax.text(-0.28, 1.04, "a", transform=ax.transAxes,
            fontsize=8, fontweight="bold")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v > 0.6 else "black", fontsize=5)
    cb = fig.colorbar(im, ax=ax, label="Target-interval recovery", shrink=0.9)
    cb.ax.tick_params(labelsize=5.5, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)

    # (b) 固定长度下召回率随步长的变化
    ax = fig.add_subplot(gs[1])
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(LENGTHS)))
    for L, c in zip(LENGTHS, colors):
        ax.plot(STEPS, piv[L].values, "-o", color=c, label=f"{L} aa")
    ax.set_xticks(STEPS)                    # 固定为 1,3,5,7,9
    ax.set_xticklabels([str(s) for s in STEPS])
    ax.set_xlabel("Stride")
    ax.set_ylabel("Target-interval recovery")
    ax.text(-0.24, 1.04, "b", transform=ax.transAxes,
            fontsize=8, fontweight="bold")
    ax.legend(frameon=False, title="Length", loc="upper right",
              handlelength=1.2, borderaxespad=0.1)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0.5, 9.5)

    # (c) 固定步长下召回率随长度的变化
    ax = fig.add_subplot(gs[2])
    colors = plt.cm.plasma(np.linspace(0, 0.9, len(STEPS)))
    for S, c in zip(STEPS, colors):
        ax.plot(LENGTHS, piv.loc[S].values, "-s", color=c, label=f"{S}")
    ax.set_xticks(LENGTHS)
    ax.set_xticklabels([str(L) for L in LENGTHS])
    ax.set_xlabel("Fragment length (aa)")
    ax.set_ylabel("Target-interval recovery")
    ax.text(-0.24, 1.04, "c", transform=ax.transAxes,
            fontsize=8, fontweight="bold")
    ax.legend(frameon=False, title="Stride", loc="upper right",
              handlelength=1.2, borderaxespad=0.1)
    ax.set_ylim(0, 1.02)

    fig.tight_layout()
    png_path = os.path.join(args.outdir, "tiling_sweep_heatmap.png")
    pdf_path = os.path.join(args.outdir, "tiling_sweep_heatmap.pdf")
    svg_path = os.path.join(args.outdir, "tiling_sweep_heatmap.svg")
    fig.savefig(png_path)
    fig.savefig(pdf_path)      # 矢量图供排版
    fig.savefig(svg_path)      # SVG矢量图，AI可编辑
    print(f"saved: {csv_path}\nsaved: {png_path}\nsaved: {pdf_path}\nsaved: {svg_path}")
    write_caption(args.outdir)

    best = df.loc[df["recall"].idxmax()]
    print(f"最优组合: L={int(best['length'])}, S={int(best['step'])}, "
          f"recall={best['recall']:.3f}")

# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="AMP tiling parameter sweep")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare", help="阶段一：切割+去冗余，输出待预测文件")
    p1.add_argument("--amp", required=True, help="100条已知AMP fasta")
    p1.add_argument("--orf", required=True, help="预测ORF fasta")
    p1.add_argument("--outdir", required=True)
    p1.add_argument("--dedup", choices=("auto", "exact"), default="auto",
                    help="exact matches the archived calibration. auto tries CD-HIT with exact fallback.")

    p2 = sub.add_parser("analyze", help="阶段二：读预测分数，算召回率并出图")
    p2.add_argument("--scores", required=True, help="AMP_Scanner2输出文件 (csv/tsv)")
    p2.add_argument("--outdir", required=True)
    p2.add_argument("--threshold", type=float, default=0.5,
                    help="阳性判定阈值，默认0.5（AMP_Scanner2默认阈值）")

    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    else:
        cmd_analyze(args)


if __name__ == "__main__":
    main()