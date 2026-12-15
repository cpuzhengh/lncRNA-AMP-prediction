#!/usr/bin/env python3
"""
analyze_membrane_geometry.py —— 肽-膜几何分析三合一
======================================
把师兄的三个脚本（get_z / get_angle / get_termini_z）合并成一个，
一次运行对每个体系输出三张图：
  Fig_z_<体系名>     肽质心 Z 随时间（插入深度）
  Fig_theta_<体系名>  肽长轴倾斜角随时间
  Fig_termini_<体系名> N端 / C端 Z 随时间
每张图同时存 PDF / SVG / PNG。

支持多个体系：在下方 SYSTEMS 里按格式加条目即可（你有几条肽就加几条）。
所有需要改路径的地方都集中在 SYSTEMS 配置区。

用法：
  python3 analyze_membrane_geometry.py           # 跑 SYSTEMS 里的所有体系
  python3 analyze_membrane_geometry.py 13_3_1    # 只跑指定体系
"""

import subprocess, sys, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==================================================================
# 用户配置区 —— 只需要改这里
# ==================================================================

# 分析时间窗（单位 ps），默认整条轨迹
T_START = 0
T_END   = 500000

from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("AMP_LNCRNA_MD_DIR", HERE.parent / "input_data/md")).expanduser().resolve()

SYSTEMS = {
    # 体系名（随便起，会用在输出文件名里）:
    #   tpr  生产模拟的 tpr（绝对路径）
    #   xtc  生产轨迹（绝对路径）
    #   ndx  索引文件（绝对路径）
    #   gro  平衡末端的 gro，用于确定膜表面和肽的首尾 Cα（step6.6.gro）
    #   group 肽的索引组名，你确认过的是 "SOLU"
    "13-3": {
        "tpr":   str(DATA_DIR / "13_3/gromacs/prod_500ns.tpr"),      # 【需修改】
        "xtc":   str(DATA_DIR / "13_3/gromacs/prod_500ns.xtc"),      # 【需修改】
        "ndx":   str(DATA_DIR / "13_3/gromacs/index.ndx"),           # 【需修改】
        "gro":   str(DATA_DIR / "13_3/gromacs/step6.6.gro"),         # 【需修改】
        "group": "SOLU",
    },
    "13-4": {
        "tpr":   str(DATA_DIR / "134/gromacs/prod_500ns.tpr"),            # 【需修改】
        "xtc":   str(DATA_DIR / "134/gromacs/prod_500ns.xtc"),            # 【需修改】
        "ndx":   str(DATA_DIR / "134/gromacs/index.ndx"),           # 【需修改】
        "gro":   str(DATA_DIR / "134/gromacs/step6.6.gro"),         # 【需修改】
        "group": "SOLU",
    },
    "13-9": {
        "tpr":   str(DATA_DIR / "139/gromacs/prod_500ns.tpr"),            # 【需修改】
        "xtc":   str(DATA_DIR / "139/gromacs/prod_500ns.xtc"),            # 【需修改】
        "ndx":   str(DATA_DIR / "139/gromacs/index.ndx"),           # 【需修改】
        "gro":   str(DATA_DIR / "139/gromacs/step6.6.gro"),         # 【需修改】
        "group": "SOLU",
    },
    "13-14": {
        "tpr":   str(DATA_DIR / "13_14/gromacs/prod_500ns.tpr"),            # 【需修改】
        "xtc":   str(DATA_DIR / "13_14/gromacs/prod_500ns.xtc"),            # 【需修改】
        "ndx":   str(DATA_DIR / "13_14/gromacs/index.ndx"),           # 【需修改】
        "gro":   str(DATA_DIR / "13_14/gromacs/step6.6.gro"),         # 【需修改】
        "group": "SOLU",
    },
    # 第 3、4 条肽按同样格式往下加
}

OUTDIR = str(HERE.parent / "runs" / "membrane_geometry")   # 结果输出目录（自动创建）



# ==================================================================
# 顶刊绘图风格（Nature/Cell 系惯例）
#   - 无网格线
#   - 只保留左、下两条坐标轴（去上、右边框）
#   - 图例放在图外右侧，永不与数据重合
#   - 16:9 偏宽的横向比例，500 ns 时间轴不拥挤
# ==================================================================

FIG_W, FIG_H = 10, 4.2
COLORS = ["#2166ac", "#b2182b", "#1b7837", "#762a83", "#e08214"]


def style_ax(ax):
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="both", direction="out", length=4, width=1.0,
                   labelsize=10)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.title.set_size(12)


def legend_outside(ax):
    ax.legend(frameon=False, fontsize=10, loc="center left",
              bbox_to_anchor=(1.02, 0.5))


# ==================================================================
# 程序主体
# ==================================================================

os.makedirs(OUTDIR, exist_ok=True)


def log(msg):
    print(f"[md_geometry] {msg}", flush=True)


def run_gmx(args, stdin_text=""):
    r = subprocess.run(["gmx"] + args, input=stdin_text, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        log(f"命令失败: gmx {' '.join(args)}\n{r.stdout[-2000:]}")
        sys.exit(1)
    return r.stdout


def read_index_groups(ndx):
    groups = []
    with open(ndx) as f:
        for line in f:
            m = re.match(r"\s*\[\s*(.+?)\s*\]\s*$", line)
            if m:
                groups.append((m.group(1), len(groups)))
    return groups


def get_membrane_surface_z(gro_file):
    p_z = []
    with open(gro_file) as f:
        for line in f:
            if len(line) < 44:
                continue
            if line[10:15].strip().startswith("P"):
                try:
                    p_z.append(float(line[36:44]))
                except ValueError:
                    pass
    if not p_z:
        log(f"!! {gro_file} 里没有找到磷原子，无法确定膜表面")
        sys.exit(1)
    p_sorted = sorted(p_z)
    gaps = [p_sorted[i+1] - p_sorted[i] for i in range(len(p_sorted) - 1)]
    k = int(np.argmax(gaps))
    thr = (p_sorted[k] + p_sorted[k + 1]) / 2
    return float(np.mean([z for z in p_z if z > thr]))


def get_first_last_ca(gro_file):
    first, last = None, None
    with open(gro_file) as f:
        for line in f:
            if " CA " in line:
                num = int(line.split()[2])
                if first is None:
                    first = num
                last = num
    if first is None:
        log(f"!! {gro_file} 里没找到 Cα 原子")
        sys.exit(1)
    return first, last


def save_three_ways(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(OUTDIR, f"{name}.{ext}"), dpi=300,
                    bbox_inches="tight")
    log(f"图已输出: {name}.pdf / .svg / .png")


def read_xvg(path):
    return np.loadtxt(path, comments=("#", "@"))


def new_fig():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    style_ax(ax)
    return fig, ax


def analyze_system(name, cfg):
    work = os.path.join(OUTDIR, name)
    os.makedirs(work, exist_ok=True)
    groups = read_index_groups(cfg["ndx"])
    group_names = [g[0] for g in groups]
    if cfg["group"] not in group_names:
        log(f"!! 体系 {name}: 索引里找不到组 '{cfg['group']}'，现有组: {group_names}")
        sys.exit(1)
    group_no = group_names.index(cfg["group"])
    n_groups = len(groups)

    surf_z = get_membrane_surface_z(cfg["gro"])
    first_ca, last_ca = get_first_last_ca(cfg["gro"])
    log(f"{name}: 膜上表面 Z = {surf_z:.2f} nm, 首尾CA = {first_ca}/{last_ca}")

    tpr, xtc, ndx = cfg["tpr"], cfg["xtc"], cfg["ndx"]

    # ---- 1. 肽质心 Z ----
    z_xvg = os.path.join(work, "peptide_z.xvg")
    log(f"{name}: 提取肽质心 Z ...")
    run_gmx(["traj", "-s", tpr, "-f", xtc, "-n", ndx, "-ox", z_xvg,
             "-com", "-xvg", "none", "-b", str(T_START), "-e", str(T_END)],
            stdin_text=f"{group_no}\n")

    # ---- 2. 倾斜角 ----
    vec_ndx = os.path.join(work, "vector.ndx")
    run_gmx(["make_ndx", "-f", tpr, "-n", ndx, "-o", vec_ndx],
            stdin_text=f"a {first_ca} | a {last_ca}\nq\n")
    vec_group = None
    with open(vec_ndx) as f:
        for line in f:
            m = re.match(r"\s*\[\s*(.+?)\s*\]\s*$", line)
            if m and m.group(1).startswith("a_"):
                vec_group = m.group(1)
                break
    if vec_group is None:
        vec_group = str(n_groups)
    theta_xvg = os.path.join(work, "theta.xvg")
    log(f"{name}: 计算倾斜角 ...")
    run_gmx(["gangle", "-s", tpr, "-f", xtc, "-n", vec_ndx,
             "-g1", "vector", "-g2", "z", "-oav", theta_xvg,
             "-b", str(T_START), "-e", str(T_END)],
            stdin_text=f"{vec_group}\n")

    # ---- 3. 两端 Cα 的 Z ----
    term_ndx = os.path.join(work, "termini.ndx")
    run_gmx(["make_ndx", "-f", tpr, "-n", ndx, "-o", term_ndx],
            stdin_text=f"a {first_ca}\na {last_ca}\nq\n")
    nterm_no, cterm_no = n_groups, n_groups + 1
    n_xvg = os.path.join(work, "nterm_z.xvg")
    c_xvg = os.path.join(work, "cterm_z.xvg")
    log(f"{name}: 提取 N/C 端 Z ...")
    run_gmx(["traj", "-s", tpr, "-f", xtc, "-n", term_ndx, "-ox", n_xvg,
             "-xvg", "none", "-b", str(T_START), "-e", str(T_END)],
            stdin_text=f"{nterm_no}\n")
    run_gmx(["traj", "-s", tpr, "-f", xtc, "-n", term_ndx, "-ox", c_xvg,
             "-xvg", "none", "-b", str(T_START), "-e", str(T_END)],
            stdin_text=f"{cterm_no}\n")

    # ---- 4. 三张图（无网格、图例外置）----
    zd = read_xvg(z_xvg)
    fig, ax = new_fig()
    ax.plot(zd[:, 0] / 1000, zd[:, 3], color=COLORS[0], lw=0.8,
            alpha=0.9, label="Peptide COM Z")
    ax.axhline(surf_z, color="#b2182b", ls="--", lw=1.2, alpha=0.8,
               label=f"Membrane upper surface (Z = {surf_z:.2f} nm)")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Z coordinate (nm)")
    ax.set_title(f"Peptide–membrane association ({name})")
    legend_outside(ax)
    save_three_ways(fig, f"Fig_z_{name}")
    plt.close(fig)

    td = read_xvg(theta_xvg)
    fig, ax = new_fig()
    ax.plot(td[:, 0] / 1000, td[:, 1], color=COLORS[0], lw=0.8, alpha=0.9)
    ax.axhline(90, color="#b2182b", ls="--", lw=1.2, alpha=0.8,
               label="Horizontal (90°)")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Tilt angle (degrees)")
    ax.set_ylim(0, 180)
    ax.set_yticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_title(f"Peptide tilt angle relative to bilayer normal ({name})",
                 loc="left")
    legend_outside(ax)
    save_three_ways(fig, f"Fig_theta_{name}")
    plt.close(fig)

    nd, cd = read_xvg(n_xvg), read_xvg(c_xvg)
    n = min(len(nd), len(cd))
    fig, ax = new_fig()
    ax.plot(nd[:n, 0] / 1000, nd[:n, 3], color=COLORS[0], lw=0.8, alpha=0.9,
            label="N-terminal CA Z")
    ax.plot(cd[:n, 0] / 1000, cd[:n, 3], color=COLORS[2], lw=0.8, alpha=0.9,
            label="C-terminal CA Z")
    ax.axhline(surf_z, color="#b2182b", ls="--", lw=1.2, alpha=0.8,
               label=f"Membrane upper surface (Z = {surf_z:.2f} nm)")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Z coordinate (nm)")
    ax.set_title(f"Terminus insertion depth ({name})")
    legend_outside(ax)
    save_three_ways(fig, f"Fig_termini_{name}")
    plt.close(fig)


def main():
    targets = sys.argv[1:] or list(SYSTEMS.keys())
    for name in targets:
        if name not in SYSTEMS:
            log(f"!! 未知体系 '{name}'，SYSTEMS 里有: {list(SYSTEMS.keys())}")
            continue
        cfg = SYSTEMS[name]
        for key in ("tpr", "xtc", "ndx", "gro"):
            if not os.path.exists(cfg[key]):
                log(f"!! 体系 {name}: 文件不存在 {cfg[key]}")
                sys.exit(1)
        analyze_system(name, cfg)
    log(f"全部完成，结果在 {os.path.abspath(OUTDIR)}/")


if __name__ == "__main__":
    main()