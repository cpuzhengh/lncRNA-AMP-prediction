#!/usr/bin/env python3
"""
analyze_structural_stability.py —— RMSD / RMSF / 快照 / MM-PBSA（多肽批量 · 顶刊风格版）
=====================================================================
结构：
  每条肽一个体系条目（SYSTEMS），每个体系下挂该肽的三次重复轨迹。
  对每个体系输出：
    Fig_RMSD_<肽名>   三次重复的肽骨架 RMSD 叠加图
    Fig_RMSF_<肽名>   三次重复的逐残基 RMSF 叠加图
    snapshot_<肽名>_<重复>_<时间>ns.pdb  ×3（PyMOL 渲染原料）
  每张图同时存 PDF / SVG / PNG。

用法：
  python3 analyze_structural_stability.py              # 跑所有肽
  python3 analyze_structural_stability.py 13_3      # 只跑一条肽
  python3 analyze_structural_stability.py 13_3 mmpbsa  # 该肽追加 MM/PBSA（需装 gmx_MMPBSA）
"""

import subprocess, sys, os, re, shutil, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==================================================================
# 用户配置区 —— 只需要改这里
# ==================================================================

from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("AMP_LNCRNA_MD_DIR", HERE.parent / "input_data/md")).expanduser().resolve()

SYSTEMS = {
    "13-3": {
        "ndx":   str(DATA_DIR / "13_3_80/gromacs/index.ndx"),            # 【需修改】该肽的索引文件
        "group": "SOLU",                           # 肽的索引组名（已确认）
        "replicates": {                            # 三次重复，各填各的 tpr/xtc
            "seed1": {"tpr": str(DATA_DIR / "13_3/gromacs/prod_500ns.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "13_3/gromacs/prod_500ns.xtc")},  # 【需修改】
            "seed2": {"tpr": str(DATA_DIR / "13_3/gromacs/prod_seed2.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "13_3/gromacs/prod_seed2.xtc")},  # 【需修改】
            "seed3": {"tpr": str(DATA_DIR / "13_3/gromacs/prod_seed3.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "13_3/gromacs/prod_seed3.xtc")},  # 【需修改】
            
        },
    },
    "13-4": {
        "ndx":   str(DATA_DIR / "134/gromacs/index.ndx"),            # 【需修改】
        "group": "SOLU",
        "replicates": {
            "seed1": {"tpr": str(DATA_DIR / "134/gromacs/prod_500ns.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "134/gromacs/prod_500ns.xtc")},  # 【需修改】
            "seed2": {"tpr": str(DATA_DIR / "134/gromacs/prod_seed2.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "134/gromacs/prod_seed2.xtc")},  # 【需修改】
            "seed3": {"tpr": str(DATA_DIR / "134/gromacs/prod_seed3.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "134/gromacs/prod_seed3.xtc")},  # 【需修改】
            
        },
    },
    "13-9": {
        "ndx":   str(DATA_DIR / "139/gromacs/index.ndx"),            # 【需修改】
        "group": "SOLU",
        "replicates": {
            "seed1": {"tpr": str(DATA_DIR / "139/gromacs/prod_500ns.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "139/gromacs/prod_500ns.xtc")},  # 【需修改】
            "seed2": {"tpr": str(DATA_DIR / "139/gromacs/prod_seed2.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "139/gromacs/prod_seed2.xtc")},  # 【需修改】
            "seed3": {"tpr": str(DATA_DIR / "139/gromacs/prod_seed3.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "139/gromacs/prod_seed3.xtc")},  # 【需修改】
            
        },
    },
    "13-14": {
        "ndx":   str(DATA_DIR / "13_14/gromacs/index.ndx"),            # 【需修改】
        "group": "SOLU",
        "replicates": {
            "seed1": {"tpr": str(DATA_DIR / "13_14/gromacs/prod_500ns.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "13_14/gromacs/prod_500ns.xtc")},  # 【需修改】
            "seed2": {"tpr": str(DATA_DIR / "13_14/gromacs/prod_seed2.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "13_14/gromacs/prod_seed2.xtc")},  # 【需修改】
            "seed3": {"tpr": str(DATA_DIR / "13_14/gromacs/prod_seed3.tpr"),   # 【需修改】
                      "xtc": str(DATA_DIR / "13_14/gromacs/prod_seed3.xtc")},  # 【需修改】
            
        },
    },
}

OUTDIR = str(HERE.parent / "runs" / "molecular_dynamics")



# --- RMSF 时间窗（ps）：只对结合后区段平均就设成 300000 / 500000 ---
RMSF_B = None
RMSF_E = None

# --- 快照导出时刻（ns）---
SNAPSHOT_TIMES_NS = [0, 100, 250, 400]   # 想要哪些时刻就填哪些
# 填一个列表即可一次导出多个时间点，例如 [0, 100, 250, 400]

# 快照内容组：按 gmx make_ndx 输出填写编号（本体系 3 = SOLU_MEMB 肽+膜；
# 0 = SOLU 只有肽，别选错——选错导出的快照没有膜）
SNAPSHOT_GROUP = "3"

# --- MM/PBSA（可选）：每条肽用哪条重复算 + 受体组名 ---
MMPBSA_REP = "500ns"
RECEPTOR_GROUP = "MEMB"   # 膜组名（你确认过是 MEMB）


# --- MM/PBSA（可选）：每条肽用哪条重复算 + 受体组名 ---
MMPBSA_REP = "seed1"
RECEPTOR_GROUP = "MEMB"   # 膜组名（你确认过是 MEMB）

# ==================================================================
# 顶刊绘图风格（与 analyze_membrane_geometry.py 一致）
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
WORK = os.path.join(OUTDIR, "rmsd_rmsf")
os.makedirs(WORK, exist_ok=True)
RUN_MMPBSA = "mmpbsa" in sys.argv


def log(msg):
    print(f"[md_figures] {msg}", flush=True)


def run_gmx(args, stdin_text=""):
    r = subprocess.run(["gmx"] + args, input=stdin_text, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        log(f"命令失败: gmx {' '.join(args)}\n{r.stdout[-2000:]}")
        sys.exit(1)
    return r.stdout


def read_index_groups(ndx):
    groups = {}
    with open(ndx) as f:
        idx = 0
        for line in f:
            m = re.match(r"\s*\[\s*(.+?)\s*\]\s*$", line)
            if m:
                groups[m.group(1)] = idx
                idx += 1
    return groups


def center_traj(sys_name, rep, info, ndx, group_no):
    out = os.path.join(WORK, f"centered_{sys_name}_{rep}.xtc")
    if os.path.exists(out):
        return out
    log(f"{sys_name}/{rep}: PBC 校正并居中...")
    run_gmx(["trjconv", "-s", info["tpr"], "-f", info["xtc"], "-n", ndx,
             "-o", out, "-pbc", "mol", "-ur", "compact", "-center"],
            stdin_text=f"{group_no}\n0\n")
    return out


def calc_rmsd(sys_name, rep, info, xtc, ndx, group_no):
    out = os.path.join(WORK, f"rmsd_{sys_name}_{rep}.xvg")
    log(f"{sys_name}/{rep}: 计算 RMSD...")
    run_gmx(["rms", "-s", info["tpr"], "-f", xtc, "-n", ndx,
             "-o", out, "-tu", "ns", "-xvg", "none"],
            stdin_text=f"{group_no}\n{group_no}\n")
    return out


def calc_rmsf(sys_name, rep, info, xtc, ndx, group_no):
    out = os.path.join(WORK, f"rmsf_{sys_name}_{rep}.xvg")
    log(f"{sys_name}/{rep}: 计算 RMSF...")
    args = ["rmsf", "-s", info["tpr"], "-f", xtc, "-n", ndx,
            "-o", out, "-res", "-xvg", "none"]
    if RMSF_B is not None:
        args += ["-b", str(RMSF_B)]
    if RMSF_E is not None:
        args += ["-e", str(RMSF_E)]
    run_gmx(args, stdin_text=f"{group_no}\n{group_no}\n")
    return out


def export_snapshot(sys_name, rep, info, ndx):
    """按 SNAPSHOT_TIMES_NS 列表循环导出多个时间点的快照。"""
    for t in SNAPSHOT_TIMES_NS:
        os.makedirs(os.path.join(OUTDIR, "snapshots"), exist_ok=True)
        out = os.path.join(OUTDIR, "snapshots", f"snapshot_{sys_name}_{rep}_{t}ns.pdb")
        log(f"{sys_name}/{rep}: 导出 {t} ns 快照")
        run_gmx(["trjconv", "-s", info["tpr"], "-f", info["xtc"], "-n", ndx,
                 "-o", out, "-dump", str(t * 1000), "-pbc", "mol"],
                stdin_text=f"{SNAPSHOT_GROUP}\n")


def save_three_ways(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(OUTDIR, f"{name}.{ext}"), dpi=300,
                    bbox_inches="tight")
    log(f"图已输出: {name}.pdf / .svg / .png")


def read_xvg(path):
    return np.loadtxt(path, comments=("#", "@"))


def plot_replicates(xvg_dict, xlabel, ylabel, title, name):
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    style_ax(ax)
    for i, (rep, path) in enumerate(xvg_dict.items()):
        d = read_xvg(path)
        ax.plot(d[:, 0], d[:, 1], color=COLORS[i % len(COLORS)], lw=1.0,
                alpha=0.85, label=rep)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    legend_outside(ax)
    save_three_ways(fig, name)
    plt.close(fig)


def run_mmpbsa(sys_name, cfg, groups, rep):
    exe = shutil.which("gmx_MMPBSA")
    if not exe:
        log("未找到 gmx_MMPBSA。安装：conda install -c conda-forge gmx_mmpbsa ambertools")
        return
    info = cfg["replicates"][rep]
    ndx = cfg["ndx"]
    ini = os.path.join(WORK, "mmpbsa.in")
    with open(ini, "w") as f:
        f.write("&general\n  sys_name=\"AMP-membrane\",\n"
                "  startframe=2000, endframe=10000, interval=10,\n/\n"
                "&gb\n  igb=5, saltcon=0.150,\n/\n")
    out_prefix = os.path.join(OUTDIR, f"mmpbsa_{sys_name}_{rep}")
    log(f"{sys_name}/{rep}: MM/PBSA 计算中（可能要几个小时）...")
    r = subprocess.run(
        [exe, "-O", "-i", ini, "-cs", info["tpr"], "-ci", ndx,
         "-cg", str(groups[RECEPTOR_GROUP]), str(groups[cfg["group"]]),
         "-ct", info["xtc"], "-cp", info["tpr"],
         "-o", f"{out_prefix}.dat", "-e", f"{out_prefix}_energy.csv"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        log(f"{sys_name}: MM/PBSA 失败：\n{r.stdout[-1500:]}")
        return
    csv_path = f"{out_prefix}_energy.csv"
    if os.path.exists(csv_path):
        with open(csv_path) as cf:
            for row in csv.reader(cf):
                if row and "ΔTOTAL" in row[0]:
                    log(f"{sys_name} MM/PBSA 结合自由能 ({rep}): {row[1]} kcal/mol")
                    break


def analyze_system(sys_name, cfg):
    ndx = cfg["ndx"]
    groups = read_index_groups(ndx)
    if cfg["group"] not in groups:
        log(f"!! {sys_name}: 索引里找不到组 '{cfg['group']}'，现有组: {list(groups)}")
        sys.exit(1)
    group_no = groups[cfg["group"]]

    rmsd_xvgs, rmsf_xvgs = {}, {}
    for rep, info in cfg["replicates"].items():
        for key in ("tpr", "xtc"):
            if not os.path.exists(info[key]):
                log(f"!! {sys_name}/{rep}: 文件不存在 {info[key]}")
                sys.exit(1)
        cxtc = center_traj(sys_name, rep, info, ndx, group_no)
        rmsd_xvgs[rep] = calc_rmsd(sys_name, rep, info, cxtc, ndx, group_no)
        rmsf_xvgs[rep] = calc_rmsf(sys_name, rep, info, cxtc, ndx, group_no)
        export_snapshot(sys_name, rep, info, ndx)

    log(f"{sys_name}: 绘图...")
    plot_replicates(rmsd_xvgs, "Time (ns)", "RMSD (nm)",
                    f"Peptide backbone RMSD ({sys_name})",
                    f"Fig_RMSD_{sys_name}")
    plot_replicates(rmsf_xvgs, "Residue", "RMSF (nm)",
                    f"Per-residue RMSF ({sys_name})",
                    f"Fig_RMSF_{sys_name}")

    if RUN_MMPBSA:
        rep = MMPBSA_REP if MMPBSA_REP in cfg["replicates"] else \
            list(cfg["replicates"])[0]
        run_mmpbsa(sys_name, cfg, groups, rep)


def main():
    targets = [a for a in sys.argv[1:] if a != "mmpbsa"] or list(SYSTEMS.keys())
    for name in targets:
        if name not in SYSTEMS:
            log(f"!! 未知体系 '{name}'，SYSTEMS 里有: {list(SYSTEMS.keys())}")
            continue
        analyze_system(name, SYSTEMS[name])
    log(f"全部完成，结果在 {os.path.abspath(OUTDIR)}/")
    log("提示：snapshot_*.pdb 用 PyMOL/VMD 渲染后进文章")


if __name__ == "__main__":
    main()