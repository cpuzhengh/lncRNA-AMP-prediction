#!/usr/bin/env python3
# GTEx 组织表达分析（最终版，与投稿图一致）
#  - 数据源: GTEx v11 官方整表（~10MB，一次下载本地筛选，不依赖 API）
#  - 图样式: YlOrRd 暖色阶, log10(TPM+1), 顶部组织系统色条+图例, 多肽基因座红色加粗
# 输入: gene_list.txt（每行一个ENSG，可带版本号）
#       可选 gene_names.txt（两列: ENSG_base <tab> 基因名，有则显示符号）
# 产物: gtex_median_expression.csv + Fig_gtex_heatmap.svg/.pdf/.png
import os
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['axes.grid'] = False
plt.rcParams['svg.fonttype'] = 'none'
import matplotlib.patches as mpatches

MODULE = Path(__file__).resolve().parents[1]
PROJECT = MODULE.parent.parent
OUTDIR = MODULE / 'outputs'
LOCUS_TABLE = MODULE / 'inputs/transcript_coordinates_50.csv'
F = MODULE / 'inputs/gtex_v11_median_tpm.csv.gz'
OUTDIR.mkdir(parents=True, exist_ok=True)
if not LOCUS_TABLE.is_file():
    raise FileNotFoundError(f'61-locus input table missing: {LOCUS_TABLE}')
if not F.is_file():
    raise FileNotFoundError(f'GTEx v11 median TPM table missing: {F}')

loci = pd.read_csv(LOCUS_TABLE)
genes = list(dict.fromkeys(loci['ENSG_base'].astype(str).str.split('.').str[0]))
print('查询基因:', len(genes))

df = pd.read_csv(F, compression='gzip', index_col=0)
df.index = df.index.str.split('.').str[0]
sub = df[df.index.isin(genes)].drop(columns=['gene'], errors='ignore')
missing = sorted(set(genes) - set(sub.index))
print(f'GTEx v11 表中覆盖 {len(sub)}/{len(genes)}；未覆盖 {len(missing)} 个（这些ID未出现在当前median TPM表中: {missing}）')
sub.to_csv(OUTDIR / 'gtex_median_expression_v11.csv')

# 可选: 基因名映射
gn = dict(zip(loci['ENSG_base'].astype(str).str.split('.').str[0], loci['gene_name'].fillna('').astype(str)))

# 多肽基因座（≥2条肽；按项目固定，可改）
MULTI = set(loci.loc[pd.to_numeric(loci['n_peptides'], errors='coerce') >= 2,
                     'ENSG_base'].astype(str).str.split('.').str[0])

# 组织 → 器官系统（名称, 颜色, 匹配规则）——与投稿图一致
SYS = [
 ('Brain', '#1f77b4', lambda t: t.startswith('Brain') or 'Spinal_cord' in t),
 ('Testis', '#aec7e8', lambda t: t == 'Testis'),
 ('Muscle/Heart', '#ff7f0e', lambda t: t.startswith('Muscle') or t.startswith('Heart')),
 ('Adipose', '#ffbb78', lambda t: t.startswith('Adipose')),
 ('Blood/Immune', '#2ca02c', lambda t: any(k in t for k in
      ['Whole_Blood','Spleen','Lymphoid','Lymphocytes','Bone_Marrow','Thymus','Tonsil','Appendix','Peyers'])),
 ('Vasculature', '#98df8a', lambda t: t.startswith('Artery') or t.startswith('Aorta')),
 ('GI tract', '#d62728', lambda t: any(t.startswith(k) for k in
      ['Esophagus','Stomach','Colon','Small_Intestine','Sigmoid','Duodenum'])),
 ('Liver', '#ff9896', lambda t: t.startswith('Liver')),
 ('Lung', '#9467bd', lambda t: t == 'Lung'),
 ('Skin', '#c5b0d5', lambda t: t.startswith('Skin')),
 ('Nerve', '#8c564b', lambda t: t.startswith('Nerve')),
 ('Kidney', '#c49c94', lambda t: t.startswith('Kidney')),
 ('Endocrine', '#e377c2', lambda t: t in ['Adrenal_Gland','Thyroid','Pituitary','Pancreas',
      'Pancreas_Acini','Pancreas_Islets','Pancreas_Mixed_Cell']),
 ('Reproductive', '#f7b6d2', lambda t: any(t.startswith(k) for k in
      ['Ovary','Uterus','Vagina','Prostate','Fallopian','Cervix','Breast','Placenta'])),
 ('Salivary', '#7f7f7f', lambda t: 'Salivary' in t),
 ('Fibroblasts', '#c7c7c7', lambda t: 'Cultured_fibroblasts' in t),
 ('Bladder', '#bcbd22', lambda t: t == 'Bladder'),
]
def system_of(t):
    for name, col, f in SYS:
        if f(t): return name, col
    return 'Other', '#dddddd'

X = sub.loc[sub.max(axis=1).sort_values(ascending=False).index]
Xv = np.log10(X.values + 1)

# ---- 固定坐标布局（图例/色条/热图分区，杜绝重叠）----
fig = plt.figure(figsize=(18, 18.5))
LEFT, HEAT_W = 0.16, 0.79
ax_leg = fig.add_axes([LEFT, 0.915, HEAT_W, 0.045])   # 系统图例（两行）
ax_strip = fig.add_axes([LEFT, 0.897, HEAT_W, 0.013]) # 组织系统色条
ax = fig.add_axes([LEFT, 0.32, HEAT_W, 0.55])         # 为68个竖排组织名留足下边距
axC = fig.add_axes([0.965, 0.155, 0.012, 0.730])      # colorbar

im = ax.imshow(Xv, aspect='auto', cmap='YlOrRd', vmin=0, vmax=max(1.4, float(np.nanmax(Xv))))
ax.set_xticks(range(X.shape[1]))
ax.set_xticklabels([c.replace('_',' ') for c in X.columns], rotation=90, fontsize=5.8)
# 免疫/黏膜相关组织列标红（文章论点），非“高表达格”
IMM_KEYS = ['Whole_Blood','Spleen','Lymphoid','Lymphocytes','Bone_Marrow','Thymus','Tonsil','Appendix','Peyers']
xt = ax.get_xticklabels()
for j, c in enumerate(X.columns):
    if any(k in c for k in IMM_KEYS):
        xt[j].set_color('#b2182b')
ax.set_yticks(range(X.shape[0]))
ylab = []
for g in X.index:
    nm = gn.get(g, '')
    ylab.append(f"{g} ({nm})" if nm and not nm.startswith('ENSG') else g)
ax.set_yticklabels(ylab, fontsize=6.5)
for tick, g in zip(ax.get_yticklabels(), X.index):
    if g in MULTI:
        tick.set_fontweight('bold'); tick.set_color('#b2182b')

for j, t in enumerate(X.columns):
    _, col = system_of(t)
    ax_strip.add_patch(mpatches.Rectangle((j-0.5, 0), 1, 1, color=col))
ax_strip.set_xlim(-0.5, X.shape[1]-0.5); ax_strip.set_ylim(0, 1); ax_strip.axis('off')

present = [(n, c) for n, c, _ in SYS if any(system_of(t)[0] == n for t in X.columns)]
# 两行排布，杜绝文字互相重叠
n_per_row = (len(present) + 1) // 2
ax_leg.set_xlim(0, n_per_row); ax_leg.set_ylim(0, 1); ax_leg.axis('off')
for i, (n, c) in enumerate(present):
    row, col_i = divmod(i, n_per_row)
    y = 0.55 if row == 0 else 0.05
    ax_leg.add_patch(mpatches.Rectangle((col_i+0.05, y), 0.13, 0.5, color=c))
    ax_leg.text(col_i+0.21, y+0.25, n, va='center', fontsize=7.5)

cb = fig.colorbar(im, cax=axC)
cb.set_label('log$_{10}$(TPM + 1)', fontsize=10)
cb.ax.tick_params(labelsize=8)

fig.text(LEFT, 0.985, 'GTEx median expression of peptide-encoding lncRNA loci across %d tissues' % X.shape[1],
         fontsize=12.5, fontweight='bold')
fig.text(LEFT, 0.968, 'GTEx v11 (GENCODE v47; median TPM release 2025-08-22)', fontsize=9, color='#555')
fig.text(LEFT, 0.018, 'Bold red: loci encoding ≥2 candidate peptides.  Bar above columns: GTEx tissue system.',
         fontsize=8, color='#555')
fig.savefig(OUTDIR / 'Fig_gtex_heatmap_v11.png', dpi=300)
fig.savefig(OUTDIR / 'Fig_gtex_heatmap_v11.pdf')
fig.savefig(OUTDIR / 'Fig_gtex_heatmap_v11.svg')
with open(OUTDIR / 'gtex_run_summary.txt', 'w', encoding='utf-8') as fh:
    fh.write('GTEx release: v11 (2025-08-22), gene median TPM, GENCODE v47, 68 tissues\n')
    fh.write(f'Input loci: {len(genes)}\nQuantified loci: {len(sub)}\n')
    fh.write(f'IDs absent from the median TPM table ({len(missing)}): {", ".join(missing)}\n')
    fh.write(f'Expression matrix dimensions: {sub.shape[0]} genes x {sub.shape[1]} tissues\n')
print(f'done: {OUTDIR}/gtex_median_expression_v11.csv and Fig_gtex_heatmap_v11.[png/pdf/svg]')
