#!/usr/bin/env python3
# ORF schematics for two representative multi-peptide loci
# 用法: python3 03_orf_schematic.py  → representative_orf_schematic.svg/.pdf/.png
# 说明：坐标/肽段为作图参数（与肽段预测 pipeline 的 ORF 注释表对应），修改下方 PARAMS 即可重绘
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
plt.rcParams['axes.grid'] = False
plt.rcParams['svg.fonttype'] = 'none'          # SVG 文字可编辑
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C_SENSE='#7f9db9'; C_ANTI='#8e7fa8'; C_ORF='#e0805f'; C_PEPT='#f5cf6b'

def track(ax,y,x0,x1,strand,color):
    ax.add_patch(FancyBboxPatch((x0,y-0.09),x1-x0,0.18,
        boxstyle="round,pad=0.02,rounding_size=0.05",fc=color,ec='#333',lw=1.0,zorder=2))
    tip=x1 if strand=='+' else x0; dx=0.55 if strand=='+' else -0.55
    ax.add_patch(FancyArrowPatch((tip,y),(tip+dx,y),arrowstyle='-|>',
                 mutation_scale=16,lw=1.4,color='#333',zorder=3))

def orf_box(ax,xc,y,w,label,color=C_ORF):
    ax.add_patch(FancyBboxPatch((xc-w/2,y-0.16),w,0.32,
        boxstyle="round,pad=0.02,rounding_size=0.05",fc=color,ec='#333',lw=1.1,zorder=2))
    ax.text(xc,y+0.33,label,ha='center',fontsize=10,color='#a34a2a',fontweight='bold',family='monospace')

def pept(ax,xc,y,seq):
    w=max(1.0,0.16*len(seq))
    ax.add_patch(FancyBboxPatch((xc-w/2,y-0.13),w,0.26,
        boxstyle="round,pad=0.02,rounding_size=0.04",fc=C_PEPT,ec='#8a6d1a',lw=1.0,zorder=4))
    ax.text(xc,y,seq,ha='center',va='center',fontsize=8.6,family='monospace',fontweight='bold',zorder=5)

OUTDIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "outputs"))
os.makedirs(OUTDIR, exist_ok=True)
fig,axes=plt.subplots(2,1,figsize=(11.5,6.8))
plt.subplots_adjust(hspace=0.55,left=0.03,right=0.97,top=0.86,bottom=0.06)

# ===== Panel a: ENSG00000287277 =====
ax=axes[0]; ax.set_xlim(0,21); ax.set_ylim(-1.3,1.6); ax.axis('off')
ax.text(0,1.42,'ENSG00000287277',fontsize=13,fontweight='bold',family='monospace')
ax.text(3.85,1.42,'(GENCODE annotated transcript ENST00000715179, minus strand)',fontsize=10.5,style='italic')
ax.text(20.8,1.42,'tandem + separate smORFs',fontsize=10,ha='right',style='italic',color='#555')
track(ax,0.55,0.6,20.3,'-',C_SENSE)
ax.text(0.6,0.82,'annotated transcript (minus strand)',fontsize=9,color='#3d5a75',va='bottom')
track(ax,-0.55,0.6,20.3,'+','#ded7ea')
ax.text(0.6,-0.88,"ORF track on the opposite ('+') strand",fontsize=9,color='#5a4a7a',va='top')
orf_box(ax,17.6,-0.55,6.4,'ORF450 (57 aa, nt 2970–3143)')
pept(ax,18.6,-0.55,'WGWPILKFGRWPV'); pept(ax,16.5,-0.55,'TFWGWPILKFGRW')
orf_box(ax,3.3,-0.55,3.9,'ORF455 (16 aa, nt 2463–2513)')
pept(ax,3.3,-0.55,'FWKPWAKLFYCLK')
ax.annotate('',xy=(6.3,-0.55),xytext=(13.6,-0.55),arrowprops=dict(arrowstyle='<->',color='#666',lw=1.0))
ax.text(9.9,-0.30,'separate ORFs, same (opposite-to-annotation) strand',fontsize=9,ha='center',color='#444')

# ===== Panel b: ALMS1P1 =====
ax=axes[1]; ax.set_xlim(0,21); ax.set_ylim(-1.5,1.75); ax.axis('off')
ax.text(0,1.62,'ALMS1P1',fontsize=13,fontweight='bold',family='monospace')
ax.text(2.1,1.62,'(ENSG00000290727, transcript ENST00000652439, plus strand)',fontsize=10.5,style='italic')
ax.text(20.8,1.62,'bidirectional coding',fontsize=10,ha='right',style='italic',color='#555')
track(ax,0.75,0.6,20.3,'+',C_SENSE)
ax.text(0.6,1.02,'annotated transcript (sense)',fontsize=9,color='#3d5a75',va='bottom')
pept(ax,8.6,0.75,'RKLFKIHQLRIIK (sense peptide)')
track(ax,-0.75,0.6,20.3,'-',C_ANTI)
ax.text(0.6,-1.06,'antisense ORF track (minus strand)',fontsize=9,color='#5a4a7a',va='top')
orf_box(ax,12.6,-0.75,6.0,'ORF123 (30 aa, nt 2465–2557, antisense)',color=C_ANTI)
pept(ax,12.6,-0.75,'FWPPIIRAVRRIF')

fig.suptitle('ORF organization of representative multi-peptide loci (schematic, not to scale)',fontsize=12.5,y=0.965)
for ext in ['svg','pdf','png']:
    plt.savefig(os.path.join(OUTDIR, f'representative_orf_schematic.{ext}'), dpi=300 if ext=='png' else None)
print('done: representative_orf_schematic.svg/.pdf/.png')
