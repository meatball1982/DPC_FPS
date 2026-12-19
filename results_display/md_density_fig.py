#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""6 个 MD 体系聚类前的密度着色散点图（与 fig:md 同 CV 数据）。"""
import numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

D = '/PATH/TO/cv_data'
CSV = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data/alanine_fpsdpc_labels.csv'
PDB = '/PATH/TO/works_projs/785_cyy_cluster_subset/file_MD/pdbs'
OUT = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_latex_FPS/figures'
matplotlib.rcParams['font.sans-serif'] = ['PingFang SC', 'Hiragino Sans GB', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False


def dens_color(cv1, cv2, bins=80, sigma=1.2):
    H, xe, ye = np.histogram2d(cv1, cv2, bins=bins)
    Hs = gaussian_filter(H, sigma)
    ix = np.clip(np.digitize(cv1, xe) - 1, 0, bins - 1)
    iy = np.clip(np.digitize(cv2, ye) - 1, 0, bins - 1)
    return Hs[ix, iy]


def parse_tau_frames(path):
    lines = open(path).read().splitlines()
    frames, cur = [], []
    for l in lines:
        if l.startswith('MODEL'):
            cur = []
        elif l.startswith('ENDMDL'):
            if cur:
                frames.append(cur)
        elif l.startswith('ATOM') and l[12:16].strip() == 'CA':
            cur.append((int(l[22:26]), float(l[30:38]), float(l[38:46]), float(l[46:54])))
    return frames


# 载入 6 体系 CV
systems = []
# alanine (φ/ψ)
a = np.loadtxt(CSV, delimiter=',', skiprows=1)
systems.append(('丙氨酸二肽', a[:, 0], a[:, 1], r'$\phi$ (rad)', r'$\psi$ (rad)'))
# HP35
m = np.loadtxt(f'{D}/02_hp35_villin_300ns.monitor', comments='#')
systems.append(('HP35', m[:, 1], m[:, 2], r'$R_g$ ($\mathrm{\AA}$)', '端到端距离 ($\mathrm{\AA}$)'))
# BPTI
m = np.loadtxt(f'{D}/03_bpti_300ns.monitor', comments='#')
systems.append(('BPTI', m[:, 1], m[:, 2], r'$R_g$ ($\mathrm{\AA}$)', 'RMSD→天然态 ($\mathrm{\AA}$)'))
# Trp-cage
m = np.loadtxt(f'{D}/04_trp_cage_300ns.monitor', comments='#')
systems.append(('Trp-cage', m[:, 1], m[:, 2], r'$R_g$ ($\mathrm{\AA}$)', 'Trp6–笼接触 ($\mathrm{\AA}$)'))
# AdK
m = np.loadtxt(f'{D}/06_adk_300ns.monitor', comments='#')
systems.append(('AdK', m[:, 1], m[:, 2], 'LID–CORE ($\mathrm{\AA}$)', 'NMP–CORE ($\mathrm{\AA}$)'))
# tau (Rg/Ree)
ree, rg = [], []
for i in range(6):
    for fr in parse_tau_frames(f'{PDB}/tau_cluster_{i}.pdb'):
        fr.sort(key=lambda x: x[0])
        ca = np.array([[x[1], x[2], x[3]] for x in fr])
        com = ca.mean(axis=0)
        rg.append(np.sqrt(((ca - com) ** 2).sum(axis=1).mean()))
        ree.append(np.linalg.norm(ca[0] - ca[-1]))
systems.append(('tau 肽', np.array(ree), np.array(rg), r'$R_{ee}$ ($\mathrm{\AA}$)', r'$R_g$ ($\mathrm{\AA}$)'))

# 画 2×3 面板
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
for ax, (name, cv1, cv2, xlab, ylab) in zip(axes.ravel(), systems):
    d = dens_color(cv1, cv2)
    sc = ax.scatter(cv1, cv2, c=d, s=2, cmap='viridis', linewidths=0, alpha=0.7, rasterized=True)
    ax.set_box_aspect(1)
    ax.set_xlabel(xlab); ax.set_ylabel(ylab)
    ax.set_title(name, fontsize=11)
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label='密度')
fig.suptitle('六个 MD 体系聚类前的构象密度分布（点按局部密度着色）', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(f'{OUT}/md_density.png', dpi=200, bbox_inches='tight')
print(f'已存 {OUT}/md_density.png')
