#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tau 肽（14 残基 IDP）：从 cluster PDB 算每帧 Rg + Ree，看 Rg/Ree 是否有结构。"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

D = '/PATH/TO/works_projs/785_cyy_cluster_subset/file_MD/pdbs'
matplotlib.rcParams['font.sans-serif'] = ['PingFang SC', 'Hiragino Sans GB', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False


def parse_frames(path):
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


all_rg, all_ree, all_lab = [], [], []
for i in range(6):
    for fr in parse_frames(f'{D}/tau_cluster_{i}.pdb'):
        fr.sort(key=lambda x: x[0])
        ca = np.array([[x[1], x[2], x[3]] for x in fr])
        com = ca.mean(axis=0)
        rg = float(np.sqrt(((ca - com) ** 2).sum(axis=1).mean()))
        ree = float(np.linalg.norm(ca[0] - ca[-1]))
        all_rg.append(rg); all_ree.append(ree); all_lab.append(i)

rg = np.array(all_rg); ree = np.array(all_ree); lab = np.array(all_lab)
print(f'总帧数 = {len(rg)}')
print(f'Rg: {rg.min():.2f} ~ {rg.max():.2f} Å, 均值 {rg.mean():.2f}')
print(f'Ree: {ree.min():.2f} ~ {ree.max():.2f} Å, 均值 {ree.mean():.2f}')
for i in range(6):
    m = lab == i
    print(f'  簇 {i}: {m.sum():5d} 帧 ({m.mean()*100:4.1f}%)  Rg均值 {rg[m].mean():.2f}  Ree均值 {ree[m].mean():.2f}')

# 图：Rg vs Ree（按簇着色）+ 2D 密度
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
ax[0].scatter(ree, rg, c=lab, s=3, cmap='tab10', linewidths=0, alpha=0.5)
ax[0].set_xlabel('端到端距离 Ree (Å)'); ax[0].set_ylabel('回转半径 Rg (Å)')
ax[0].set_title('tau 肽 Rg vs Ree（按 FPS-DPC 簇着色）')
H, xe, ye = np.histogram2d(ree, rg, bins=60)
Hs = gaussian_filter(H, 1.0)
ax[1].contourf((xe[:-1]+xe[1:])/2, (ye[:-1]+ye[1:])/2, Hs.T, levels=20, cmap='viridis')
ax[1].set_xlabel('端到端距离 Ree (Å)'); ax[1].set_ylabel('回转半径 Rg (Å)')
ax[1].set_title('Rg vs Ree 二维密度（自由能面代理）')
fig.tight_layout()
fig.savefig(f'{D}/tau_rg_ree.png', dpi=150, bbox_inches='tight')
print(f'已存 {D}/tau_rg_ree.png')
