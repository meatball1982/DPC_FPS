#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tau 肽用 Rg/Ree 重新 FPS-DPC 聚类（密度峰定 K），生成新 fig:md 面板。"""
import numpy as np, sys, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

sys.path.insert(0, '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_python')
from fps_dpc import fps_dpc, estimate_eps

D = '/PATH/TO/works_projs/785_cyy_cluster_subset/file_MD/pdbs'
OUT = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_latex_FPS/figures'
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


rg, ree = [], []
for i in range(6):
    for fr in parse_frames(f'{D}/tau_cluster_{i}.pdb'):
        fr.sort(key=lambda x: x[0])
        ca = np.array([[x[1], x[2], x[3]] for x in fr])
        com = ca.mean(axis=0)
        rg.append(np.sqrt(((ca - com) ** 2).sum(axis=1).mean()))
        ree.append(np.linalg.norm(ca[0] - ca[-1]))
rg = np.array(rg); ree = np.array(ree)
print(f'帧数 = {len(rg)}')

X = np.column_stack([ree, rg])

# 密度峰定 K
H, xe, ye = np.histogram2d(ree, rg, bins=60)
Hs = gaussian_filter(H, 1.0)
peaks = []
for i in range(1, Hs.shape[0] - 1):
    for j in range(1, Hs.shape[1] - 1):
        if Hs[i, j] == Hs[i-1:i+2, j-1:j+2].max() and Hs[i, j] > Hs.max() * 0.10:
            peaks.append((Hs[i, j], (xe[i]+xe[i+1])/2, (ye[j]+ye[j+1])/2))
peaks.sort(reverse=True)
print(f'密度峰 {len(peaks)} 个:', [(f'{p[1]:.1f}', f'{p[2]:.1f}', f'{p[0]:.0f}') for p in peaks])
K = 3
print(f'取 K = {K}')

eps = estimate_eps(X, k=30)
labels, rep_idx, counts = fps_dpc(X, m=800, K=K, eps=eps)

# 簇统计
print(f'\n=== tau 肽 FPS-DPC（Rg/Ree，K={K}）===')
for k in range(K):
    m = labels == k
    if m.sum() == 0:
        continue
    print(f'  簇 {k}: {m.sum():5d} 帧 ({m.mean()*100:5.1f}%)  Ree均值 {ree[m].mean():5.2f}  Rg均值 {rg[m].mean():4.2f}')

# 画图（与其它体系同风格）
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(ree, rg, c=labels, s=2, cmap='tab10', linewidths=0, alpha=0.6, rasterized=True)
ax.scatter(ree[rep_idx], rg[rep_idx], c='black', s=12, marker='x', linewidths=0.9)
ax.set_box_aspect(1)
ax.set_xlabel(r'$R_{ee}$ ($\mathrm{\AA}$)'); ax.set_ylabel(r'$R_g$ ($\mathrm{\AA}$)')
ax.set_title(f'tau 肽  FPS-DPC (K={K})')
fig.tight_layout()
fig.savefig(f'{OUT}/tau_fpsdpc.png', dpi=200, bbox_inches='tight')
print(f'已存 {OUT}/tau_fpsdpc.png')

# 备份旧的 PCA 图
import shutil
if os.path.exists(f'{OUT}/tau_fpsdpc_pca.png'):
    pass
else:
    shutil.copy(f'{OUT}/tau_fpsdpc.png', f'{OUT}/tau_fpsdpc_rgree.png')
