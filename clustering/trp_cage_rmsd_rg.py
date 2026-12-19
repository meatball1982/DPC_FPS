#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trp-cage：CV1=RMSD(到折叠态 equil.rst7)、CV2=Rg，跑 FPS-DPC。"""
import numpy as np, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

sys.path.insert(0, '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_python')
from fps_dpc import fps_dpc, estimate_eps

plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

DATA = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data'
OUT = DATA + '/clustering'

rmsd = np.loadtxt(f'{DATA}/rmsd_1l2y.dat')[1:]          # 跳过 header 行
rg = np.loadtxt(f'{DATA}/rg.dat')[1:]
cv1, cv2 = rmsd[:, 1], rg[:, 1]                     # RMSD, Rg
X = np.column_stack([cv1, cv2])
n = len(X)
print(f'Trp-cage RMSD-Rg：n={n}，RMSD∈[{cv1.min():.2f},{cv1.max():.2f}]，Rg∈[{cv2.min():.2f},{cv2.max():.2f}]')

eps = estimate_eps(X, k=30)

# 密度峰定 K
H, xe, ye = np.histogram2d(cv1, cv2, bins=60)
Hs = gaussian_filter(H, 1.2)
peaks = []
for i in range(1, Hs.shape[0]-1):
    for j in range(1, Hs.shape[1]-1):
        if Hs[i, j] == Hs[i-1:i+2, j-1:j+2].max() and Hs[i, j] > Hs.max()*0.05:
            peaks.append((Hs[i, j], (xe[i]+xe[i+1])/2, (ye[j]+ye[j+1])/2))
peaks.sort(reverse=True)
K = max(2, min(len(peaks), 6))
print(f'密度峰 {len(peaks)} 个，取 K={K}')

labels, rep_idx, counts = fps_dpc(X, m=800, K=K, eps=eps)

print(f'\n=== Trp-cage FPS-DPC（CV1=RMSD, CV2=Rg, K={K}）===')
for k in range(K):
    m = labels == k
    f = m.mean()
    cx, cy = cv1[m].mean(), cv2[m].mean()
    print(f'  簇 {k}: {f*100:5.1f}%  中心 (RMSD,Rg)=({cx:5.2f}, {cy:5.2f})')

fig, ax = plt.subplots(figsize=(6.4, 5.6))
ax.scatter(cv1, cv2, c=labels, s=1.5, cmap='tab10', linewidths=0, alpha=0.5, rasterized=True)
ax.scatter(cv1[rep_idx], cv2[rep_idx], c='black', s=14, marker='x', linewidths=0.9)
ax.set_xlabel(r'RMSD (Å)'); ax.set_ylabel(r'$R_g$ (Å)')
ax.set_title(f'Trp-cage  FPS-DPC (CV1=RMSD, CV2=Rg, K={K})')
ax.set_box_aspect(1)
fig.tight_layout()
fig.savefig(f'{OUT}/Trp-cage_fpsdpc.png', dpi=150)
print(f'\n已存 {OUT}/Trp-cage_fpsdpc.png')
