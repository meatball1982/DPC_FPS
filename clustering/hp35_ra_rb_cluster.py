#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HP35：CV1=R_A(段A残基3-21 Cα-RMSD)、CV2=R_B(段B残基15-33 Cα-RMSD)，跑 FPS-DPC。"""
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

ra = np.loadtxt(f'{DATA}/ra.dat')[1:]
rb = np.loadtxt(f'{DATA}/rb.dat')[1:]
cv1, cv2 = ra[:, 1], rb[:, 1]
X = np.column_stack([cv1, cv2])
n = len(X)
print(f'HP35 段RMSD：n={n}，R_A∈[{cv1.min():.2f},{cv1.max():.2f}]Å，R_B∈[{cv2.min():.2f},{cv2.max():.2f}]Å')

eps = estimate_eps(X, k=30)

H, xe, ye = np.histogram2d(cv1, cv2, bins=60)
Hs = gaussian_filter(H, 1.2)
peaks = []
for i in range(1, Hs.shape[0]-1):
    for j in range(1, Hs.shape[1]-1):
        if Hs[i, j] == Hs[i-1:i+2, j-1:j+2].max() and Hs[i, j] > Hs.max()*0.05:
            peaks.append((Hs[i, j], (xe[i]+xe[i+1])/2, (ye[j]+ye[j+1])/2))
peaks.sort(reverse=True)
K = 2   # 只分 2 个簇
print(f'密度峰 {len(peaks)} 个，固定 K={K}')

labels, rep_idx, counts = fps_dpc(X, m=800, K=K, eps=eps, dc_multiplier=4)

print(f'\n=== HP35 FPS-DPC（R_A/R_B, K={K}）===')
for k in range(K):
    m = labels == k
    f = m.mean()
    cx, cy = cv1[m].mean(), cv2[m].mean()
    print(f'  簇 {k}: {f*100:5.1f}%  中心 (R_A,R_B)=({cx:5.2f}, {cy:5.2f})')

fig, ax = plt.subplots(figsize=(6.4, 5.6))
ax.scatter(cv1, cv2, c=labels, s=1.5, cmap='tab10', linewidths=0, alpha=0.5, rasterized=True)
ax.scatter(cv1[rep_idx], cv2[rep_idx], c='black', s=14, marker='x', linewidths=0.9)
ax.set_xlabel(r'$R_A$ (Å)'); ax.set_ylabel(r'$R_B$ (Å)')
ax.set_title(f'HP35  FPS-DPC ($R_A$/$R_B$, K={K})')
ax.set_box_aspect(1)
fig.tight_layout()
fig.savefig(f'{OUT}/HP35_fpsdpc.png', dpi=150)
print(f'\n已存 {OUT}/HP35_fpsdpc.png')
