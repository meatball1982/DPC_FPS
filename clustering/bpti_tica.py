#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BPTI：按 EMMA 教程的 TICA 前两个独立分量(IC1/IC2)作 CV，跑 FPS-DPC。"""
import numpy as np, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

sys.path.insert(0, '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_python')
from fps_dpc import fps_dpc, estimate_eps

plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

DATA = '/PATH/TO/works_projs/282_mm_den_cluster/file_pyemma/PyEMMA_IPython-master/applications/bpti_msm/data'
OUT = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data/clustering'

# 1) 100 个 k-means 微态中心的 TICA 坐标 (IC1, IC2)
cc = np.loadtxt(f'{DATA}/BPTI-clustercenters.dat')
# 2) 每帧的微态编号
dtraj = np.loadtxt(f'{DATA}/BPTI.dtraj').astype(int)
# 3) 重建帧级 TICA 数据：每帧落在其微态中心（分段常数近似）
X = cc[dtraj]  # (103124, 2)
n = len(X)
print(f'BPTI TICA 数据：n={n}, 微态数={len(np.unique(dtraj))}')

# 4) 直方图（自由能面）
xy = np.loadtxt(f'{DATA}/BPTI-histogram_xy.dat')
z = np.loadtxt(f'{DATA}/BPTI-histogram_z.dat')
xedges, yedges = xy[0], xy[1]

eps = estimate_eps(X, k=30)

# 5) 密度峰定 K
Hs = gaussian_filter(z, 1.2)
peaks = []
for i in range(1, Hs.shape[0]-1):
    for j in range(1, Hs.shape[1]-1):
        if Hs[i, j] == Hs[i-1:i+2, j-1:j+2].max() and Hs[i, j] > Hs.max()*0.012:
            peaks.append((Hs[i, j], i, j))
peaks.sort(reverse=True)
K = 4   # BPTI 亚稳态数（TICA 2D 只显 2 主盆地，固定 K=4 细分折叠态内的亚稳态）
print(f'密度峰 {len(peaks)} 个，固定 K={K}')

# 6) FPS-DPC
labels, rep_idx, counts = fps_dpc(X, m=800, K=K, eps=eps)

# 7) 各宏态的 medoid 中心 + 占比（按帧）
print(f'\n=== BPTI FPS-DPC（TICA IC1/IC2, K={K}）===')
for k in range(K):
    m = labels == k
    f = m.mean()
    cx, cy = X[m].mean(axis=0)
    print(f'  宏态 {k}: {f*100:5.1f}%  中心 (IC1,IC2)=({cx:5.2f}, {cy:5.2f})')

# 8) 画图：自由能面 + FPS-DPC 微态着色
fig, ax = plt.subplots(figsize=(6.6, 5.6))
F = -np.log(np.where(z > 0, z, np.nan))
Fm = np.ma.masked_invalid(F)
Xc = (xedges[:-1] + xedges[1:]) / 2
Yc = (yedges[:-1] + yedges[1:]) / 2
cf = ax.contourf(Xc, Yc, Fm.T, levels=30, cmap='viridis')
# 每个微态中心按其 FPS-DPC 宏态着色（大小 ∝ 微态帧数）
# 每个微态的宏态标签（该微态内所有帧的众数）
label_ms = np.array([np.bincount(labels[dtraj == i]).argmax() for i in range(len(cc))])
pop = np.bincount(dtraj, minlength=len(cc))
ax.scatter(cc[:, 0], cc[:, 1], c=label_ms,
           s=2 + 6*np.sqrt(pop/pop.max()), cmap='tab10', linewidths=0.3, edgecolors='white')
# 宏态 medoid
for k in range(K):
    m = labels == k
    cx, cy = X[m].mean(axis=0)
    ax.plot(cx, cy, 'kx', markersize=9, mew=1.8)
ax.set_xlabel('IC 1'); ax.set_ylabel('IC 2')
ax.set_title(f'BPTI  TICA 投影  FPS-DPC (K={K})')
ax.set_box_aspect(1)
cb = fig.colorbar(cf, ax=ax, shrink=0.85); cb.set_label('自由能 (kT)')
fig.tight_layout()
fig.savefig(f'{OUT}/BPTI_fpsdpc.png', dpi=150)
print(f'\n已存 {OUT}/BPTI_fpsdpc.png')
