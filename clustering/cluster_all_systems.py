#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5 个 MD 体系的 FPS-DPC 聚类分析（丙氨酸环面距离，其余欧氏距离）。"""
from __future__ import annotations
import numpy as np, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fps_dpc import fps_dpc, estimate_eps

plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

DATA = '/PATH/TO/cv_data'
OUT = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data/clustering'
os.makedirs(OUT, exist_ok=True)

# (名称, [monitor文件...], 距离类型, x标签, y标签)
SYSTEMS = [
    ('丙氨酸二肽', ['01_alanine_fixed.monitor', '01_alanine_fixed2.monitor'], 'periodic',
     r'$\phi$ (rad)', r'$\psi$ (rad)'),
    ('HP35', ['02_hp35_villin_300ns.monitor'], 'euclidean', r'$R_g$ (Å)', '端到端距离 (Å)'),
    ('BPTI', ['03_bpti_300ns.monitor'], 'euclidean', r'$R_g$ (Å)', 'RMSD→天然态 (Å)'),
    ('Trp-cage', ['04_trp_cage_300ns.monitor'], 'euclidean', r'$R_g$ (Å)', 'Trp6–笼接触 (Å)'),
    ('AdK', ['06_adk_300ns.monitor'], 'euclidean', 'LID–CORE (Å)', 'NMP–CORE (Å)'),
]


def lift(phi, psi):
    return np.column_stack([np.cos(phi), np.sin(phi), np.cos(psi), np.sin(psi)])


def density_peaks(cv1, cv2, bins=60, sigma=1.5, thresh=0.15):
    H, xe, ye = np.histogram2d(cv1, cv2, bins=bins)
    Hs = gaussian_filter(H, sigma)
    peaks = []
    for i in range(1, Hs.shape[0] - 1):
        for j in range(1, Hs.shape[1] - 1):
            if Hs[i, j] == Hs[i-1:i+2, j-1:j+2].max() and Hs[i, j] > Hs.max() * thresh:
                peaks.append((Hs[i, j], (xe[i]+xe[i+1])/2, (ye[j]+ye[j+1])/2))
    peaks.sort(reverse=True)
    return peaks


def centers(cv1, cv2, labels, K, periodic=False):
    out = []
    for k in range(K):
        m = labels == k
        if m.sum() == 0:
            out.append((np.nan, np.nan, 0.0)); continue
        if periodic:
            c1 = np.arctan2(np.sin(cv1[m]).mean(), np.cos(cv1[m]).mean()) * 180/np.pi
            c2 = np.arctan2(np.sin(cv2[m]).mean(), np.cos(cv2[m]).mean()) * 180/np.pi
        else:
            c1, c2 = cv1[m].mean(), cv2[m].mean()
        out.append((c1, c2, m.mean()))
    return out


for name, files, dist_type, xlab, ylab in SYSTEMS:
    a = np.vstack([np.loadtxt(f'{DATA}/{f}') for f in files])
    cv1, cv2 = a[:, 1], a[:, 2]
    n = len(cv1)
    X = lift(cv1, cv2) if dist_type == 'periodic' else np.column_stack([cv1, cv2])
    eps = estimate_eps(X, k=30)
    peaks = density_peaks(cv1, cv2)
    K = max(2, min(len(peaks), 6))

    labels, rep_idx, counts = fps_dpc(X, m=800, K=K, eps=eps)
    cs = centers(cv1, cv2, labels, K, periodic=(dist_type == 'periodic'))

    print(f"\n=== {name}（n={n}，K={K}，密度峰 {len(peaks)} 个）===")
    for k, (c1, c2, f) in enumerate(cs):
        if dist_type == 'periodic':
            print(f"  簇 {k}: {f*100:5.1f}%  中心 (φ,ψ)=({c1:6.1f}°, {c2:6.1f}°)")
        else:
            print(f"  簇 {k}: {f*100:5.1f}%  中心 ({c1:5.2f}, {c2:5.2f})")

    # 画图
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(cv1, cv2, c=labels, s=2, cmap='tab10', linewidths=0, alpha=0.6, rasterized=True)
    ax.scatter(cv1[rep_idx], cv2[rep_idx], c='black', s=12, marker='x', linewidths=0.9)
    ax.set_box_aspect(1)
    ax.set_xlabel(xlab); ax.set_ylabel(ylab)
    ax.set_title(f'{name}  FPS-DPC (K={K})')
    fig.tight_layout()
    fig.savefig(f'{OUT}/{name}_fpsdpc.png', dpi=150); plt.close(fig)

print(f"\n聚类图已存 {OUT}/")
