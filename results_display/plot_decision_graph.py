#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""④ 方法可视化：FPS 选点过程 + ρ-δ 决策图（D31）。"""
import numpy as np, os, sys, urllib.request
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['PingFang SC', 'Hiragino Sans GB', 'Arial Unicode MS', 'Heiti SC']
matplotlib.rcParams['axes.unicode_minus'] = False
from sklearn.metrics import pairwise_distances

sys.path.insert(0, '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_python')
from fps_dpc import fps_select, epsilon_ball_count, estimate_eps

RAW = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data/raw'
OUT = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data'
DERIC = 'https://raw.githubusercontent.com/deric/clustering-benchmark/master/src/main/resources/datasets/artificial/'


def load_arff(name):
    path = f'{RAW}/{name}.arff'
    if not os.path.exists(path):
        urllib.request.urlretrieve(DERIC + name + '.arff', path)
    data, in_data = [], False
    for line in open(path, encoding='utf-8', errors='ignore'):
        s = line.strip()
        if not s or s.startswith('%'):
            continue
        if s.lower().startswith('@data'):
            in_data = True; continue
        if s.lower().startswith('@'):
            continue
        if in_data:
            data.append([float(x) for x in s.split(',')])
    a = np.array(data)
    X, y = a[:, :-1], a[:, -1].astype(int)
    return X, y - y.min()


X, y = load_arff('D31')
K = len(np.unique(y))
m = 500
eps = estimate_eps(X, k=30)
rep_idx = fps_select(X, m, seed=0)
counts = epsilon_ball_count(X, rep_idx, eps)

# 在代表点上算 ρ、δ、γ（复刻 weighted_dpc 的 count 模式）
Xr = X[rep_idx]
D = pairwise_distances(Xr)
Dinf = D.copy(); np.fill_diagonal(Dinf, np.inf)
rho = counts.copy()
order = np.argsort(-rho)
delta = np.zeros(m)
delta[order[0]] = D[order[0]].max()
for i in order[1:]:
    denser = rho > rho[i]
    delta[i] = Dinf[i, denser].min() if denser.any() else Dinf[i].max()
gamma = rho * delta
dc = float(np.quantile(D[np.triu_indices(m, 1)], 0.02))
centers = []
for p in np.argsort(-gamma):
    if len(centers) >= K:
        break
    if all(Dinf[p, c] > dc for c in centers):
        centers.append(int(p))

fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))

# (a) FPS 选点
ax[0].scatter(X[:, 0], X[:, 1], s=3, c='0.85', edgecolors='none', zorder=1)
ax[0].scatter(X[rep_idx, 0], X[rep_idx, 1], s=9, c='crimson', edgecolors='none', zorder=2)
ax[0].set_title(f'(a) FPS 选点：$m={m}$ 代表点（红）覆盖全部 $n={len(X)}$ 点')
ax[0].set_xlabel('$x_1$'); ax[0].set_ylabel('$x_2$')
ax[0].set_aspect('equal')

# (b) ρ-δ 决策图
ax[1].scatter(rho, delta, s=9, c='0.7', edgecolors='none', zorder=1)
ax[1].scatter(rho[centers], delta[centers], s=40, c='crimson', edgecolors='k', linewidths=0.5, zorder=2)
ax[1].set_title(f'(b) 决策图：密度 $\\rho$ vs 距离 $\\delta$（红圈=$K$ 个密度峰中心）')
ax[1].set_xlabel('密度 $\\rho$（$\\varepsilon$-球计数）')
ax[1].set_ylabel('到更高密度点的距离 $\\delta$')

plt.tight_layout()
plt.savefig(f'{OUT}/decision_graph.png', dpi=200, bbox_inches='tight')
print(f'已存 {OUT}/decision_graph.png（中心数={len(centers)}/{K}）')
