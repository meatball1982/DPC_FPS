#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FPS-DPC 消融基线 benchmark：随机选点 DPC + FPS 不加权 DPC。"""
import numpy as np, os, sys, urllib.request
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_python')
from fps_dpc import fps_dpc, estimate_eps, fps_select, epsilon_ball_count, weighted_dpc

RAW = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data/raw'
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
    return a[:, :-1], a[:, -1].astype(int) - a[:, -1].astype(int).min()


def cluster_acc(yt, yp):
    cm = confusion_matrix(yt, yp)
    r, c = linear_sum_assignment(-cm)
    mp = {c[i]: r[i] for i in range(len(r))}
    return (np.array([mp.get(x, -1) for x in yp]) == yt).mean()


def random_dpc(X, m, K, eps, seed=0):
    """随机选 m 个代表点 + count 加权 DPC + 映射回全部点。"""
    n = len(X)
    rng = np.random.default_rng(seed)
    rep_idx = np.sort(rng.choice(n, size=min(m, n), replace=False))
    counts = epsilon_ball_count(X, rep_idx, eps)
    lab_rep = weighted_dpc(X[rep_idx], counts, K)
    nn = NearestNeighbors(n_neighbors=1).fit(X[rep_idx])
    _, idx = nn.kneighbors(X)
    return lab_rep[idx[:, 0]]


def fps_dpc_noweight(X, m, K, eps, seed=0):
    """FPS 选 m 个代表点 + 不加 count 权重的普通 DPC + 映射回全部点。"""
    rep_idx = fps_select(X, m, seed)
    D = pairwise_distances(X[rep_idx])
    rho = (D <= eps).sum(axis=1).astype(np.float64)   # 代表点自身 ε-球密度，不含原始点计数
    lab_rep = weighted_dpc(X[rep_idx], rho, K)
    nn = NearestNeighbors(n_neighbors=1).fit(X[rep_idx])
    _, idx = nn.kneighbors(X)
    return lab_rep[idx[:, 0]]


NAMES = ['s-set1', 's-set2', 'D31', 'aggregation', 'flame', 'jain', 'pathbased']

print(f"{'数据集':11s} {'n':>5} {'K':>3} | {'FPS-DPC':>8}{'随机DPC':>8}{'FPS无权重':>9}{'kmeans':>8}{'层次':>8}{'DBSCAN':>8} (ARI)")
rows = []
for name in NAMES:
    X, y = load_arff(name)
    if len(X) > 3000:
        sub = np.random.default_rng(0).choice(len(X), 3000, replace=False)
        X, y = X[sub], y[sub]
    n, K = len(X), len(np.unique(y))
    eps = estimate_eps(X, k=30)
    d5 = np.sort(NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X)[0][:, -1])
    methods = {
        'FPS-DPC': fps_dpc(X, m=min(500, n), K=K, eps=eps)[0],
        '随机DPC': random_dpc(X, m=min(500, n), K=K, eps=eps),
        'FPS无权重': fps_dpc_noweight(X, m=min(500, n), K=K, eps=eps),
        'kmeans': KMeans(K, n_init=20, random_state=0).fit(X).labels_,
        '层次': AgglomerativeClustering(K, linkage='ward').fit(X).labels_,
        'DBSCAN': DBSCAN(eps=1.5 * np.median(d5), min_samples=3).fit(X).labels_,
    }
    line = f"{name:11s} {n:5d} {K:3d} | "
    for mname, lab in methods.items():
        m = lab >= 0
        ari = adjusted_rand_score(y[m], lab[m])
        line += f"{ari:8.3f}"
    print(line, flush=True)
    rows.append([name, n, K] + [adjusted_rand_score(y[lab >= 0], lab[lab >= 0]) for lab in methods.values()])

hdr = 'dataset,n,K,' + ','.join(methods.keys())
np.savetxt('/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data/bench_ablation.csv',
           np.array(rows, dtype=object), fmt='%s', delimiter=',', header=hdr, comments='')
print('已存 bench_ablation.csv')
