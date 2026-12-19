#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""两个新基线（随机DPC + FPS无权重）加到非球形测试函数 + benchmark，算 ACC/NMI/ARI。"""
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


def make_elongated():
    rng = np.random.default_rng(0)
    X, y = [], []
    X.append(rng.normal(0, 1, (400, 2)) @ np.diag([4.0, 0.5]) + [0, 0]); y.append(np.zeros(400))
    X.append(rng.normal(0, 1, (400, 2)) @ np.diag([0.5, 4.0]) + [6, 0]); y.append(np.ones(400))
    X.append(rng.normal(0, 0.35, (100, 2)) + [2, 6]); y.append(2 * np.ones(100))
    return np.vstack(X), np.concatenate(y).astype(int)


def make_tilted():
    rng = np.random.default_rng(1)
    R = np.array([[np.cos(0.9), -np.sin(0.9)], [np.sin(0.9), np.cos(0.9)]])
    X, y = [], []
    X.append(rng.normal(0, 1, (350, 2)) @ np.diag([5.0, 0.4]) + [0, 0]); y.append(np.zeros(350))
    X.append(rng.normal(0, 1, (350, 2)) @ np.diag([5.0, 0.4]) @ R + [7, 5]); y.append(np.ones(350))
    X.append(rng.normal(0, 0.3, (80, 2)) + [-4, 6]); y.append(2 * np.ones(80))
    return np.vstack(X), np.concatenate(y).astype(int)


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
    n = len(X)
    rng = np.random.default_rng(seed)
    rep_idx = np.sort(rng.choice(n, size=min(m, n), replace=False))
    counts = epsilon_ball_count(X, rep_idx, eps)
    lab_rep = weighted_dpc(X[rep_idx], counts, K)
    nn = NearestNeighbors(n_neighbors=1).fit(X[rep_idx])
    _, idx = nn.kneighbors(X)
    return lab_rep[idx[:, 0]]


def fps_dpc_noweight(X, m, K, eps, seed=0):
    rep_idx = fps_select(X, m, seed)
    D = pairwise_distances(X[rep_idx])
    rho = (D <= eps).sum(axis=1).astype(np.float64)
    lab_rep = weighted_dpc(X[rep_idx], rho, K)
    nn = NearestNeighbors(n_neighbors=1).fit(X[rep_idx])
    _, idx = nn.kneighbors(X)
    return lab_rep[idx[:, 0]]


# 数据集：非球形(elongated/tilted) + benchmark(7个)
DATASETS = [('elongated', *make_elongated()), ('tilted', *make_tilted())]
for nm in ['s-set1', 's-set2', 'D31', 'aggregation', 'flame', 'jain', 'pathbased']:
    X, y = load_arff(nm)
    if len(X) > 3000:
        sub = np.random.default_rng(0).choice(len(X), 3000, replace=False)
        X, y = X[sub], y[sub]
    DATASETS.append((nm, X, y))

METHODS = ['FPS-DPC', '随机DPC', 'FPS无权重', 'k-means', '层次', 'DBSCAN']

print("=== 非球形测试函数 (ARI) ===")
print(f"{'数据集':10s} | " + ' '.join(f"{m:>9s}" for m in METHODS))
for name, X, y in DATASETS[:2]:
    n, K = len(X), len(np.unique(y))
    eps = estimate_eps(X, k=30)
    d5 = np.sort(NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X)[0][:, -1])
    labs = {
        'FPS-DPC': fps_dpc(X, m=min(200, n), K=K, eps=eps)[0],
        '随机DPC': random_dpc(X, m=min(200, n), K=K, eps=eps),
        'FPS无权重': fps_dpc_noweight(X, m=min(200, n), K=K, eps=eps),
        'k-means': KMeans(K, n_init=20, random_state=0).fit(X).labels_,
        '层次': AgglomerativeClustering(K, linkage='ward').fit(X).labels_,
        'DBSCAN': DBSCAN(eps=1.5 * np.median(d5), min_samples=5).fit(X).labels_,
    }
    line = f"{name:10s} | "
    for m in METHODS:
        lab = labs[m]; mm = lab >= 0
        line += f"{adjusted_rand_score(y[mm], lab[mm]):9.3f}"
    print(line, flush=True)

print("\n=== benchmark (ACC/NMI/ARI) ===")
print(f"{'数据集':10s} {'K':>3} | " + ' '.join(f"{m:>8s}" for m in METHODS))
for name, X, y in DATASETS[2:]:
    n, K = len(X), len(np.unique(y))
    eps = estimate_eps(X, k=30)
    d5 = np.sort(NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X)[0][:, -1])
    labs = {
        'FPS-DPC': fps_dpc(X, m=min(500, n), K=K, eps=eps)[0],
        '随机DPC': random_dpc(X, m=min(500, n), K=K, eps=eps),
        'FPS无权重': fps_dpc_noweight(X, m=min(500, n), K=K, eps=eps),
        'k-means': KMeans(K, n_init=20, random_state=0).fit(X).labels_,
        '层次': AgglomerativeClustering(K, linkage='ward').fit(X).labels_,
        'DBSCAN': DBSCAN(eps=1.5 * np.median(d5), min_samples=3).fit(X).labels_,
    }
    for m in METHODS:
        lab = labs[m]; mm = lab >= 0
        acc = cluster_acc(y[mm], lab[mm]); nmi = normalized_mutual_info_score(y[mm], lab[mm]); ari = adjusted_rand_score(y[mm], lab[mm])
        print(f"  {name:8s} {K:3d} {m:8s}: ACC={acc:.3f} NMI={nmi:.3f} ARI={ari:.3f}", flush=True)
