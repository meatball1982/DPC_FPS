#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kNN-DPC 基线 + FPS-DPC 多种子（5 seeds）的 benchmark（S-sets + Franti）。"""
import numpy as np, os, sys, urllib.request
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors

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


def full_dpc(X, K):
    """全量 DPC（精确 delta）。"""
    D = pairwise_distances(X)
    n = len(X)
    Dinf = D + np.diag(np.full(n, np.inf))
    d_c = float(np.quantile(D[np.triu_indices(n, 1)], 0.02))
    rho = (D < d_c).sum(axis=1).astype(np.float64)
    order = np.argsort(-rho)
    delta = np.zeros(n)
    delta[order[0]] = D[order[0]].max()
    for i in order[1:]:
        denser = rho > rho[i]
        delta[i] = Dinf[i, denser].min() if denser.any() else Dinf[i].max()
    gamma = rho * delta
    centers = np.argsort(-gamma)[:K]
    lab = -np.ones(n, int)
    lab[centers] = np.arange(K)
    for i in order:
        if lab[i] >= 0:
            continue
        cand = (rho >= rho[i]) & (lab >= 0)
        if not cand.any():
            cand = lab >= 0
        lab[i] = lab[np.argmin(np.where(cand, Dinf[i], np.inf))]
    return lab


def knn_dpc(X, K, k=7):
    """kNN-DPC（Du 2016）：rho = exp(-(1/k) sum_{j in kNN} d_ij^2)。"""
    n = len(X)
    knn = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(X)
    dist, _ = knn.kneighbors(X)
    rho = np.exp(-(dist[:, 1:] ** 2).sum(axis=1) / max(k, 1))
    D = pairwise_distances(X)
    Dinf = D + np.diag(np.full(n, np.inf))
    order = np.argsort(-rho)
    delta = np.zeros(n)
    delta[order[0]] = D[order[0]].max()
    for i in order[1:]:
        denser = rho > rho[i]
        delta[i] = Dinf[i, denser].min() if denser.any() else Dinf[i].max()
    gamma = rho * delta
    centers = np.argsort(-gamma)[:K]
    lab = -np.ones(n, int)
    lab[centers] = np.arange(K)
    for i in order:
        if lab[i] >= 0:
            continue
        cand = (rho >= rho[i]) & (lab >= 0)
        if not cand.any():
            cand = lab >= 0
        lab[i] = lab[np.argmin(np.where(cand, Dinf[i], np.inf))]
    return lab


def random_dpc(X, m, K, eps, seed=0):
    n = len(X)
    rng = np.random.default_rng(seed)
    rep_idx = np.sort(rng.choice(n, size=min(m, n), replace=False))
    counts = epsilon_ball_count(X, rep_idx, eps)
    lab_rep = weighted_dpc(X[rep_idx], counts, K)
    nn = NearestNeighbors(n_neighbors=1).fit(X[rep_idx])
    _, idx = nn.kneighbors(X)
    return lab_rep[idx[:, 0]]


DATASETS = []
for nm in ['s-set1', 's-set2', 'D31', 'aggregation', 'flame', 'jain', 'pathbased',
           'r15', 'compound', 'spiral']:
    try:
        X, y = load_arff(nm)
    except Exception as e:
        print(f'跳过 {nm}: {e}')
        continue
    if len(X) > 3000:
        sub = np.random.default_rng(0).choice(len(X), 3000, replace=False)
        X, y = X[sub], y[sub]
    DATASETS.append((nm, X, y))

SEEDS = [0, 1, 2, 3, 4]
print(f"{'数据集':11s}{'K':>3s} | {'全量DPC':>7s} {'kNN-DPC':>8s} | {'FPS-DPC(mean±std)':>18s} {'随机DPC(mean±std)':>18s} | {'k-means':>8s} {'层次':>7s} {'DBSCAN':>7s}")
for name, X, y in DATASETS:
    n, K = len(X), len(np.unique(y))
    eps = estimate_eps(X, k=30)
    d5 = np.sort(NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X)[0][:, -1])
    full = full_dpc(X, K)
    knn = knn_dpc(X, K)
    fps_aris = [adjusted_rand_score(y, fps_dpc(X, m=min(500, n), K=K, eps=eps, seed=s)[0]) for s in SEEDS]
    rnd_aris = [adjusted_rand_score(y, random_dpc(X, m=min(500, n), K=K, eps=eps, seed=s)) for s in SEEDS]
    km = KMeans(K, n_init=20, random_state=0).fit(X).labels_
    hier = AgglomerativeClustering(K, linkage='ward').fit(X).labels_
    db = DBSCAN(eps=1.5 * np.median(d5), min_samples=3).fit(X).labels_
    ari_full = adjusted_rand_score(y, full)
    ari_knn = adjusted_rand_score(y, knn)
    ari_km = adjusted_rand_score(y, km)
    ari_hier = adjusted_rand_score(y, hier)
    mm = db >= 0
    ari_db = adjusted_rand_score(y[mm], db[mm]) if mm.sum() > 1 else float('nan')
    print(f"{name:11s}{K:3d} | {ari_full:7.3f} {ari_knn:8.3f} | "
          f"{np.mean(fps_aris):6.3f}±{np.std(fps_aris):.3f} {np.mean(rnd_aris):6.3f}±{np.std(rnd_aris):.3f} | "
          f"{ari_km:8.3f} {ari_hier:7.3f} {ari_db:7.3f}", flush=True)
