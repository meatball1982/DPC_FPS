#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Franti 形状集 benchmark：FPS-DPC vs k-means/DBSCAN/层次/NANI/eQual。"""
import numpy as np, os, sys, urllib.request
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from mdance.cluster.nani import KmeansNANI
from mdance.cluster.equal import ExtendedQuality

sys.path.insert(0, '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_python')
from fps_dpc import fps_dpc, estimate_eps

BASE = 'https://raw.githubusercontent.com/deric/clustering-benchmark/master/src/main/resources/datasets/artificial/'
RAW = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data/raw'
os.makedirs(RAW, exist_ok=True)

FRANTI = ['D31', 'jain', 'flame', 'aggregation', 'compound', 'spiral', 'pathbased', 'R15']


def load_arff(name):
    fn = f'{name}.arff'
    path = f'{RAW}/{fn}'
    if not os.path.exists(path):
        urllib.request.urlretrieve(BASE + fn, path)
        print(f'  下载 {fn}')
    data = []
    in_data = False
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
    y = y - y.min()
    return X, y


def nani_labels(X, K):
    nani = KmeansNANI(data=X, n_clusters=K, metric='MSD', N_atoms=1,
                      init_type='strat_reduced', percentage=10)
    cent = nani.initiate_kmeans()
    return KMeans(n_clusters=K, init=cent, n_init=1).fit(X).labels_


def equal_labels(X, K):
    best, best_nclu = None, 10**9
    for th in np.linspace(0.5, 20, 30):
        eq = ExtendedQuality(data=X.copy(), threshold=th, metric='MSD', N_atoms=1,
                             seed_method='greedy', n_seeds=1, reject_lowd=True, min_samples=3)
        clu = eq.run()
        lookup = {X[i].tobytes(): i for i in range(len(X))}
        lab = np.full(len(X), -1, dtype=int)
        for k, members in clu.items():
            for m in members:
                lab[lookup[m.tobytes()]] = k
        nclu = len(set(lab) - {-1})
        if abs(nclu - K) < abs(best_nclu - K):
            best, best_nclu = lab, nclu
        if nclu == K:
            break
    if best is None:
        best = np.full(len(X), -1, dtype=int)
    return best


def ari_safe(y, lab):
    if lab is None:
        return 0.0
    m = lab >= 0
    return adjusted_rand_score(y[m], lab[m]) if m.sum() > 1 else 0.0


rows = []
for name in FRANTI:
    try:
        X, y = load_arff(name)
    except Exception as e:
        print(f'{name}: 加载失败 {e}'); continue
    n, K = len(X), len(np.unique(y))
    eps = estimate_eps(X, k=30)
    lab_fps, _, _ = fps_dpc(X, m=min(500, n), K=K, eps=eps)
    lab_km = KMeans(n_clusters=K, n_init=20, random_state=0).fit(X).labels_
    lab_agg = AgglomerativeClustering(n_clusters=K, linkage='ward').fit(X).labels_
    d5 = np.sort(NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X)[0][:, -1])
    lab_db = DBSCAN(eps=1.5 * np.median(d5), min_samples=3).fit(X).labels_
    lab_nani = nani_labels(X, K)
    lab_eq = equal_labels(X, K)
    r = [name, n, K, ari_safe(y, lab_fps), ari_safe(y, lab_km), ari_safe(y, lab_agg),
         ari_safe(y, lab_db), ari_safe(y, lab_nani), ari_safe(y, lab_eq)]
    rows.append(r)
    print(f"{name:12s} n={n:5d} K={K:2d}: FPS={r[3]:.3f} km={r[4]:.3f} agg={r[5]:.3f} "
          f"db={r[6]:.3f} nani={r[7]:.3f} equal={r[8]:.3f}")

hdr = ['dataset', 'n', 'K', 'FPS-DPC', 'kmeans', 'agg', 'dbscan', 'nani', 'equal']
np.savetxt('/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data/franti_bench.csv',
           np.array(rows, dtype=object), fmt='%s', delimiter=',', header=','.join(hdr), comments='')
print('\n结果已存 file_data/franti_bench.csv')
