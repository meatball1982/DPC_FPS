#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FPS + 密度计数 + 加权 DPC —— 采样是聚类前提的 FPS 版本。

思路：FPS 是「均匀覆盖」选点，选出的 m 个代表点把空间铺满，但代价是密度信息丢失
（代表点间距接近，标准 DPC 的 ρ 在它们身上几乎相等、密度峰被抹平）。修法：选点时
顺手给每个代表点记一个「周围有多少原始点」的密度计数 count[s]（ε-球计数），在 DPC 的
ρ 里把 count 作为权重加回去，从而在 O(m·n·d + m²·d) 内保留密度峰结构。

count 本质上是一个「密度 oracle」：它与 density_oracle.py 里 k-NN/GMM/Flow 的
log_density 同属「逐点密度估计」，只是这里是按代表点分段常数的 ε-球计数。

流程（3 阶段）：
  阶段1  FPS 选 m 个代表点                          O(m·n·d)
  阶段2  每个代表点做 ε-球计数 count[s]             O(输出)
  阶段3  代表点上加权 DPC（ρ 加 count 权重）+ 传播    O(m²·d + n)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors


# ------------------------------------------------------------------ 阶段 1：FPS
def fps_select(X: np.ndarray, m: int, seed: int = 0) -> np.ndarray:
    """最远点采样选 m 个代表点，返回其在 X 中的索引。O(m·n·d)。"""
    n = X.shape[0]
    m = min(m, n)
    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(n))]
    d = pairwise_distances(X, X[selected[0]:selected[0] + 1]).ravel()
    for _ in range(1, m):
        s = int(np.argmax(d))                          # 离已选集合最远的点
        selected.append(s)
        nd = pairwise_distances(X, X[s:s + 1]).ravel()
        np.minimum(d, nd, out=d)                       # 更新到最近代表点的距离
    return np.array(selected)


# ------------------------------------------------------------------ 阶段 2：ε-球计数
def epsilon_ball_count(X: np.ndarray, rep_idx: np.ndarray, eps: float) -> np.ndarray:
    """count[s] = #{x : dist(x, rep_s) <= eps}。用 ball-tree 半径查询。"""
    nn = NearestNeighbors(radius=eps).fit(X)
    cnt = [len(idx) for idx in nn.radius_neighbors(X[rep_idx], return_distance=False)]
    return np.array(cnt, dtype=np.float64)


def estimate_eps(X: np.ndarray, k: int = 30, n_sample: int = 2000, seed: int = 0) -> float:
    """用 k-NN 距离估计局部尺度 ε（取采样点上第 k 近邻距离的中位数）。"""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), size=min(n_sample, len(X)), replace=False))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, _ = nn.kneighbors(X[idx])
    return float(np.median(dist[:, -1]))


# ------------------------------------------------------------------ 阶段 3：加权 DPC
def weighted_dpc(X_rep: np.ndarray, counts: np.ndarray, K: int,
                 dc_frac: float = 0.02, rho_mode: str = "count",
                 dc_multiplier: float = 1.0) -> np.ndarray:
    """在 m 个代表点上跑 DPC，返回代表点标签 0..K-1。

    rho_mode（实测 count 更好）：
      'count'    （主）：rho = counts（纯 ε-球质量，尖锐、保密度峰）
      'weighted' （消融）：rho = counts @ exp(-(D/dc)^2)，count 作权重平滑
    实测结论：weighted 的高斯平滑把相邻代表点的 count 互相抹平、糊掉密度峰，
    ARI 反而更低（D31 m=800：count 0.925 vs weighted 0.781），故 count 为主、weighted 作消融。
    """
    D = pairwise_distances(X_rep)                        # 对角线 0
    m = len(X_rep)
    off = D[np.triu_indices(m, 1)]                       # 非对角距离（不含对角线）
    dc = float(np.quantile(off, dc_frac)) * dc_multiplier  # 按代表点间距的分位数 × 倍数
    c = counts.astype(np.float64)
    if rho_mode == "weighted":
        rho = c @ np.exp(-(D / dc) ** 2)                 # 对角线 0 → self 贡献 count[s]
    elif rho_mode == "count":
        rho = c.copy()
    else:
        raise ValueError(f"rho_mode={rho_mode!r}，应为 'weighted' 或 'count'")
    Dinf = D.copy()
    np.fill_diagonal(Dinf, np.inf)                       # δ/中心/指派用（排除自身）

    n = len(X_rep)
    order = np.argsort(-rho)
    delta = np.zeros(n)
    delta[order[0]] = Dinf[order[0]].max()
    for i in order[1:]:
        denser = rho > rho[i]
        delta[i] = Dinf[i, denser].min() if denser.any() else Dinf[i].max()
    gamma = rho * delta

    centers: list[int] = []
    for p in np.argsort(-gamma):
        if len(centers) >= K:
            break
        if all(Dinf[p, c] > dc for c in centers):
            centers.append(int(p))
    while len(centers) < K:
        for p in np.argsort(-gamma):                 # 取下一个不在 centers 的最高 γ 点，避免死循环
            p = int(p)
            if p not in centers:
                centers.append(p)
                break

    cid = -np.ones(n, int)
    cid[centers] = np.arange(len(centers))
    for i in order:                                     # 按 ρ 降序回溯指派
        if cid[i] >= 0:
            continue
        cand = (rho >= rho[i]) & (cid >= 0)
        if not cand.any():
            cand = cid >= 0
        cid[i] = cid[np.argmin(np.where(cand, Dinf[i], np.inf))]
    remap = {c: k for k, c in enumerate(np.unique(cid[cid >= 0]))}
    return np.array([remap[c] for c in cid])


# ------------------------------------------------------------------ 完整流程
def fps_dpc(X: np.ndarray, m: int, K: int, eps: float,
            dc_frac: float = 0.02, seed: int = 0, rho_mode: str = "count",
            dc_multiplier: float = 1.0):
    """完整流程，返回 (labels_full, rep_idx, counts)。labels_full 覆盖全部 n 个点。"""
    rep_idx = fps_select(X, m, seed)
    counts = epsilon_ball_count(X, rep_idx, eps)
    lab_rep = weighted_dpc(X[rep_idx], counts, K, dc_frac, rho_mode, dc_multiplier)
    nn = NearestNeighbors(n_neighbors=1).fit(X[rep_idx])
    _, idx = nn.kneighbors(X)                          # 每个原始点 -> 最近代表点
    return lab_rep[idx[:, 0]], rep_idx, counts


# ------------------------------------------------------------------ 保稀有 FPS 变体
def local_density(X: np.ndarray, eps: float) -> np.ndarray:
    """ε-球密度：每个点 x 的 ε 邻域内点数（供保稀有 FPS 选点用）。"""
    nn = NearestNeighbors(radius=eps).fit(X)
    return np.array([len(idx) for idx in nn.radius_neighbors(X, return_distance=False)],
                    dtype=np.float64)


def fps_select_rare(X: np.ndarray, m: int, rho: np.ndarray, alpha: float = 1.0,
                    seed: int = 0) -> np.ndarray:
    """【实验不支持，暂不用】密度加权 FPS：score(x) = d(x)·rho(x)^alpha，选 argmax。

    实测（run_fps_rare.py）未带来 ARI 提升，α 调大反而变差。原因：保稀有其实由 count
    本身承担——离群点 ε-球计数小 → ρ 小 → 不被 DPC 判成峰；稀有密集小团 count 高 → ρ 高 →
    被识别为峰。且「稀有簇一个代表都分不到」的失败模式与「稀有簇与普通簇重叠到不可分」
    是同一区间，采样救不了 DPC 本来就分不开的情况。故保留作对照，论文亮点写成
    「count 天然保稀有」，不用此变体。
    """
    n = X.shape[0]
    m = min(m, n)
    rho = np.asarray(rho, dtype=np.float64)
    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(n))]
    d = pairwise_distances(X, X[selected[0]:selected[0] + 1]).ravel()
    # 归一化：d(距离尺度~5) 与 rho(计数尺度~30) 量纲不同，直接相乘会让 rho 淹没 d，
    # 退化成「先挑最密点」而非「既远又密」；都缩到各自中位数尺度再乘。
    for _ in range(1, m):
        d_norm = d / (np.median(d) + 1e-9)
        r_norm = rho / (np.median(rho) + 1e-9)
        score = d_norm * (r_norm ** alpha)
        s = int(np.argmax(score))
        selected.append(s)
        nd = pairwise_distances(X, X[s:s + 1]).ravel()
        np.minimum(d, nd, out=d)
    return np.array(selected)


def fps_dpc_rare(X: np.ndarray, m: int, K: int, eps: float, alpha: float = 1.0,
                 dc_frac: float = 0.02, seed: int = 0, rho_mode: str = "count"):
    """【实验不支持，暂不用】保稀有 FPS-DPC 完整流程（见 fps_select_rare 说明）。"""
    rho = local_density(X, eps)
    rep_idx = fps_select_rare(X, m, rho, alpha, seed)
    counts = rho[rep_idx]                              # 代表点的 ε-球密度 = count
    lab_rep = weighted_dpc(X[rep_idx], counts, K, dc_frac, rho_mode)
    nn = NearestNeighbors(n_neighbors=1).fit(X[rep_idx])
    _, idx = nn.kneighbors(X)
    return lab_rep[idx[:, 0]], rep_idx, counts
