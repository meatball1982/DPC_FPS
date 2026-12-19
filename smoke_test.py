#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smoke test: 3 个高斯团 → FPS-DPC 聚类 → ARI 应 ≥ 0.9。"""
import sys, os
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clustering'))
from fps_dpc import fps_dpc, estimate_eps

X, y = make_blobs(n_samples=3000, centers=3, random_state=42, cluster_std=0.6)
eps = estimate_eps(X, k=30)
labels, _, _ = fps_dpc(X, m=300, K=3, eps=eps)
ari = adjusted_rand_score(y, labels)
print(f"ARI = {ari:.3f}")
assert ari > 0.9, f"ARI too low: {ari:.3f}"
print("SMOKE TEST PASSED")
