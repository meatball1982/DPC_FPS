#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""画 FPS + 密度计数 + 加权 DPC 的算法流程图（matplotlib，输出 PNG/SVG）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "Heiti SC", "Songti SC"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(9.5, 11.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 132)
ax.axis("off")

def box(x, y, w, h, title, lines, fc="#eef3fb", title_color="#1a5276"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fc, ec="#2c3e50", lw=1.2))
    ax.text(x + w/2, y + h - 3.2, title, ha="center", va="center",
            fontsize=11, fontweight="bold", color=title_color)
    if lines:
        ax.text(x + 2.5, y + h - 7.5, "\n".join(lines), ha="left", va="top",
                fontsize=8.8, color="#222222", linespacing=1.7)

def arrow(x, y0, y1, label=None):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                 mutation_scale=16, lw=1.4, color="#2c3e50"))
    if label:
        ax.text(x + 1.5, (y0 + y1)/2, label, ha="left", va="center",
                fontsize=8, color="#7f8c8d")

CX = 50
W = 92
# 输入
box(CX - W/2, 122, W, 9, "输入",
    ["X = {x1, ..., xn} 属于 R^d ；代表点数 m（m << n）；簇数 K；截断半径 dc"])
arrow(CX, 122, 116)

# 阶段 1
box(CX - W/2, 78, W, 38, "阶段 1　FPS 选代表点 + 密度计数　O(m·n·d)",
    ["① 随机选起点 s1，S = {s1}；",
     "② 每个点 x 维护 d(x)=到最近代表点的距离、nn(x)=最近代表点；",
     "③ 重复 m-1 次：选最远点 s* = argmax d(x) 加入 S，再更新所有点的 d(x)、nn(x)；",
     "④ count[s] = #{ x : nn(x)=s }   ← 每个代表点「代表了多少个原始点」",
     "   （Voronoi 胞内的点数 = 局部密度质量）"])
arrow(CX, 78, 72)

# 阶段 2
box(CX - W/2, 34, W, 38, "阶段 2　代表点上的加权 DPC　O(m^2·d)",
    ["⑤ 只对 m 个代表点算 m×m 距离矩阵 D；",
     "⑥ rho(s) = sum_{s' in S} count[s'] · exp(-(D(s,s')/dc)^2)",
     "     ← 把 count 作为权重加进标准 DPC 的 rho；",
     "⑦ delta(s)（到最近更高 rho 代表点的距离），gamma(s)=rho(s)·delta(s)；",
     "⑧ 按 gamma 降序 + 分隔选 K 个中心，按 rho 降序回溯指派 → lab(s)"])
arrow(CX, 34, 28)

# 阶段 3
box(CX - W/2, 10, W, 18, "阶段 3　标签传播回全量　O(n)",
    ["⑨ 每个原始点 x 的簇标签 = lab( nn(x) )",
     "    （x 落在哪个代表点的 Voronoi 胞，就继承该代表点的标签）"])
arrow(CX, 10, 4)

# 输出
box(CX - W/2, -3, W, 7, "输出", ["覆盖全部 n 个点的划分 + m 个代表构象"], fc="#e8f6e8", title_color="#1e6e1e")

fig.tight_layout()
for ext in ("png", "svg", "pdf"):
    fig.savefig(f"/PATH/TO/works_projs/785_cyy_cluster_subset/file_latex/figures/fps_dpc_flowchart.{ext}",
                dpi=160, bbox_inches="tight")
print("saved: figures/fps_dpc_flowchart.png / .svg / .pdf")
