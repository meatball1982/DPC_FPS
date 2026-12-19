# FPS-DPC：基于最远点采样的快速密度峰值聚类

FPS-DPC（Farthest-Point-Sampling Density Peak Clustering）把密度峰值聚类（DPC）的时间复杂度从
$O(n^2 d)$ 降到 $O(mnd + m^2 d)$、内存从 $O(n^2)$ 降到 $O(n + m^2)$：先用最远点采样（FPS）选出 $m$ 个
代表点均匀覆盖数据，再用 $\varepsilon$-球计数作代表点的局部密度，在代表点上跑 DPC，最后把每个原始点
指派给最近代表点的标签。用于低维密度峰型数据的快速聚类，典型场景是分子动力学（MD）轨迹的构象聚类。

本仓库是论文配套代码，包含：**数据处理**（MD 集体变量/CV 提取）、**聚类算法**（FPS-DPC 核心 + 基准
benchmark + MD 构象聚类）、**结果显示**（决策图、流程图、密度散点图）。

## 方法流程

```
原始数据 ──FPS 选代表点(m)──> ε-球计数(密度 ρ) ──> 代表点 DPC(δ/γ 选 K 中心) ──> 标签传播(最近代表点) ──> 全部 n 个点的簇标签
```

核心入口：`clustering/fps_dpc.py` 的 `fps_dpc(X, m, K, eps)` → `(labels, rep_idx, counts)`，
配合 `estimate_eps(X, k=30)` 自动估计 $\varepsilon$。

## 目录结构

```
file_codes/
├── clustering/                 # 聚类算法核心 + benchmark + MD 构象聚类
│   ├── fps_dpc.py              #   核心算法（FPS + ε-球计数 + 代表点 DPC + 标签传播）
│   ├── bench_knn_multiseed.py  #   大样本标度 / 多 seed 基准（§4.1-4.3）
│   ├── bench_ablation.py       #   消融（m / ε / K / dc_frac 敏感性，§4.4）
│   ├── bench_all_methods.py    #   与 k-means/NANI/层次/DBSCAN/eQual 对比（§4.3）
│   ├── franti_bench.py         #   Franti 形状集基准（§4.2）
│   ├── cluster_all_systems.py  #   6 个 MD 体系的构象聚类（§4.6）
│   ├── bpti_tica.py            #   BPTI（TICA IC1/IC2）
│   ├── hp35_ra_rb_cluster.py   #   HP35（两段 Cα-RMSD RA/RB）
│   ├── trp_cage_rmsd_rg.py     #   Trp-cage（RMSD/Rg）
│   ├── adk_angles_cluster.py   #   AdK（θ_NMP/θ_LID）
│   └── tau_recluster_rgree.py  #   tau 肽（Rg/Ree，IDP）
├── data_processing/            # 数据 / CV 提取
│   ├── gen_cv.py               #   生成 metadynamics 的 cv.in（Rg/RMSD/距离等 CV）
│   ├── map_residue_ca.py       #   残基号 → Cα 原子序号（parmed），生成 COM_DISTANCE cv_file
│   └── tau_rg_ree.py           #   从 tau 轨迹 PDB 算每帧 Rg + 端到端距离
├── results_display/            # 结果显示 / 绘图
│   ├── plot_decision_graph.py  #   ρ-δ 决策图（密度峰中心可视化）
│   ├── plot_fps_flowchart.py   #   FPS-DPC 三阶段流程图
│   └── md_density_fig.py       #   6 体系聚类前密度着色散点图（图 5a）
├── smoke_test.py               # 冒烟测试（先跑它验证环境）
├── requirements.txt            # pip 依赖（钉版本）
├── environment.yml             # conda 环境（等价安装）
└── README.md
```

## 环境依赖

Python 3.13（论文实验在 macOS / Python 3.13.5 上运行）。下表是**实测版本**（论文跑出结果的环境）：

| 包 | 版本 | 用途 |
|---|---|---|
| numpy | 1.26.4 | 数组/数值 |
| scipy | 1.15.3 | `ndimage` 高斯平滑、`stats`、`spatial`（密度峰/自由能面） |
| scikit-learn | 1.6.1 | `make_blobs`、`metrics.adjusted_rand_score`、`neighbors`、`manifold`（UMAP 对比） |
| matplotlib | 3.10.8 | 全部绘图 |
| pandas | 2.2.3 | 表格数据读写 |
| umap-learn | 0.5.11 | t-SNE/UMAP 对比投影 |
| mdance | 0.5.0 | NANI / eQual 对比基线 |

**Amber（AmberTools + Amber）**：仅 `data_processing/` 的 MD CV 提取与 metadynamics 需要，纯聚类与绘图
不需要。需要三个命令行工具：`cpptraj`（轨迹 CV 提取）、`parmed`（残基→原子序号）、`pmemd.cuda`（MD/metadynamics）。

## 安装

### 方式一：conda（推荐）

```bash
conda env create -f environment.yml
conda activate fps-dpc
```

### 方式二：pip

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Amber（可选，仅 MD 部分）

- **AmberTools**（`cpptraj`/`parmed`/`antechamber`/`tleap`，免费开源）：
  ```bash
  conda install -c conda-forge ambertools
  ```
- **Amber MD**（`pmemd.cuda`，GPU 生产模拟 + metadynamics）：需从
  <https://ambermd.org> 申请 Amber 许可后下载安装，`pmemd.cuda` 在 Amber 安装目录的 `bin/` 下。

## 运行

**第 0 步：冒烟测试**（验证环境装好了，应在几秒内输出 `SMOKE TEST PASSED`）：

```bash
python smoke_test.py
# ARI = 1.000
# SMOKE TEST PASSED
```

**聚类基准（benchmark）**：

```bash
cd clustering
python bench_knn_multiseed.py     # 大样本标度 + 多 seed
python bench_ablation.py          # 参数敏感性（m/ε/K/dc_frac）
python bench_all_methods.py       # 多方法对比（含 NANI/eQual，需 mdance）
python franti_bench.py            # Franti 形状集
```

**MD 构象聚类**（§4.6，6 个体系）：

```bash
cd clustering
python cluster_all_systems.py     # 统一跑 5 个体系（丙氨酸二肽/HP35/BPTI/Trp-cage/AdK）
python bpti_tica.py               # 单独跑 BPTI（TICA）
python tau_recluster_rgree.py     # tau 肽（Rg/Ree）
```

**CV 提取（Amber 部分）**：

```bash
cd data_processing
python map_residue_ca.py          # 残基→Cα 原子序号，生成 cv.in（COM_DISTANCE）
python gen_cv.py                  # 生成 Rg/RMSD/距离等 CV 定义
python tau_rg_ree.py              # 从 tau PDB 算 Rg/Ree
```

**绘图**：

```bash
cd results_display
python plot_decision_graph.py     # ρ-δ 决策图
python md_density_fig.py          # 6 体系密度散点图
```

## 数据与路径配置

脚本中的**输入/输出路径**（`DATA`、`OUT`、`D`、`BPTI` 等变量）在文件顶部定义，当前是占位符
`/PATH/TO/works_projs/...`。运行前把每个脚本顶部的这些变量改成你的本地路径：

- 基准数据：`DATA = '/PATH/TO/works_projs/785_cyy_DPC_FPS/file_data'`（含 `ra.dat`/`rb.dat`（HP35）、
  `rg.dat`/`rmsd.dat`（Trp-cage）、`theta_nmp.dat`/`theta_lid.dat`（AdK）、`alanine_fpsdpc_labels.csv` 等 CV 数据）。
- BPTI 的 TICA 数据：`BPTI = '/PATH/TO/.../PyEMMA_IPython-master/applications/bpti_msm/data'`
  （`BPTI-clustercenters.dat` + `BPTI.dtraj`，来自 PyEMMA 教程）。
- tau 轨迹：`PDB = '/PATH/TO/.../file_MD/pdbs'`（`tau_cluster_*.pdb`，BitQT 示例轨迹）。
- 输出：`OUT = '/PATH/TO/.../figures'`。

**数据未随仓库提供**（体积大 / 受许可限制），来源见论文附录；可用
`fetch_prep.py`（论文项目 `file_data/` 下）从公开源重新获取/生成。MD 轨迹由 Amber 的 metadynamics 生成，
CV 由 `cpptraj` 提取（见论文附录的逐体系 CV 实现细节）。

## 已知限制 / 待补

- MD 应用一节（§4.7，溶菌酶/转运体 metadynamics 轨迹的 FPS-DPC 聚类）随相应轨迹跑完后补充。
- `data_processing/gen_cv.py` 里各体系的原子序号是手动填的（每体系一份），复用新体系需重填。

## 许可与引用

- 代码许可：**MIT License**（见 `LICENSE`；`Copyright (c) 2026 [作者姓名]`，提交前请替换成你的真实姓名）。
- 若使用本代码，请引用论文（待补充 bibtex）。
