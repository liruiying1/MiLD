# MiLD — 多时相高光谱解混

```
Y (T,L,H,W) → 编码器 → A → 逐时相解码器（端元）→ Y_hat
                 ↑
         circular window-5 时序融合（跨时相共享）
```

## 安装

```bash
pip install -r requirements.txt      # torch, numpy, scipy, matplotlib
```

## 数据

四个数据集（`synth_dataset_ex1.mat`、`synth_dataset_ex2.mat`、`tahoe_Y_1.mat`、
`neon3_data7_selected_150_patch_r100_c200.mat`，合计约 350 MB）不放进仓库，
请到 [Releases](https://github.com/liruiying1/MiLD/releases) 下载，解压/放到仓库根目录的
`dataset/` 下即可，`configs/mild.json` 中的路径已按 `dataset/...` 写好。

```
MiLD/
├── configs/  core.py  data.py  model.py  train.py  predict.py  run.py  vca.py
└── dataset/
    ├── synth_dataset_ex1.mat
    ├── synth_dataset_ex2.mat
    ├── tahoe_Y_1.mat
    └── neon3_data7_selected_150_patch_r100_c200.mat
```

## 使用

```bash
python run.py step1   --dataset syn1 --output results     # 初始化
python run.py final   --dataset syn1 --output results     # 用 config 的 best 参数训练
python run.py predict --model results/syn1/model.pt \
                      --input /path/to/synth_dataset_ex1.mat \
                      --output prediction.mat
```

`final` 产出 `results/<dataset>/prediction.mat`（`A_hat` / `A_hat_aligned` / `M_hat` / `Y_hat`）
以及供 `predict` 使用的 `model.pt`

```
python run.py final --dataset tahoe --output results     # 80 epochs
python run.py final --dataset real2 --output results     # 400 epochs
```

## 初始化方式（`configs/mild.json` 的 `init`）

| `init` | 含义 |
|---|---|
| `fcls`（默认） | 残差编码器，起点是单时相 FCLS 丰度（基线 MiLD） |
| `random` | 1×1 conv + softmax，从零开始 |
| `single` | 单时相编码器，先训辅助任务再与 MiLD 联合 |

## 目录

| 文件 | 作用 |
|---|---|
| `run.py` | 命令行入口（`step1` / `final` / `predict`） |
| `core.py` | 数据集规格与加载、对齐；指标与绘图作为可选工具函数保留（CLI 不调用） |
| `vca.py` | VCA 端元提取 |
| `data.py` | 第 1 步：每时相 VCA + FCLS/CLS |
| `model.py` | MiLDNet、时序融合、单时相编码器 |
| `train.py` | 训练循环（三种 `init` 统一返回同一结构） |
| `predict.py` | 从检查点推理 |
| `configs/mild.json` | 唯一参数文件：datasets / fixed / best / curriculum / init |

## 评估（可选）

`core.compute_metrics` / `core.plot_*` 保留为工具函数（NRMSE_A/E/Y、SAD、SRE、ASC error），
供论文表格或单独脚本调用；`run.py` 本身只写 `prediction.mat`。

## 五个数据集与最佳参数

| dataset | 尺寸 (L,P,H,W,T) | sigma | epochs | reduction | 有真值 |
|---|---|---:|---:|---:|---|---|---|
| syn1 | 224,3,50,50,6 | 0.0 | 400 | 16 |  是 |
| syn2 | 198,4,50,50,15 | 0.0 | 400 | 16 |  是 |
| syn3 | 224,3,50,50,6 | 0.0 | 400 | 16 | 是 |
| real2 | 150,4,100,100,5 | 0.8 | 400 | 16 |  否 |
| tahoe | 173,3,150,110,6 | 0.8 | 80 | 32 | 否 |

参数在 `configs/mild.json` 的 `best` 段。`real2` / `tahoe` 没有真值，只报告 `NRMSE_Y` 与 `SAD`。

