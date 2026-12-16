# UniFusion 第六轮 · 服务器执行入口

先读[第六轮扩展计划](第六轮扩展计划.md)和[实验矩阵](r6_matrix.csv)，再按下文实现、验证和运行。**本次交接包含实验设计、历史证据和离线检查。R6 新损失及调度入口待实现，训练尚未启动。** [早期建议](第六轮实验建议.md)保留了分组复算和假设来源，编号及顺序以扩展计划为准。

核心问题是**该算谁相对于谁的反差**。同一个人的左侧可能紧邻树影，右侧紧邻路面。P4 只比较同一段轮廓两侧的相邻区域。必须与只定位边界的 P1、沿法向取半圆的 P2、整圈外环的 P3 和打乱参照的 P5 比较，才能判断正确配对是否有额外价值。

## 可直接交给服务器 agent 的任务

> 在当前 UniFusion 的 experiment 分支，按 docs/R6/README.md、docs/R6/第六轮扩展计划.md 和 docs/R6/r6_matrix.csv 实现并执行 R6。先做只读预检，复核 R5 配对基线，新增独立入口、损失、测试、评测和断点恢复。20 步验证通过后先跑 D1–3 和 C1–3 三种子，同时准备 P 组关系缓存和 A 组免训练对照。优先保证 P1–5 的配对比较，完成核心组后按扩展条件决定追加。仅使用已有数据与本地权重，不下载权重，不覆盖历史结果。遇到缺失依赖，记录受影响的任务和路径，继续可独立完成的工作。按编号保存命令、日志、逐种子结果、配对区间和失败记录，最后给出可复查的报告。

## 1. 先做离线检查

从仓库根目录执行。示例沿用[第五轮环境](../../experiments/vif_m3fd/R5.md)，也可以把 `py` 指向服务器已有的 Python。

```bash
py="$PWD/.venv-unifusion/bin/python"
export GIT_LFS_SKIP_SMUDGE=1
git status -sb
git rev-parse HEAD
"$py" -B docs/R6/preflight.py
"$py" -B docs/R6/r6_evidence.py
"$py" -B docs/R6/probe/contrast_paths.py
"$py" -B docs/R6/probe/target_compatibility.py
```

- 前两份脚本只需标准库。[预检](preflight.py)核验 84 条计划、[固定划分](../../experiments/vif_m3fd/splits/m3fd-3690-300.json)、[R5 协议](../../reports/m3fd/r5/r5-20261216-01/protocol.json)及同种子两条分支的父摘要。[复算](r6_evidence.py)应显示 R3 Aref 与 R5 F4 有 60 个对应数值完全一致。
- 两份原图脚本使用 NumPy ≥ 1.20、Pillow，写入 `runs/vif_m3fd/r6/probe/`。期望看到 311 个历史侧窗中有 199 个反向窗，5 对展示图上逐通道最大值目标未达 VIS 下限的权重占 70.46%。这只检查源图与固定目标，无法估计全训练集比例或实际梯度。
- 服务器再分别运行以下两项。它们只读本机文件并对照 R5 记录计算 SHA-256。归档改过位置时可追加 `--r5-run /实际路径/r5-20261216-01`，指向含 `train/` 的目录。

```bash
"$py" -B docs/R6/preflight.py --parents
"$py" -B docs/R6/preflight.py --baselines
```

| 用途 | R5 归档内的相对位置 | 检查内容 |
|---|---|---|
| 新训练初始化 | `train/s{0,1,2}/F2/parent/10000_G.pth` | 对照同种子 L0 和 VIS 的共同 `parent`，从此处重置优化器 |
| B0、B1 配对基线 | `train/s{0,1,2}/F2/{L0,VIS}/2000_G.pth` | 对照各终点自己的 `sha256`，仅供基线复用 |
| F2 输出后混合与评测 | `cells/s{0,1,2}-F2-{L0,VIS}/{M3FD,MSRS}/` | 核对 `fused/` 的图片 ID、逐图指标和预测来源。F4 由 [r5_data.py](../../experiments/vif_m3fd/r5_data.py) 回溯历史归档 |

默认归档根为 `runs/vif_m3fd/r5/r5-20261216-01/`。以上检查没有验证数据、评测器和恢复状态。复用前仍需核对以下内容。

1. 保留 `data/M3FD/split.json` 和原始目录的完整配对。[compare.py](../../experiments/vif_m3fd/compare.py) 先核对基础全集，再选 3,690 个训练 ID。不要删除划分排除的图片。评测用 M3FD 300、MSRS 361、RoadScene 221、TNO 37，输入映射见 [r4_data.py](../../experiments/vif_m3fd/r4_data.py)。
2. 按 [r5_data.py](../../experiments/vif_m3fd/r5_data.py) 校验每个权重旁的协议、同名 JSON 和 `verified.json`。通过 [r5_eval.py](../../experiments/vif_m3fd/r5_eval.py) 加载旧终点还需要 `final.pt`。缺少旧输出可从已核验的终点在新目录重建。
3. 先核对 [R3 评测器](../../experiments/vif_m3fd/r3_eval.py) 的本地 Faster R-CNN、LR-ASPP 和 `runs/vif_m3fd/r3/r3-20261216-01/inputs/` 中的 FCOS。沿用仓库的 `TORCH_HOME` 缓存，[感知指标](../../experiments/vif_m3fd/r4_iqa.py) 只调用 `weights(fetch=False)`。缺权重时跳过受影响的调用，防止框架自动联网。

## 2. 实现与验收

1. 新建 `experiments/vif_m3fd/run_r6.py`，按矩阵 ID 管理依赖、续跑与报告。沿用 [r5_train.py](../../experiments/vif_m3fd/r5_train.py) 的父模型选择和微调参数。现有 F2 入口只接受 L0 或 VIS，需给 R6 单独分派。保留旧实验行为，勿用 `run_r5.py` 启动新一轮。把真正验证过的 R6 启动和恢复命令写入报告。
2. 对照 [基础损失](../../models/loss_vif.py)、[VIS 实现](../../experiments/vif_m3fd/r3_loss.py)和[更新步骤](../../experiments/vif_m3fd/gate_experiment.py)，先复现 B1 数值及梯度。固定双卡 DDP、全局批量 16、128×128、BF16 前向、FP32 损失，仅更新融合器，学习率 2e-5，每次正式微调 2,000 步。
3. [数据加载器](../../data/loaders/dataset_wogt.py) 已抽取 `rnd_h`、`rnd_w` 和 `mode`。为 R6 返回实际值，沿用[原增强变换](../../utils/utils_image.py)，同步变换支持、权重图、法向和位移，不额外消耗训练随机数。只用源图构造监督。下游标签只用于独立诊断与评测。
4. 先测人工边界、错位、双侧交换、空掩码和跨卡归一化。用种子 0 比较连续 20 步与第 10 步恢复至第 20 步的模型、优化器、调度器与两卡批次指纹。正式训练在 1、20、200、2,000 步直接比对同种子 R5 F2 的批次指纹。梯度诊断及 P 组标定见扩展计划。

## 3. 队列与交付

矩阵的 `compare` 列是分析对照，允许双向引用。排程按下表和实际缓存依赖执行。保留 `planned` 原表，在独立运行目录记录状态。

| 顺序 | 任务 | 预算与判断 |
|---|---|---|
| 先测 | 同批目标与梯度审计、A 组免训练混合、P 组全图配对缓存 | 对普通、稀疏关系、投影路径分别计时。可与首批训练并行 |
| 首批 | D1–3、C1–3 | 18 次。区分方向项强度、细尺度和空间定位的目标冲突 |
| 核心 | P1–5、A1–4 | 27 次。先保证 P 组。P3、P5 需要时补跑相同有效子集的 P4，另记成本 |
| 条件追加 | D4–6、P6–9、C4–6、A5、J1–2 | 最多 39 次。先按依赖跑种子 0，按扩展计划第五节门槛补种子或停止 |
| 复核 | 最多两个优胜配置迁移到 F4 | 另计最多 12,000 步，使用 F4 对应父权重 |

核心 F2 共 45 次、90,000 步。含条件扩展的 F2 上限为 84 次、168,000 步，不含基线重建、匹配子集补跑、F4 和评测。主指标为 FCOS 行人 AP50 和 MSRS 行人 IoU，同时检查精度、车辆、昼夜、小目标、第二检测器和修正版 Qy。已反复使用的测试集注明探索性。

用新编号在 `runs/vif_m3fd/r6/<id>/` 存协议、矩阵快照、缓存、权重、日志和任务状态，在 `reports/m3fd/r6/<id>/` 保存汇总、逐种子表、配对区间、失败项及复现命令。遇到缺失记录明确标为未运行。原始权重和大缓存留在服务器。

## 研究依据

[第五轮结果分析](R5分析.md) · [原报告](../../reports/m3fd/r5/r5-20261216-01/README.md) · [30 篇文献对照](literature/README.md) · [论文版本清单](literature/manifest.csv) · [采样与目标检查](probe/README.md) · [交互采样页](probe/edge_view.html)（在本地浏览器打开，保留仓库目录结构）
