# M3FD 复现实验

本分支公开原版 Cross-Attention 和 8×8 窗口化 MoT 的 M3FD 训练与评测代码。正式实验使用批量 16、128×128 裁块、种子 0 和 10,000 步。双层变体每步先更新适配器与源图重建分支，再刷新特征，用独立 Adam 更新融合分支。外层初始学习率为 2e-4，两层均按步指数衰减至各自初值的十分之一。已训练权重、实际参数和指标见 [checkpoint 清单](../../checkpoints/README.md)。

## 环境

正式实验使用 Python 3.10、PyTorch 2.9.0 和 CUDA 12.8 wheel。以下命令在仓库根目录运行。

```bash
python3.10 -m venv .venv-unifusion
source .venv-unifusion/bin/activate
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r experiments/vif_m3fd/requirements.txt
```

## 数据与划分

[统一数据目录](../../data/README.md) · [模型入口](../../models/README.md) · [第三轮实验](R3.md) · [第四轮三模型四库补测](R4.md) · [第五轮 VIS 监督与融合器消融](R5.md)

1. 从 [TarDAL 的官方数据入口](https://github.com/JinyuanLiu-CV/TarDAL#download) 下载 `M3FD_Fusion.zip`，保留原始压缩包。
2. 运行数据准备脚本。它下载固定版本的 M3FD 镜像，从镜像中剔除 300 个官方测试 ID，并检查训练与测试内容哈希。
3. 3,900 对完整训练划分使用生成的 `data/M3FD/split.json`。3,690 对筛查划分使用随代码附带的 `splits/m3fd-3690-300.json`。它从训练侧去掉 210 个高相似候选 ID，两套划分的测试图都是同一批 300 对。

```bash
python experiments/vif_m3fd/prepare_data.py --test-archive /path/to/M3FD_Fusion.zip
```

这两套都是本分支的训练划分。权重清单提供了用于对应各次运行的划分 SHA-256。原始图像及百度网盘压缩包应另外取得。

## 从头训练

从 [Meta 的 DINOv3 发布页](https://github.com/facebookresearch/dinov3#pretrained-models) 取得 ViT-S/16 的 LVD-1689M PyTorch 权重，放到 `weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`。本次实验用的文件 SHA-256 是 `08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d`。

下面复跑原版 Cross-Attention 4:1。MoT 变体将 `--variant original` 改成 `--variant joint`，并给该次运行单独的输出目录。早期 3,900 对联合优化采用 `--optimization joint --rec-depth 2` 和默认的数据清单。内层学习率由 `--inner-lr` 指定。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
  experiments/vif_m3fd/compare.py train --variant original \
  --optimization bilevel --rec-depth 4 --inner-lr 8e-4 \
  --steps 10000 --batch 16 --patch-size 128 --workers 3 --seed 0 \
  --split-manifest experiments/vif_m3fd/splits/m3fd-3690-300.json \
  --output runs/vif_m3fd/reproduce-xattn-4to1
```

`latest.pt` 包含可恢复训练的优化器、调度器和 EMA 状态。训练完成后保存 `final.pt`。对 `final.pt` 评测时，将命令中的 `train` 改为 `test`，其余参数沿用训练设置，输出目录也相同。

## 评测发布的权重

发布文件是完整的 G 模型参数，包含冻结的 DINOv3 骨干。评测时直接传入 `--checkpoint`。选择清单中的架构、重建深度和数据划分。下面用单卡测原版 4:1，复跑正式评测的四卡分片时可把进程数改为 4 并提供四张可见 GPU。

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 \
  experiments/vif_m3fd/compare.py test --variant original --rec-depth 4 \
  --split-manifest experiments/vif_m3fd/splits/m3fd-3690-300.json \
  --checkpoint checkpoints/m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth \
  --output runs/vif_m3fd/eval-published-xattn-4to1
```

输出包含原尺寸融合 PNG 和每个分片的逐图 MI、VIF、Qabf、Qy。正式结果按相同的 300 个测试 ID 求平均。DINOv3 材料适用仓库附带的 [DINOv3 License](../../models/backbones/dinov3/LICENSE.md)。

## 浅层主干与空间门控，seed 0

从仓库根目录运行。使用上文实验环境和官方测试压缩包，另安装 pytest。需要本地 DINOv3 ViT-S/16 和公开的 4:1 原版 G 实体文件。完整流程使用原尺寸测试图、官方检测标注和 torchvision 的冻结 COCO_V1 检测器。

```bash
source .venv-unifusion/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python experiments/vif_m3fd/prepare_data.py --test-archive ../UniFusion_legacy/data/raw/M3FD_Fusion.zip
python experiments/vif_m3fd/gate_labels.py
python experiments/vif_m3fd/gate_windows.py
python -m pytest -p no:cacheprovider -q experiments/vif_m3fd/test_gate*.py
python experiments/vif_m3fd/run_gate.py --max-gpus 6
python experiments/vif_m3fd/gate_stats.py
python experiments/vif_m3fd/gate_figures.py
```

- `gate_labels.py` 读取官方检测 ZIP 的目录和 XML 区间，校验 CRC 及各类目标数。窗口脚本对齐 300 个 ID，重新计算 311 个窗口并逐项验证源图明暗方向。
- `run_gate.py` 每 5 秒检查一次 GPU，只使用连续空闲至少 10 秒、无计算进程且显存占用低于 1 GiB 的卡。可用 `CUDA_VISIBLE_DEVICES` 限制物理卡号或 UUID。单训练任务固定两卡，评测单卡。命令可重复执行，训练按 `latest.pt` 恢复，协议不匹配会报错。使用 `--train-only` 跳过评测。
- 输出保存在 `runs/vif_m3fd/gate-s0/`。每组先跑独立 20 步检查，A01 在第 10 步中断并恢复。正式 E 组 10k 步，A 组从 E2 的 10k G 重新初始化优化器，训练 2k 步。按原始 G 评测。不要将不同实验混入同一输出目录。
- `compare.py` 在原版 VIF、四块重建、ViT-S/16 设置下增加 `--experiment E0|E2|E3|Aref|A00|A01|A0R`。E2 只保留浅层跳连，E3 使用冻结随机 ViT，A 组训练必须指定 `--init-checkpoint` 为 E2 的 G。Aref 只训练融合头，A00 加入局部门控，A01 和 A0R 分别引入冻结预训练及随机 ViT。门控学习率默认为 2e-4，融合网络为 2e-5。冲突图通道固定为零。恢复和独立评测时使用相同的实验名。
- `gate_eval.py` 加载独立权重，与训练末态逐项核对。门控图使用 16 位 PNG 存储，除以 65535 还原增益系数 g。A01 的 `identity` 固定 g=0.5，`shuffle` 使用同一置换打乱两路 patch。延迟为整图模型推理，不含读写，预热 20 次再同步计时 100 次。
- `gate_stats.py --available` 可提前汇总已经完成的组。每组都有 `flanks.csv`、`people.csv`、`predictions.json` 和两份按图重采样的 NPZ。重算已有统计时加 `--refresh`。运行完整汇总时会验证父模型、骨干、共享初始化和第 1、20、200 步的两卡输入指纹。区间按相同图像 ID 配对重采样 5,000 次，AP 使用 101 点插值，并按每次重采样的预测及真值重复次数重算。
- VIF 计算的局部方差对浮点精度敏感。新实验仅在计算该指标时显式使用 IEEE FP32 卷积；训练及 BF16 模型推理设置沿用原协议。输入裁剪、检测器和诊断扰动均不得根据测试分数调参。

## 显式反差冲突图，seed 0

在上一轮 E2 及其 A 组对照完成后，从仓库根目录、同一实验环境执行下列命令。默认队列只处理上一轮。加入 `--conflict` 后只调度下表三组，沿用队列锁和空闲 GPU 筛选，状态单独写入 `conflict-jobs.json`。

| 组别 | 局部细节与冲突图以外的输入 | 无冲突图对照 |
|---|---|---|
| A10 | 无 | A00 |
| A11 | 冻结的预训练 DINOv3 ViT-S/16 | A01 |
| A1R | 与 E3 相同的冻结随机 ViT-S/16 | A0R |

~~~bash
python experiments/vif_m3fd/probe_conflict_map.py --test-only
python -m pytest -p no:cacheprovider -q experiments/vif_m3fd/test_gate*.py
python experiments/vif_m3fd/run_gate.py --conflict --max-gpus 6
python experiments/vif_m3fd/gate_stats.py --conflict
~~~

- 复用[三通道冲突图](conflict_map.py)。在两源几何增强后、归一化和反射填充前，取 8、16、32 像素的轴向邻域。两源明暗方向相反时，较弱的反差从 5 到 20 个灰度级线性计分。各尺度对有效方向取均值，再做 8×8 平均池化。只给超出原图的网格补零。计算不读取标注和融合图。
- 继续使用 67 通道门控头，冲突图占最后三个通道。预训练特征只控制两路跳连的相对增益。每组先独立检查 20 步，A11 在第 10 步中断并恢复。正式微调重新加载同一个 E2 最终 G，重置 Adam，沿用融合损失，融合网络和门控器分别固定学习率 2e-5、2e-4。保存 500 和 2,000 步权重，主表使用 2,000 步。
- 独立 G 评测需指定训练时相同的 `--experiment`。三组都做 `identity` 和 `roll` 诊断，分别固定 g=0.5、在补零前将冲突图沿两轴各平移半幅并循环回绕。A11 和 A1R 另做 `shuffle`，对两路 token 做相同的空间置换。每次只改变一种输入。
- 在 `runs/vif_m3fd/gate-s0/` 下单独生成 `conflict-summary.csv` 和 `conflict-paired.csv`。差值按实验组减对照组计算。`conflict-interaction.csv` 在同一组图像重采样上计算 (A11 − A10) − (A01 − A00)，缺口 D 取负值，正值表示有协同迹象。
- `conflict-screening.csv` 列出 A11 相比 Aref 的四项点估计与[复跑标准](../../docs/实验计划.md)。反向 D 至少降低 2，同向 D 增幅不超过 1，Qabf 降幅不超过 0.01，行人 AP50 降幅不超过 1 个百分点。AP 在 CSV 中按 0 到 1 表示。先读 300 张发现集，267 张子集用于敏感性分析。结合配对区间和有效样本数判断是否值得复跑。

## 语义和冲突信息的 4×4 位置消融

从仓库根目录执行，使用前两轮相同的环境与 seed 0 的 E2。复用 A00、A10、A01、A11 的原始评测文件及按图重采样结果，新增 B01 至 B12。矩阵的行表示 DINOv3 语义特征，列表示显式冲突图。所有组都保留局部细节门控。

| 语义 / 冲突 | off | gate | value | both |
|---|---|---|---|---|
| off | A00 | A10 | B01 | B02 |
| gate | A01 | A11 | B03 | B04 |
| value | B05 | B06 | B07 | B08 |
| both | B09 | B10 | B11 | B12 |

~~~bash
source .venv-unifusion/bin/activate
python -m pytest -p no:cacheprovider -q experiments/vif_m3fd/test_gate*.py
python experiments/vif_m3fd/run_gate.py --value-grid --max-gpus 6
~~~

- 默认执行 20 步检查、第 10 步断点恢复、独立 G 重载、2,000 步微调、整图评测、干预和统计。可单独加 `--smoke-only` 或 `--train-only`。同一命令再次运行会复用已完成的步骤。训练状态见 `runs/vif_m3fd/gate-s0/value-jobs.json`。
- 单独调用 `compare.py` 时，`--experiment B06` 与 `--semantic-route value --conflict-route gate` 等价。两个位置选项须成对使用。独立推理与恢复训练均使用原实验配置。
- G 表示外部空间门控，X 表示第一轮双向通道注意力的 V 分支。A0 接收 VIS 的语义残差，B0 接收 IR 的语义残差。冻结的 ViT 只计算一次每路 token。G 和 X 共享每路 384→16 投影，X 再做 16→64 零初始化投影和双线性上采样。经 tanh 限幅后乘原 V 逐样本、逐通道的空间 RMS，尺度项停止梯度。冲突分支使用两方向共享的无偏置 3→8 投影，上采样后逐头乘以 1 + 0.5 tanh(投影值)。两者共用时先缩放原 V 再加语义残差。第一轮之后保留原注意力结构。
- 微调沿用 A 组损失、学习率、样本序列与评测口径。检查关闭门控、移除单条 V 注入、打乱语义位置及错移冲突图，各项只对启用相应信号的模型执行。关闭 V 路径时保留外部 G。记录干预前后的逐图误差和反向缺口差值。
- 队列自动生成离线报告 `reports/m3fd/value-grid-s0/index.html`。独立重建使用 `python experiments/vif_m3fd/gate_grid.py`。保留该目录内的 CSV 和 images 子目录。报告支持 300 对及 267 对子集、16 组指标热力图、120 对配对比较与同场景局部放大。所有区间使用 5,000 次按图配对重采样，限于当前训练种子。报告不合并各项指标打分。

## 固定权重跨数据集评测

在已有 16 组 seed 0 结果及本地 4:1 权重的基础上，可复用[外部红外评测](../../reports/roadscene/value-grid-s0/README.md)、[跨任务评测](../../reports/transfer/value-grid-s0/README.md)和 [MSRS 掩码与分割评测](../../reports/msrs/value-grid-s0/README.md)。各报告列出输入来源、数据校验和重建命令。推理队列沿用空闲 GPU 检查和同一把套件锁，每次最多 6 张卡。统计阶段仅用 CPU。运行 `python experiments/vif_m3fd/benchmark_dashboard.py` 从各份结果重建[汇总交互报告](../../reports/transfer/value-grid-s0/index.html)。

## 第二轮冲突与极性消融

[实验矩阵、运行和指标说明](POLARITY.md)涵盖 A11、B12 和 E0ft。独立队列入口为 `run_polarity.py`，输出位于 `runs/vif_m3fd/polarity-s0/`。
