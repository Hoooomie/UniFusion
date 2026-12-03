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

输出包含原尺寸融合 PNG 和每个分片的逐图 MI、VIF、Qabf、Qy。正式结果按相同的 300 个测试 ID 求平均。DINOv3 材料适用仓库附带的 [DINOv3 License](../../dinov3/LICENSE.md)。
