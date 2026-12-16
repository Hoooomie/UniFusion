# 数据目录

从仓库根目录运行 `python -m data`，列出本机已准备的数据集、压缩包和共享权重。命令只读，检查成对文件的 ID、重复文件名和 M3FD 划分。未安装的可选数据集不显示。它不解码图像，也不代替实验脚本的哈希校验。

## 放在哪里

| 用途 | 路径 | 说明 |
|---|---|---|
| M3FD | `data/M3FD/{train,test}/{ir,vi}/` | 红外和可见光的文件名一致。测试标注放在 `data/M3FD/labels/` |
| MSRS | `data/MSRS/test/{ir,vi,Segmentation_labels}/` | 分割评测使用 361 对图和对应掩码 |
| PET–MRI | `data/PET-MRI/{train,test}/{MRI,PET}/` | 训练 249 对，测试 20 对，见 [固定划分](../experiments/pet_mri/README.md) |
| 其他任务 | `data/{MEFB,MFIF,MIF}/{train,test}/` | MEFB 使用 under、over，MFIF 使用 A_Y、B_Y，MIF 使用 A、B |
| 原始压缩包 | `data/archives/` | 包括 M3FD、MSRS、RoadScene 和三种医学数据。保留原始文件供复核 |
| 跨数据集评测 | `data/benchmarks/{external-grid-s0,transfer-grid-s0}/` | 脚本生成的成对输入，分别使用 ir、vi 和 a、b |
| Python 代码 | [loaders/](loaders/) 和 [select_dataset.py](select_dataset.py) | 数据读取与选择。路径定义在 [utils/paths.py](../utils/paths.py) |

## 准备 M3FD

把官方测试包放到 `data/archives/M3FD_Fusion.zip`，再运行以下命令。已有 `split.json` 时，准备脚本会跳过下载和写入。也可以用 `--test-archive` 指定其他位置，或用 `--staging` 更换镜像缓存目录。

```bash
python experiments/vif_m3fd/prepare_data.py
python -m data
```

[完整复现步骤](../experiments/vif_m3fd/README.md)给出了下载入口。默认划分为 3,900 对训练图和 300 对测试图。第三轮使用[筛查后的清单](../experiments/vif_m3fd/splits/m3fd-3690-300.json)从训练集选取 3,690 对，沿用相同的测试集。无需复制或删除图像。其他任务可参考[上游数据下载说明](source.txt)。

## 兼容旧实验

- 配置中的 `data/` 和 `weights/` 从仓库根目录解析。旧版 `Dataset/trainsets/<名称>/` 和 `Dataset/testsets/<名称>/` 会按各自的划分查找。自定义数据可在 [options/](../options/) 中使用绝对路径。
- MSRS、外部红外和迁移评测在 `runs/vif_m3fd/<实验>/inputs` 建立指向数据的相对软链接，保留历史协议中的路径。已有的独立输入目录会继续使用。新位置缺少压缩包或探测器权重时，脚本仍会查找旧缓存。
- 复跑早期跨库对照时，`data/legacy/` 可指向包含 `data/raw/` 和 `data/manifests/` 的旧项目。未设置时沿用相邻的 `UniFusion_legacy`。也可以按各脚本的 `--legacy` 参数指定。
- 原始数据、缓存、预训练权重和运行目录均由 Git 忽略。备份数据时请备份真实目录，单独复制软链接无法带走目标文件。
