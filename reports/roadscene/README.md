# RoadScene 跨数据集评测

使用 UniFusion 发布包 `testsets.rar` 中 `trainsets/RoadScene` 的 221 对配准红外与可见光图。按文件主名配对并核对原始尺寸。[RoadScene 发布仓库](https://github.com/hanna-xu/RoadScene) · [配对清单](roadscene-pairs.csv)

权重沿用既有七组 M3FD 主表，另加入去输入跳连与 160×160 训练裁块两组从头训练的最终 G。六个本地版本均用 M3FD 3,690 对训练图。作者组加载 UniFusion 发布包 `Model.rar` 中 `Model/Infrared_Visible_Fusion/G.pth`，实际训练清单未知。ReFusion 和 TDFusion 使用各自的公开权重。所有权重在本轮开始前固定，RoadScene 仅用于推理评测。[权重清单与本地路径](roadscene-weights.tsv) · [第三方权重版本](../../docs/UniFusion_执行方案.md)

在 A100 上使用容器的 PyTorch `2.1.0a0+32f93b1` 和 BF16 autocast 推理。UniFusion 沿用模型自身的尺寸填充和输出裁切，ReFusion 和 TDFusion 沿用各自的亮度输入、单图归一化和色度恢复。所有指标均基于量化后的 8 位 PNG，MI 与 VIF 对两路源图分别计算后求和。逐图核对样本 ID、输出尺寸、PNG 完整性和指标有限性，共 1,989 张融合图。[UniFusion 推理入口](../../experiments/vif_m3fd/compare.py) · [第三方推理入口](../../experiments/vif_m3fd/evaluate_external.py)

两个入口都可通过 `--test-data` 指定包含 `ir/` 和 `vi/` 子目录的数据根目录。UniFusion 入口还需设置 `--checkpoint` 及对应的模型参数。作者 G 使用两块重建，其余六个本地 checkpoint 使用四块，ViT-B/16 组指定 `--backbone vitb16`，窗口化 MoT 组指定 `--variant joint`，去输入跳连组加 `--no-input-skip`。

[均值汇总](roadscene-summary.csv) · [逐图指标](per-image/) · [报告正文](../../docs/Experiment.md#roadscene-跨数据集评测)

补测了 14 项非 MLLM 指标。扩展表汇总同一批 221 对图上的全部 18 项结果。[扩展评测协议与数据](extended/README.md)

语义与冲突门控的 16 组消融覆盖完整 RoadScene 和 T&R 代理集，另有同环境 4:1 校准基线。详见[评测说明](value-grid-s0/README.md)与[离线热力图](value-grid-s0/index.html)。
