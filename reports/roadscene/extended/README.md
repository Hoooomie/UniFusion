# RoadScene 非 MLLM 补测

使用已保存的九组原尺寸融合 PNG 和固定的 221 对 RoadScene 源图。沿用原有 MI、VIF、Qabf、Qy 的逐图分数，在同一批图上增加 14 项评分。各组均用图对算术平均汇报。18 项指标均覆盖每组全部 221 对图。

- SSIM、SCD、CC、EN、SD、SF、Nabf 使用 UniFusion 的 `Metric_torch.py`。源图和融合图都用 Pillow 转成灰度。
- NIQE 和 BRISQUE 沿用 M3FD 七组主表的 EVAFusion `no_reference.py` 口径，分别使用随包的 BasicSR 统计先验和 PIQ 0.8.0 的 SVR 权重。
- LPIPS 使用 0.1.4 的 VGG 权重，灰度复制到 RGB，沿用 128×128 切块并将最后一块锚定到图像右侧或底边。分别求与红外和可见光的平均距离。
- MUSIQ 和 MANIQA 使用 PyIQA 0.1.17 默认 KonIQ 权重。MANIQA 沿用 FP16 和 20 个均匀裁块。过短图像由 PyIQA 默认预处理缩放。
- EVAFusion 使用现有 `model_best.pt`、384 像素 processor 模式、FP16 推理和原有 `reward_value` 汇总。
- RoadScene 发布包提供配准后的源图。缺少逐图位置与类别真值，因此本次没有 mAP 或类别存在 AUC。[RoadScene 发布仓库](https://github.com/hanna-xu/RoadScene)

[18 项完整均值](roadscene-extended-summary.csv) · [覆盖度](roadscene-extended-coverage.csv) · [逐图数据](per-image/)
