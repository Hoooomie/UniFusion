# M3FD 模型迁移到多曝光、多焦点和医学图像融合

[离线交互报告](index.html) · [均值和中位数](summary.csv) · [逐图分数](per-image.csv) · [配对区间](paired.csv) · [论文对照](vs-paper.csv) · [MSRS 补测](../../msrs/value-grid-s0/README.md)

## 结论

固定 M3FD 训练得到的 16 组 seed 0 权重及本地 4:1 基线 E0-old，逐一在 973 对输入上评测。另用 PET–MRI 专用权重在留出的 20 对切片上复测，总计 16,561 张输出。没有在新任务上更新参数或选择检查点。

- **多曝光和多焦点**。16 组在 MEFB 的 MI、VIF、CC 及 MFIF 的 MI、VIF、CC、Qabf 均高于 E0-old，但均低于论文相应数字。论文描述了任务训练，另在 §4.5 指出多焦点评测没有专门微调。起始权重、处理流程和样本清单无法全部对齐，只比较数值。
- **注意力注入**。A11 只用双门控，B10 增加语义 V 注入，B12 再增加冲突 V 调制。相对 A11，B12 在 MFIF 的 MI、VIF、CC、Qabf 分别下降 0.03442、0.00486、0.00187、0.00100。四项差值的 95% 配对区间均低于零。MEFB 上 VIF、CC 降低，MI 区间跨零。将两个信号都送入注意力未带来一致的迁移收益。
- **医学融合**。Harvard 公开版 810 对上，16 组均比 E0-old 有更高的 MI、VIF 和更低的 SCD、CC、Qabf。分模态看，Qabf 在 PET–MRI 和 CT–MRI 均上升，在 SPECT–MRI 下降。20 对留出切片上，全部 16 组的五项指标都低于本地 PET–MRI 专用模型。该结果仅描述图像指标。

### 论文表格与本轮结果

| 数据 | 配置 | MI | VIF | CC | Qabf | PSNR (dB) |
|---|---|---:|---:|---:|---:|---:|
| MEFB | [论文表 1](https://arxiv.org/html/2603.14214v1#S4.T1) | 6.861 | 1.484 | 0.906 | — | 59.219* |
| MEFB | E0-old | 5.4349 | 1.3429 | 0.8549 | 0.6366 | 8.1194 |
| MEFB | A11 | 6.2067 | 1.3990 | 0.8664 | 0.6544 | 8.2677 |
| MEFB | B10 | 6.2038 | 1.3976 | 0.8660 | 0.6540 | 8.2493 |
| MEFB | B12 | 6.2004 | 1.3976 | 0.8661 | 0.6541 | 8.2545 |
| MFIF | [论文表 2](https://arxiv.org/html/2603.14214v1#S4.T2) | 6.253 | 1.159 | 0.973 | 0.685 | — |
| MFIF | E0-old | 4.3478 | 0.9434 | 0.9190 | 0.5700 | 16.9539 |
| MFIF | A11 | 4.7737 | 1.0072 | 0.9377 | 0.5928 | 19.2578 |
| MFIF | B10 | 4.7362 | 1.0019 | 0.9356 | 0.5916 | 19.1327 |
| MFIF | B12 | 4.7393 | 1.0023 | 0.9358 | 0.5918 | 19.1485 |

\* 论文 PSNR 不计胜负。按[公开实现](../../../Metric/Metric_torch.py)的双源误差，设 A、B、F 为 8 位灰度图，MSE 为逐像素平方误差的均值。

~~~text
(MSE(F,A) + MSE(F,B)) / 2 = MSE(F,(A+B)/2) + MSE(A,B)/4
PSNR(F) ≤ 10 log10(4 × 255² / MSE(A,B))
~~~

每对图以上式求上界，再按图平均，得到 **11.033871 dB**。100 对中上界最高者也仅 18.405111 dB。当前样本和代码无法得到论文的 59.219 dB，原因尚未确认。未平移或缩放实测结果。[逐图上界](psnr-ceiling.csv)

### 医学融合

| 数据 | 配置 | MI | VIF | SCD | CC | Qabf |
|---|---|---:|---:|---:|---:|---:|
| Harvard810 | E0-old | 2.6899 | 0.5617 | 1.2422 | 0.8523 | 0.5499 |
| Harvard810 | A11 | 2.7401 | 0.5804 | 1.0322 | 0.8400 | 0.5459 |
| Harvard810 | B12 | 2.7436 | 0.5817 | 1.0324 | 0.8409 | 0.5449 |
| PET20 | B12 | 2.6448 | 0.6075 | 1.1663 | 0.8360 | 0.6090 |
| PET20 | PET-4to1 | 3.5279 | 0.7392 | 1.4410 | 0.8532 | 0.7011 |

[论文图 3](https://arxiv.org/pdf/2603.14214v1#page=6)报告 MI、VIF、SCD、CC、Qabf 的分布。医学任务没有逐图清单及精确均值表，未从图形估读分数。下图展示本轮四组配置，横线为中位数，圆点为均值。

![跨任务指标分布](distributions.png)

## 数据与口径

- [MEFB](https://github.com/xingchenzhang/MEFB) 用完整 100 对，A 欠曝、B 过曝。[MFIF](https://github.com/xingchenzhang/MFIF) 用完整 63 对，保留发布方的 A/B 顺序，包括 Lytro 20、MFFW 13、MFI-WHU 30。两者均以 RGB 原尺寸输入，按 8 位融合图的灰度值计分。
- [Harvard 公开整理版](https://github.com/HaoZhang1018/Harvard-Medical-Image-Dataset/tree/488798f7762b91542787f150a7b116b79d9bbb6c) 含 PET–MRI 269、CT–MRI 184、SPECT–MRI 357 对，与[原作者发布包记录](../../../docs/compare.md)的 764 对不同。MRI 在第一路，CT 灰度或 PET、SPECT 的 Y 通道在第二路。灰度复制为三通道后推理。按融合亮度计分，显示 RGB 图时复用 PET 或 SPECT 色度。保留独立亮度 PNG。
- [PET 固定划分](../../../experiments/pet_mri/README.md)按切片 ID 留出 20 对。未确认病例独立性。专用 4:1 权重只测 20 对，其五项均值与[历史记录](../../../experiments/pet_mri/results/original-4to1/metrics.csv)的绝对差均小于 0.0005。所有分组均按图像对等权，子集不与全量重复汇总。
- H100，PyTorch 2.9.0+cu128，BF16 自动混合精度推理，VIF 卷积使用 IEEE FP32。MI、VIF 分别对两源计算再求和。逐图核对输出 ID、尺寸、PNG 完整性和全部八项指标有限性。[输入清单](inputs.csv) · [来源及权重摘要](protocol.json)
- 配对差值取 left 减 right。每个子集按图像配对重采样 5,000 次，取 2.5% 和 97.5% 分位数。区间未做多重比较校正，只反映当前训练种子下的图像抽样差异。医学部分不能据此推断病例级置信区间。

## 重建

在主仓库根目录启用 .venv-unifusion，保留训练队列生成的各组权重和 analysis.json。默认读取同级 UniFusion_legacy 下的多曝光和多焦点数据与清单，可用 --legacy 设置路径。Harvard 三个压缩包自动下载并核验。原图、逐图日志、融合图在 runs/vif_m3fd/transfer-grid-s0。交互报告同时读取已有 M3FD、RoadScene 报告，MSRS 完成后再次生成即可纳入。

~~~bash
python experiments/vif_m3fd/run_transfer_grid.py --max-gpus 6
OPENBLAS_NUM_THREADS=1 python experiments/vif_m3fd/report_transfer_grid.py
python experiments/vif_m3fd/benchmark_dashboard.py
~~~
