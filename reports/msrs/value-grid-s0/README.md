# MSRS 行人反差与冻结分割评测

[交互报告](../../transfer/value-grid-s0/index.html) · [融合指标](summary.csv) · [逐图结果](per-image.csv) · [融合指标配对区间](paired.csv) · [分割指标](segmentation.csv) · [区域反差](contrast.csv)

## 主要结果

在 361 对测试图上，16 组消融的 MI 和 Qabf 均高于 E0-old，VIF、Qy、行人 IoU 和汽车 IoU 的均值均较低。各列取本次同环境测量值，IoU 用百分数表示。

| 配置 | MI ↑ | VIF ↑ | Qabf ↑ | Qy ↑ | 行人 IoU ↑ | 汽车 IoU ↑ | 反向 D ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0-old | 3.3880 | 0.9622 | 0.5919 | 0.8981 | 47.51% | 44.00% | 7.348 |
| A11 | 3.8471 | 0.9519 | 0.5977 | 0.8840 | 45.85% | 43.67% | 7.331 |
| B10 | 3.8576 | 0.9538 | 0.5984 | 0.8844 | 45.81% | 43.71% | 7.319 |
| B12 | 3.8566 | 0.9536 | 0.5984 | 0.8843 | 45.87% | 43.67% | 7.287 |

- **行人分割**。B12 比 E0-old 低 1.64 个百分点，95% 配对区间为 [−2.65, −0.76]。白天 179 对相差 −0.03 个百分点，区间为 [−1.11, +1.08]。夜间 182 对相差 −3.37 个百分点，区间为 [−5.23, −1.89]。排除相邻编号的 159 对中相差 −1.97 个百分点。B12 相对 A11 仅高 0.02 个百分点，区间跨零。
- **反向区域**。主口径在 145 张图上得到 226 个反向区域。B12 相对 E0-old 的平均缺口差为 −0.061 灰度级，区间为 [−0.971, +0.798]。纳入标签 0 后，256 张图共有 534 个反向区域，差值变为 +0.461，区间为 [−0.179, +1.098]。没有稳定证据表明 B12 缩小了这里的反向缺口。反向缺口的配对表中，wins 统计左侧模型缺口更小的图数。

## 评测口径

- 使用 [MSRS 发布仓库](https://github.com/Linfeng-Tang/MSRS/tree/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5) 的测试目录。全部 361 对输入及标签为 640×480。16 组 seed 0 模型和 E0-old 只做推理，保持 M3FD 的模型权重，使用相同的 MI、VIF、Qabf、Qy 计算流程。共 6,137 张融合图。[输入与哈希](inputs.csv) · [权重与开发集清单](protocol.json)
- [历史验证表](../../m3fd/ablations/patch-size-128-vs-160-500/validation-per-pair.csv)可恢复 120 个开发 ID，均在 MSRS 训练目录。与测试集逐路核对，ID 和解码后的像素摘要均无重叠。另列 gap_gt5 子集，仅保留文件编号与所有已知开发 ID 相差超过 5 的 159 对。它用于检查相邻编号的影响。无法由文件名确认场景独立性，结果按探索性验证解读。按文件名 D、N 另列白天、夜间。
- 分割使用冻结的 TorchVision LR-ASPP MobileNetV3-Large，COCO_WITH_VOC_LABELS_V1 权重及默认变换，输出 logits 双线性插值回原始尺寸后取最大值类别。按[发布方类别定义](https://github.com/Linfeng-Tang/MSRS/blob/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/visualize.py)映射行人和汽车。统计全数据集各类交集除以并集，0 视作非目标，255 忽略。另列 IR、VIS、两源 RGB 逐通道均值和最大值。该评测用于检查固定 RGB 分割器下的迁移表现，原论文没有给出对应的可复现下游协议。[逐图混淆计数](segmentation-per-image.csv) · [差值及区间](segmentation-paired.csv)
- 反差按[实验计划](../../../docs/实验计划.md)计算。行人掩码取 8 邻域连通区域，内部按欧氏距离腐蚀 2 像素，背景取外扩 5 到 15 像素的非行人环带。内外至少各 32 像素。主口径 labelled 排除未标注的 0 和忽略值 255，敏感性口径 include_0 纳入 0。每个区域的有符号反差 d 为内部灰度中位数减去背景中位数。两源 d 异号为反向，同号为同向，任一为零单列。缺口 D = max(0, min(|d_IR|, |d_VIS|) − |d_F|)，越小越好。先按图内区域平均，再对有效图等权平均。区域不能直接当作独立行人，和 M3FD 侧窗结果分开报告。[逐区域有符号反差](regions.csv) · [逐图有效区域数](coverage.csv) · [反向缺口配对区间](contrast-paired.csv)
- 差值取 left 减 right。图像配对重采样 5,000 次，每次从抽到的图重新累计交集、并集得到 IoU。95% 分位区间没有多重比较校正，不包含训练种子和场景相关性的影响。

## 重建

在主仓库根目录启用 .venv-unifusion，使用已有 seed 0 权重和 analysis.json。下载的发布包与分割器均核对 SHA-256。原图、融合图及逐图分割计数保存在 runs/vif_m3fd/msrs-grid-s0。

~~~bash
python experiments/vif_m3fd/run_msrs_grid.py --max-gpus 6
OPENBLAS_NUM_THREADS=1 python experiments/vif_m3fd/report_msrs_grid.py
python experiments/vif_m3fd/benchmark_dashboard.py
~~~
