# M3FD 实验报告素材

- [第五轮 VIS 监督与融合器消融](r5/r5-20261216-01/README.md)包含[完整 DINOv3 与浅层 CNN 的对照](r5/r5-20261216-01/control/README.md)以及七种浅层融合器在两种监督下的比较。[逐种子表](r5/r5-20261216-01/by_seed.csv) · [配对区间](r5/r5-20261216-01/paired.csv) · [成本差值](r5/r5-20261216-01/cost_deltas.csv) · [复现命令](../../experiments/vif_m3fd/R5.md)

- [第四轮三模型四库补测](r4/r4-20261216-01/README.md)包含 E0ft、Aref + L0 和 Aref + VIS 的三个种子、15 项图像质量指标、逐类检测、分割和推理成本。[逐种子表](r4/r4-20261216-01/by_seed.csv) · [配对区间](r4/r4-20261216-01/paired.csv) · [复现命令](../../experiments/vif_m3fd/R4.md)

- 可编辑的 9 页汇报含演讲者备注，逐页列出数据来源和复现口径。[UniFusion 复现与改进汇报](../../docs/UniFusion_复现与改进汇报.pptx) · [论文与上游代码核对](../../docs/compare.md)
- [实验报告正文](../../docs/Experiment.md)包含实验设置、对照结果和分析。
- [DINOv3 空间门控，seed 0](semantic-gate-s0/)对比预训练、随机冻结和纯浅层跳连，包含行人反差缺口、检测、推理成本与逐图结果。
- [七组 300 对指标总表](benchmark/m3fd-300-benchmark.csv)、[逐图指标及口径](benchmark/)和[检测汇总](benchmark/detection/)可用于定量表格。
- [T1 四维盲评](benchmark/t1/)含两两比较、逐条理由和提示词。[对照验证](benchmark/pairwise-quality-check.json)记录换序分歧。
- [Patch attention 与空间归因报告](patch-attention/report.html)含 DINOv3、Adapter 和融合层的八张图。[数值与参数](patch-attention/results.json)记录层号、坐标、扰动与权重校验值。下载此目录后，用浏览器打开 HTML。
- 行人与邻近背景的灰度差诊断覆盖 311 个有效侧窗，并对 6 个定向样例做低频亮度干预。01301 的三张裁图与 PPT 第 4 页取景一致，可直接用于报告。[报告正文](../../docs/Experiment.md#m3fd-行人与邻近背景的局部反差) · [图表、CSV 与脚本](pedestrian-background-blending/) · [01301 裁图](pedestrian-background-blending/crops/)
- [高方差融合图并排对照](high-variance-comparison.zip)包含 12 项指标各 10 行。下载并解压后，用浏览器打开 `index.html`。
- [消融图表与数据](ablations/)包含逐层 Gram、层配比、奖励训练、ViT-B/16 及 EN、SD、SF、SCD、SSIM 补测。

## 双层优化、学习率和窗口化 MoT

- 交替更新与重建块数的 2×2 短程对照，以及训练和测试样本的近重复筛查。[对照汇总](ablations/bilevel-ablation-2000/summary.json) · [同场景样例](ablations/bilevel-ablation-2000/near-duplicate-examples.png)
- 两轮学习率扫描，各含曲线、逐图指标和配对区间。[1.5:1、2:1、4:1](ablations/original-inner-lr-10000-seed0/) · [3:1、4:1、5:1](ablations/original-inner-lr-refine-10000-seed0/)
- 窗口化 MoT 的两次对照，用于说明为什么汇报里要把训练协议一起交代。[联合更新初测](ablations/paired-10000-seed0/) · [4:1 复跑](ablations/mot-inner-8e-4-10000-seed0/)

## 输入跳连与裁块尺寸消融

- [直接移除输入跳连与 250/500 步微调](ablations/input-skip-ablation-500/)包含逐步汇总及逐图指标。
- [去除输入跳连，从头训练 10,000 步](ablations/input-skip-ablation-scratch-10000/)包含配对区间、训练日志和典型图。典型图选取 MI 下降最大的三对及最接近零差值的三对。
- [128 与 160 裁块微调 500 步](ablations/patch-size-128-vs-160-500/)包含 MSRS 验证选步、M3FD 逐图对照和两组协议。
- [160 裁块从头训练 10,000 步](ablations/patch160-scratch-10000-seed0/)包含主指标、补充指标、检测结果、脚本和典型图。典型图选取 MI 差值两端各三对。
- [原版 4:1](ablations/original-4to1-reference/)和[无奖励微调](ablations/no-reward-finetune-reference/)提供基线协议。归档脚本记录原运行布局，训练依赖本地数据和检查点。
