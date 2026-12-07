# M3FD 实验报告素材

- [实验报告正文](../../Experiment.md)包含实验设置、对照结果和分析。
- [七组 300 对指标总表](benchmark/m3fd-300-benchmark.csv)、[逐图指标及口径](benchmark/)和[检测汇总](benchmark/detection/)可用于定量表格。
- [T1 四维盲评](benchmark/t1/)含两两比较、逐条理由和提示词。[对照验证](benchmark/pairwise-quality-check.json)记录换序分歧。
- [Patch attention 与空间归因报告](patch-attention/report.html)含 DINOv3、Adapter 和融合层的八张图。[数值与参数](patch-attention/results.json)记录层号、坐标、扰动与权重校验值。下载此目录后，用浏览器打开 HTML。
- [高方差融合图并排对照](high-variance-comparison.zip)包含 12 项指标各 10 行。下载并解压后，用浏览器打开 `index.html`。
- [消融图表与数据](ablations/)包含逐层 Gram、层配比、奖励训练、ViT-B/16 及 EN、SD、SF、SCD、SSIM 补测。
