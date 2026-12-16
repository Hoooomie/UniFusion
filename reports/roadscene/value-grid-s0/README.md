# 语义和冲突注入的跨数据集评测

[打开离线热力图与配对结果](index.html) · [分组均值](summary.csv) · [逐图分数](per-image.csv) · [差值及 95% 区间](paired.csv) · [与外部参照的差值](vs-reference.csv)

## 结论

16 组固定权重在两套数据上的四项均值均高于本次复测的本地 4:1 基线 E0-old。与外部参照相比，16 组在 T&R 代理集上均为 VIF、Qy 较高，在完整 RoadScene 上均为 MI、Qy 较高。两套数据的 Qabf 都偏低。剔除重复和重叠样本后，这些方向不变。各项指标均为越高越好。

| 数据 | 配置 | MI | VIF | Qabf | Qy |
|---|---|---:|---:|---:|---:|
| T&R | [论文表 1](https://arxiv.org/html/2603.14214v1#S4.T1) | 3.599 | 0.805 | 0.565 | 0.980 |
| TR79 代理 | E0-old | 3.032047 | 0.810786 | 0.504587 | 0.977614 |
| TR79 代理 | A11 | 3.471468 | 0.827343 | 0.513392 | 0.982664 |
| TR79 代理 | B10 | 3.462883 | 0.828245 | 0.514439 | 0.982682 |
| TR79 代理 | B12 | 3.463092 | 0.828231 | 0.514653 | 0.982700 |
| Road221 | [作者 G 历史评测](../per-image/author_g.csv) | 3.438979 | 0.790402 | 0.555997 | 0.981361 |
| Road221 | E0-old | 3.285689 | 0.763954 | 0.471956 | 0.980249 |
| Road221 | A11 | 3.576076 | 0.776240 | 0.475905 | 0.983421 |
| Road221 | B10 | 3.571392 | 0.776893 | 0.477134 | 0.983394 |
| Road221 | B12 | 3.571943 | 0.776917 | 0.477295 | 0.983418 |

A11 只启用语义和冲突门控。B10 在此基础上把语义残差加到第一轮双向交叉注意力的 V。B12 进一步用冲突图调制 V。这里选三组来分辨两条路径的作用，未按综合分挑选模型。

- 从 A11 到 B10，TR79 和 Road221 上的 Qabf 分别提高 0.001048、0.001229，VIF 提高 0.000903、0.000653，MI 下降 0.008586、0.004683。
- 从 B10 到 B12，Qabf 只再提高 0.000213、0.000161，两个 VIF 差值的 95% 区间均跨零。Road221 上 B12 的 Qabf 比作者 G 历史值低 0.078703，221 对中有 220 对较低。该差距远大于两种 V 注入带来的提升。

## 数据和可比性

- TR79 取 [TarDAL](https://github.com/JinyuanLiu-CV/TarDAL) 的 [TNO 37 对](https://drive.google.com/uc?id=1WhXWQ7nnZViMUKDoyo_e4CXuNk7Jcspf) 和 [RoadScene 42 对](https://drive.google.com/uc?id=1X6dQHn_vJ41TZQtZCl-GLO_gcTrbj-Uq)，每对等权。仅总数与 [UniFusion 数据包记录](../../../docs/compare.md) 相符，未取得作者 T&R 逐图清单和合并权重。与表 1 的差值仅供参考。TR76 去掉解码后双路均重复的 023、024、025，保留 012、013、014。另列 TNO37、Road42、Road39。
- Road221 取 [RoadScene 原始发布版](https://github.com/hanna-xu/RoadScene/tree/ab71420f8fc96396eeb97eecf3694909b3feb656) 的 cropinfrared 和 crop_LR_visible。全部 ID 和尺寸与[历史清单](../roadscene-pairs.csv)一致，无法核对历史输入的字节哈希。按尺寸筛选后，要求双路 8 位灰度像素的平均绝对误差各小于 0.05，相关系数各至少 0.999。42 对各有唯一匹配，共涉及 39 个 ID。Road182 将这 39 个 ID 从完整版移除。两套主结果不合并。[重叠清单](overlap.csv)
- 本地没有作者发布的 G 权重。Road221、Road182 以[历史评测](../README.md)的同 ID 逐图分数作参照。对同一份 4:1 权重，本轮与[历史值](../per-image/original_4to1.csv)之差依次为 −0.000190、−0.008127、−0.000043、+0.000004。跨环境 VIF 存在明显偏差，不能将差值全部归因于模型，也未据此给分数加常数。
- 本轮使用 H100 和 PyTorch 2.9.0+cu128，BF16 自动混合精度推理，按量化后的 8 位图计算指标，VIF 卷积使用 IEEE FP32。5,100 张输出均核对了样本 ID、原图尺寸、RGB PNG 完整性及指标有限性。仅做推理，保留 M3FD 上训练的 seed 0 权重。[输入及 SHA-256](inputs.csv) · [数据包和权重摘要](protocol.json)
- paired.csv 的方向是 left 减 right。每个子集包含 16 组间的 120 个配对比较和基线对照。按图配对重采样 5,000 次，重复样本整组抽取，取 2.5% 和 97.5% 分位点。区间只反映图像抽样差异，未校正多重比较、跨运行环境差异或训练种子波动。论文只有汇总分数，未构造与论文的配对区间。

## 重建

在仓库根目录启用 .venv-unifusion。使用[原训练队列](../../../experiments/vif_m3fd/README.md)已生成的权重及 analysis.json，按上方链接把 TarDAL 两个包保存为 tno.zip 和 roadscene.zip。默认目录是同级 UniFusion_legacy/data/raw，可用 --legacy 指定其他目录。

~~~bash
mkdir -p .experiment-tmp/ivif-extern
curl -fL https://codeload.github.com/hanna-xu/RoadScene/zip/ab71420f8fc96396eeb97eecf3694909b3feb656 -o .experiment-tmp/ivif-extern/roadscene.zip
python experiments/vif_m3fd/run_external_grid.py --max-gpus 6
OPENBLAS_NUM_THREADS=1 python experiments/vif_m3fd/report_external_grid.py
~~~

推理脚本检验输入包和权重摘要，复用验证通过的结果。原图、融合图和日志在 runs/vif_m3fd/external-grid-s0 下。统计脚本只读取已完成的结果，不占用 GPU。
