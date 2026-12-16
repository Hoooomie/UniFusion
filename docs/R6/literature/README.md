# 谁与谁的反差值得保留

2026-12-17 · [第六轮方案](../第六轮扩展计划.md) · [五对原图检查](../probe/README.md) · [11 篇融合近邻的逐篇公式索引](ivif/README.md) · [论文来源与版本校验值](manifest.csv)

## 调研结论

文献里至少有四种不同的“对比”。两种传感器在同一位置的特征距离、一个窗口内的离散程度、目标与周边亮度的差、边界两侧的带符号跃变，各自丢失的信息不同。街景中要判断一个人会不会融入背景，最直接的测量是**沿每段可见轮廓，比较该人的内侧和当段紧邻的另一侧**。若外侧是另一名行人或一辆车，就标为人–人或人–车。把整张图都分成“前景”和“背景”容易把这些关系合并。

最接近的组合是 [WLC](https://arxiv.org/abs/2512.15211v5) 的目标与局部背景、[gPb](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/papers/amfm_pami2010.pdf) 的定向双侧差异、[RBIC](https://doi.org/10.21203/rs.3.rs-11958509/v1) 的同侧聚合和 [IRNet](https://openaccess.thecvf.com/content_CVPR_2019/papers/Ahn_Weakly_Supervised_Learning_of_Instance_Segmentation_With_Inter-Pixel_Relations_CVPR_2019_paper.pdf) 的路径阻隔。把四者接到一起仍缺两步。先检查红外和可见光是否真的指向同一对区域，再检查要求的明暗顺序与原强度目标能否同时满足。下文的迁移思路都是本项目假设。

本目录按问题梳理 30 篇论文。点击标题可访问原文或论文主页。Git 仅保存索引与核对记录，执行实验无需下载 PDF。用 OpenAlex 的题名、全文索引和引用线索定位论文，再按作者、会议、期刊或预印本的全文核对。检索词组合覆盖 infrared visible fusion、polarity、direction-aware gradient、region contrast、boundary、superpixel、instance consistency、illumination、gradient conflict，以及 contour、affinity、occlusion。收录时优先能核实公式、可设计对照的工作。此为定向调研，不能据此声称首创。公式编号按调研时核对的版本，版本信息见清单。各论文的数据、标签与训练制度不同，不据异构榜单估计本项目的提分幅度。

## 1　哪种量能定义反差

| 证据 | 原文如何构造比较 | 对我们意味着什么 |
|---|---|---|
| [Sharma、Leen、Pavel，Probabilistic Image Sensor Fusion](https://proceedings.neurips.cc/paper_files/paper/1998/file/490640b43519c77281cb2f8471e61a71-Paper.pdf) · [NIPS 1998](https://proceedings.neurips.cc/paper_files/paper/1998/file/490640b43519c77281cb2f8471e61a71-Paper.pdf)，式 1–2 及估计部分 | 金字塔上的局部潜变量经传感器增益和偏置产生观测，允许负增益，能描述局部极性反转。估计依赖邻域内参数缓变。 | 同一轮廓两路方向相反完全可能。符号相反既不能证明配准错误，也不能单独决定显示方向。 |
| [Wang 等，WLC](https://arxiv.org/abs/2512.15211v5) · [arXiv v5，2026-11](https://arxiv.org/abs/2512.15211v5)，§III-B 式 13–16 | 用红外亮度第 98 百分位取热核，用 5×5 结构元膨胀减原掩码，取融合图目标均值与环带均值之差，再除背景均值加小常数。 | 目标与紧邻背景已有直接先例。它是低空小目标评价量，隐含热亮目标有利，可能混合不同实例、不同侧和不同材质。保留热核环带对照，拆开分段的贡献。 |
| [Li 等，MSGFusion](https://arxiv.org/abs/2509.12901v1) · [arXiv v1](https://arxiv.org/abs/2509.12901v1)，式 25–27 | 语义场景图指导融合，区分前景、背景重建。局部对比度用 9×9 标准差匹配两源较大者。 | 场景图编码的关系与最终监督的关系要分别核对。均值相同、方差相同的两块图也可以交换前后景亮度。 |
| [Li 等，OCCO](https://arxiv.org/abs/2503.18635v1) · [arXiv v1](https://arxiv.org/abs/2503.18635v1)，式 5–11 | 按两模态独有、共有及背景信息定义掩码，融合特征与正负样本做上下文相似性比较。 | 可借鉴“仅单模态可见”单独处理。特征对比学习不能直接回答衣服相对于这块墙更亮还是更暗。 |
| [Dai 等，ALCNet](https://arxiv.org/abs/2012.08573) · [原文](https://arxiv.org/abs/2012.08573)，§III 式 1、5 | 对一个中心和相反两侧计算两个有符号差的乘积，区别局部峰谷与单调斜坡。[作者代码](https://github.com/YimianDai/open-alcnet/blob/5f71be58e2b703505005a75edbdf780647540fee/model/contrast.py#L87-L99)在每尺度对四方向取最小值，再在多尺度版本中取跨尺度最大值。 | 适合作为点状热目标低成本对照。对人形轮廓，一侧墙暗、另一侧地面亮时，双侧同号的假设会失败。 |
| [Cheng 等，Global Contrast based Salient Region Detection](https://mmcheng.net/mftp/Papers/SaliencyTPAMI.pdf) · [TPAMI](https://mmcheng.net/mftp/Papers/SaliencyTPAMI.pdf)，§4 式 5–7 | 用分割区域间颜色直方图差异、区域面积、空间距离和位置先验计算显著度。 | 区域化有助于抑制纹理，但“近”仍可能隔着第三个物体。显著性排序可用于确定预算，不能替代接触关系。 |

## 2　边界两侧的区域怎样获得

| 证据 | 可复用的机制 | 仍需检验的部分 |
|---|---|---|
| [Arbeláez 等，Contour Detection and Hierarchical Image Segmentation](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/papers/amfm_pami2010.pdf) · [TPAMI](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/papers/amfm_pami2010.pdf)，§3.1 图 4、式 9–12 | 沿候选切线分割圆盘，在两半统计亮度、色彩和纹理的直方图差，融合多尺度方向证据。 | 直方图距离缺少正负号，半圆内部可能跨越窄物体。把半圆裁到单个相邻区域后另算有符号亮度差。 |
| [Ahn、Kwak，AffinityNet](https://openaccess.thecvf.com/content_cvpr_2018/papers/Ahn_Learning_Pixel-Level_Semantic_CVPR_2018_paper.pdf) · [CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Ahn_Learning_Pixel-Level_Semantic_CVPR_2018_paper.pdf)，§3.2 | 将像素对分为同类、异类和不确定，忽略不确定端点，前景内、背景内、跨类分别计权。 | 可借鉴拒绝判断和分类归一。需要图像级监督的原方法无法保证同类不同实例可分。 |
| [Ahn 等，IRNet](https://openaccess.thecvf.com/content_CVPR_2019/papers/Ahn_Weakly_Supervised_Learning_of_Instance_Segmentation_With_Inter-Pixel_Relations_CVPR_2019_paper.pdf) · [CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Ahn_Weakly_Supervised_Learning_of_Instance_Segmentation_With_Inter-Pixel_Relations_CVPR_2019_paper.pdf)，§4.4 式 7–8 | 两端亲和度由连接线上最大边界响应决定。 | 可作同侧泄漏检查。最大响应只说明有阻隔，不能区分穿越一次和多次，需检查区域序列或分离后的峰簇。 |
| [Qiu 等，P2ORM](https://arxiv.org/abs/2007.12088) · [ECCV 2020](https://arxiv.org/abs/2007.12088)，§2–3 | 用相邻像素对表达是否遮挡及顺序，并给出基于深度与切平面的定义。 | 任意一致的两侧排序就能比较两路极性。声明“某人遮住某车”则需额外几何或实例证据。不能用温度或亮度推断谁在前。 |
| [Hu 等，From Pair to Scene](https://arxiv.org/abs/2611.39262v1) · [arXiv v1，2026-11](https://arxiv.org/abs/2611.39262v1)，方法式 5–6 | 配准初始化在有效重叠区域结合 MIND 和对反号不敏感的归一化梯度场。 | 可以先用无符号方向、位置和邻域结构匹配，再比较有符号反差。原文是多视图配准，不能据此宣称单对街景已经对齐。 |
| [Cheng 等，Boundary IoU](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf) · [CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf)，§5 式 1 | 分别提取预测和真值内部边带，对两条带算交并比。 | 用于检验轮廓是否真的改善。细目标可能全落入边带，应同时报告整掩码 IoU。MSRS 使用类别掩码版本，不能当作实例指标。 |

**最接近的融合先例。** [RBIC 预印本](https://doi.org/10.21203/rs.3.rs-11958509/v1)在式 8–19 中依据软区域分配和结构张量控制跨边聚合。它让特征少混过边界。这里要在同侧聚合之后，明确用另一侧的哪一组像素作为参照。[SGDFuse](https://arxiv.org/abs/2508.05264v6)、[MAFS](https://arxiv.org/abs/2509.11817v1)、[TarDAL](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Target-Aware_Dual_Adversarial_Learning_and_a_Multi-Scenario_Multi-Modality_Benchmark_To_CVPR_2022_paper.html)分别提供掩码加权、辅助边界预测与前景背景分工的强对照。具体监督来源及局限见[专题索引](ivif/README.md)。

## 3　选定区域后，方向、亮度与梯度如何处理

| 证据 | 论文中的做法 | 实验含义 |
|---|---|---|
| [Yang 等，Direction-aware multi-scale gradient loss](https://arxiv.org/abs/2510.13067v1) · [arXiv v1](https://arxiv.org/abs/2510.13067v1)，式 14–19 | 多尺度重采样后，水平、竖直轴分别选择绝对值较大的有符号梯度。 | 解决梯度方向丢失，两个轴可能来自不同源。不能确定采样是否跨同一物体轮廓。 |
| [Liu 等，AngularFuse](https://arxiv.org/abs/2510.12260v1) · [arXiv v1](https://arxiv.org/abs/2510.12260v1)，算法 1、式 14–18 | 按模长选择完整梯度向量，再约束幅度与方向余弦。 | 适合作为整向量对照。R3 VecMax 和 AxisMax 只借鉴选择方式，使用附加 L1，不能称为完整复现。 |
| [Tian 等，ARC³Fusion](https://doi.org/10.3390/s26154745) · [Sensors 2026](https://doi.org/10.3390/s26154745)，§2.4 式 45 | 从可靠性、幅度、边缘强度和方向估计冲突。方向差用 $1-\lvert\cos\theta\rvert$。 | 同轴反号的方向差为零。它适合判别几何方向是否相同，要判断极性还需另留有符号量。其余项可能继续响应。 |
| [Wu 等，LAIIFusion](https://doi.org/10.3390/rs15030660) · [Remote Sensing 2023](https://doi.org/10.3390/rs15030660)，§2.2–2.3 | 按网格估计照明，另预测局部场景下两路输入的位移并做对齐，用于检测。 | 需与整图亮度、等量常数和错位图比较，避免把简单调亮或配准收益算成区域选择。 |
| [Chen 等，SQCAFusion](https://doi.org/10.21203/rs.3.rs-10142899/v1) · [Research Square v1](https://doi.org/10.21203/rs.3.rs-10142899/v1)，§3.4 式 10–14 | 当前批次夜间概率同时衰减最大强度和最大梯度损失，另用场景概率调节源图强度误差。 | 场景级衰减已有先例。我们的对照应区分整图变暗、局部低可靠度和确切违反目标的区域。 |
| [Pérez 等，Poisson Image Editing](https://www.cs.jhu.edu/~misha/Fall07/Papers/Perez03.pdf) · [SIGGRAPH 2003](https://www.cs.jhu.edu/~misha/Fall07/Papers/Perez03.pdf)，式 3–4、12 | 混合梯度选较强变化，通过带边界条件的最小二乘恢复图像。非保守引导场不必存在逐点精确解。 | 提醒逐边选方向可能相互不容。可投影到一张有界、全局一致的强度参考图。本文没有提出以下项目的区域不等式。 |
| [Yu 等，PCGrad](https://arxiv.org/abs/2001.06782v4) · [NeurIPS 2020](https://arxiv.org/abs/2001.06782v4)，算法 1 | 共享参数上两任务梯度点积为负时做投影。 | 它是参数更新对照，不能替代检查两幅目标图是否相容。[W2F](https://arxiv.org/abs/2610.12887v1) 和 [CLDyN](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Customized_Fusion_A_Closed-Loop_Dynamic_Network_for_Adaptive_Multi-Task-Aware_Infrared-Visible_CVPR_2026_paper.html) 在融合与带标签任务间讨论梯度协调，本项目先研究同一融合器的不同无标签损失项。 |

## 4　最容易误读的三个结论

1. **分对了物体不代表分对了参照。** 一个人左侧紧挨墙，右侧紧挨另一名行人，两个界面应分开。让同一张掩码覆盖两者的轮廓，只确定了地点。
2. **几何匹配与极性选择需要不同的信息。** 先按符号一致筛边会系统性丢掉要研究的反向样本。只保留两路都强的边，又会丢掉夜间红外独有的轮廓。后者应进入独立的单源保护分支。
3. **不能预设更强反差必带来更高 AP。** [R3 主表](../../../reports/m3fd/r3/r3-20261216-01/README.md)中 A11 的 VIS 相比 Lconf，行人检测和分割变好，反向灰度缺口却增加 3.53。新目标必须同时经独立边界判断和冻结任务评测。
