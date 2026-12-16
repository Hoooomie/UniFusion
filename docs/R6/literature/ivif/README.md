# 红外与可见光融合中的区域、边界与冲突监督

按与“该比较谁和谁”的关系整理。以下 11 篇的公式编号按调研时阅读的 PDF 版本。论文采用的训练集、下游训练方式和图像质量指标不同，这里只核对方法，不横比数字。版本日期以论文或预印本页为准。

## 1　边界位置和采样对象

- [Wang 等，Region Boundary Perception and Instance Consistency Aggregation for Infrared and Visible Image Fusion](https://doi.org/10.21203/rs.3.rs-11958509/v1) · [Research Square，2026-12-03 预印本](https://doi.org/10.21203/rs.3.rs-11958509/v1)。RBIC 的 §3.2–3.3、式 (8–19) 用按图学习的软区域分配差预测边界，用结构张量估计法向与方向可靠度，缩小法向采样偏移，并用区域分配相似性衰减跨界聚合。§4.1.4 沿用 SeAFusion 强度、纹理损失。其“实例”是软分区近似。可借鉴它在轮廓同侧聚合的原则，再分别估计两侧亮度。方向引导采样和软分区均已有近邻。
- [Liang 等，Infrared and Visible Multi-Scale Pyramid Cross-Layer Fusion Algorithm Based on Thermal Extended Target Separation](https://doi.org/10.3390/photonics13030263) · [Photonics，2026](https://doi.org/10.3390/photonics13030263)。§2.1 式 (1–3) 以红外多尺度高斯残差与局部熵提取热目标种子，再借可见光结构扩展区域。式 (40–50) 在背景分频融合、按掩码合成目标与背景。这里的多尺度对比用平滑邻域作参考，邻域可能包含多个表面。
- [Zhao 等，Infrared and visible image fusion algorithm based on spatial domain and image features](https://doi.org/10.1371/journal.pone.0278055) · [PLOS ONE，2022](https://doi.org/10.1371/journal.pone.0278055)。表 1 与式 (8–15) 对两个来源分别做超像素聚类和多尺度分解，再按频带融合。分别分割两模态后，区域身份是否对应仍需额外核查。

## 2　哪些区域受哪一种监督

- [Hou 等，A Generative Adversarial Network for Infrared and Visible Image Fusion Based on Semantic Segmentation](https://doi.org/10.3390/e23030376) · [Entropy，2021](https://doi.org/10.3390/e23030376)。SSGAN 式 (1) 用掩码内红外、掩码外可见光合成判别器参考。生成器另用式 (3–6) 的对抗、内容和结构约束。可作区域硬选择对照，拼接两种辐射尺度可能引入人工亮度跳变。
- [Liu 等，Target-aware Dual Adversarial Learning and a Multi-scenario Multi-Modality Benchmark to Fuse Infrared and Visible for Object Detection](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Target-Aware_Dual_Adversarial_Learning_and_a_Multi-Scenario_Multi-Modality_Benchmark_To_CVPR_2022_paper.html) · [CVPR，2022](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Target-Aware_Dual_Adversarial_Learning_and_a_Multi-Scenario_Multi-Modality_Benchmark_To_CVPR_2022_paper.html)。TarDAL §3.2 式 (6–11) 用红外显著目标掩码将热目标的强度分布、可见光背景的梯度分布分别交给两个判别器。分别匹配两个分布仍不能唯一确定目标与其紧邻背景的明暗顺序。
- [Zhan 等，Infrared and Visible Image Fusion for Highlighting Salient Targets in the Night Scene](https://doi.org/10.3390/e24121759) · [Entropy，2022](https://doi.org/10.3390/e24121759)。第 4–5 页式 (1–7) 用 Mask R-CNN 获取红外人体掩码，以可见光亮度统计调节人体内两源的强度和梯度误差配比，背景采用最大强度与最大梯度幅度。适合作为亮度调权加掩码的参照。式 (1) 的统计涉及训练图像集合，不能直接称为逐像素曝光图。
- [Zhang 等，SGDFuse: SAM-Guided Diffusion Model for High-Fidelity Infrared and Visible Image Fusion](https://arxiv.org/abs/2508.05264v6) · [arXiv v6](https://arxiv.org/abs/2508.05264v6) · [期刊 DOI](https://doi.org/10.1016/j.inffus.2026.104290)。第 17–18 页式 (13–19) 先约束可见光梯度、红外强度，再用 SAM 两源掩码并集加权最大强度与最大梯度目标。并集解决覆盖问题，不能判定两源掩码是否指向同一物体。
- [Wang 等，MAFS: Masked Autoencoder for Infrared-Visible Image Fusion and Semantic Segmentation](https://arxiv.org/abs/2509.11817v1) · [arXiv v1](https://arxiv.org/abs/2509.11817v1) · [IEEE TIP DOI](https://doi.org/10.1109/TIP.2025.3611602)。式 (14–18) 在分割分支增加边界分类和二元目标分类，融合分支仍比较最大强度和最大 Sobel 幅度。边界标签本身未指定两侧区域的亮度关系。

## 3　“冲突”指什么

- [Wang 等，Beyond Spatial-Domain Supervision: A Relation Constrained Space for Multi-Modal Image Fusion](https://arxiv.org/abs/2609.38968v2) · [arXiv v2，2026-11-03 预印本](https://arxiv.org/abs/2609.38968v2)。式 (3–10) 从 DINO、CLIP 适配后的两源表征学习共享度、主导度和协调半径，在同位 token 上约束共享、互补、偏移范数。本文的关系是跨模态关系。另一个可独立检验的维度是，同一模态内部哪两个空间区域该比较。
- [Zhang 等，Win-Win Fusion: Multi-Modal Image Fusion with Visual-Semantic Collaboration](https://arxiv.org/abs/2610.12887v1) · [arXiv v1，2026-10-09 预印本](https://arxiv.org/abs/2610.12887v1)。式 (5) 后讨论视觉融合与分割对共享参数的梯度关系，钝角时做投影。式 (6–7) 以分割标签指定人、车采用最大强度，其他类别按各源图块标准差加总调权，另用人工增强参考图。可将其与同一空间区域的目标约束是否可同时满足分开讨论。
- [Yang 等，Customized Fusion: A Closed-Loop Dynamic Network for Adaptive Multi-Task-Aware Infrared-Visible Image Fusion](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Customized_Fusion_A_Closed-Loop_Dynamic_Network_for_Adaptive_Multi-Task-Aware_Infrared-Visible_CVPR_2026_paper.html) · [CVPR，2026](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Customized_Fusion_A_Closed-Loop_Dynamic_Network_for_Adaptive_Multi-Task-Aware_Infrared-Visible_CVPR_2026_paper.html)。CLDyN 式 (1) 使用最大强度与 Sobel 目标预训练，式 (6–7) 在冻结视觉融合基底上，以真值任务损失和补偿造成的正向损失增量训练额外模块。CAGrad 处理任务间梯度冲突。这属于带下游监督的设定。

## 对实验设计的启示

至少要分开检验四项因素。只对显著目标重加权能测试位置选择。保持比较位置相同并置换配对关系能测试相邻区域身份的作用。保持区域对相同再交换源方向能测试极性。最后分别测量目标约束相容性与参数梯度夹角，二者没有必然的一一对应关系。以上工作不能据以证明不存在更近的先例。
