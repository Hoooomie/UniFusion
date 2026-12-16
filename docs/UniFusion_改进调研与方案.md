# UniFusion 改进调研与方案（Researcher 视角）

> 目标论文：*UniFusion: A Unified Image Fusion Framework with Robust Representation and Source-Aware Preservation*（CVPR 2026 Highlight, arXiv:2603.14214）  
> 官方代码：<https://github.com/dusongcheng/UniFusion>  
> 撰写时间：2026-12-05

---

## 0. 结论先行

这篇论文的**故事很干净，但有三处结构性的软肋**：

1. **「Unified」名不副实**：仓库里是 4 套独立 config（vif / med / mef / mff）、4 套权重、4 种任务专属 loss，学习率都不一样。它是 *unified architecture*，不是 *unified model*。而它对标的 U2Fusion / TC-MoA / EMMA / ReFusion 都是**单模型多任务**。这意味着它在"统一性"这个维度上其实**弱于**它打败的基线。
2. **核心贡献与 ReFusion / TDFusion 高度重叠但未做区分**：ReFusion（IJCV'25，78 引）已经提出"用源图重建损失衡量信息保留" + MAML 内/外循环；TDFusion（CVPR'25 Highlight）已经用 meta-learning 学融合 loss。UniFusion 引了 ReFusion [4] 却**既没比较也没讨论差异**，且正文 Eq.(1) 与 Implementation Details 自相矛盾（见 §1.2）。
3. **评测体系仍停留在"手工无参考指标"时代**：全是 MI / VIF / Qabf / Qy / CC / PSNR。而 CVPR 2026 同期的 EVAFusion、DPOFusion、FuScore 已经把评测换成**人类偏好 + MLLM 打分**。UniFusion 训练用的还是 SwinFusion 的手工 loss —— 这恰好是 EVAFusion 明确批评的对象。

算力不设限的前提下，我认为**最值得做的一件事**是：把"统一"做实（真·单模型多任务 + leave-one-task-out 零样本泛化），并把外层目标从手工 loss 换成人类偏好奖励。这样论文的故事会从"4 个任务各自 SOTA"升级为"1 个模型 + 偏好对齐 + 跨任务零样本泛化"。

---

## 1. 论文诊断（逐条带证据）

### 1.1 定位问题：unified 的边界被悄悄放宽了

| 证据                                                                                          | 出处        |
| ------------------------------------------------------------------------------------------- | --------- |
| `options/` 下有 `train_unifusion_vif.json` / `_med` / `_mef` / `_mff` 四个独立配置                  | GitHub 仓库 |
| 每个 config 的 `G_lossfn_type` 不同（`"vif"` / `"mff"` …），即**任务专属融合 loss**                        | 同上        |
| 学习率不一致：vif `2e-5`，mff `2e-4`                                                                | 同上        |
| 论文正文从未出现 "single model" / "one model" 表述，只说 "unified framework"                             | 论文全文      |
| 但 §4.5 声称 MFF "even without task-specific fine-tuning" —— 与存在 `train_unifusion_mff.json` 冲突 | 论文 §4.5   |

**问题**：读者/审稿人会问：*既然每个任务单独训一个模型、单独调 lr、单独设 loss，那"cross-task generalization"体现在哪？* 论文里没有任何跨任务零样本实验（leave-one-task-out），唯一的"泛化"证据是 MFF 上"前二"，而那一句话本身还与代码冲突。

### 1.2 新颖性问题：与 ReFusion / TDFusion 的关系没交代

ReFusion（IJCV 2025）的核心论点原文：

> "we employ the reconstruction loss of the source images to measure the loss of information, which serves as more consistent information preservation criterion for all tasks. … An ideal fusion loss function should … simplify the task of reconstructing the source images."

并且用 MAML 的 inner update / outer update 双层结构训练 loss proposal module。

UniFusion 的两个卖点 —— **reconstruction-alignment（信息保留）** 与 **bilevel optimization（内/外层交替）** —— 在概念上分别对应 ReFusion 的这两点。真正的差异是：

- ReFusion：从**融合图**重建源图（fused → source），重建损失用来**学 loss 的参数**；
- UniFusion：从 **adapter 特征**重建源图（feature → source），重建损失用来**正则化特征**。

这个差异是真实且有价值的，但论文**完全没有论证**，也没有和 ReFusion / TDFusion 做实验对比（两者都在参考文献里：[4]、[2]）。

更糟的是**论文内部矛盾**：

- Eq.(1)：$\bar I_m = R_m(\hat F_m)$ —— 从 adapter 输出特征重建；
- Implementation Details："each source image is reconstructed **from the fused representation** using an L1 loss" —— 从融合表示重建。

这两种设定差别很大（后者就是 ReFusion 的设定），必须统一并说明。

### 1.3 方法问题：bilevel 是"名义上的"

论文 §3.4 的实际做法是：$\phi$ 先用 $\mathcal L_{rec}$ 走一步，$\theta$ 再用 $\mathcal L_{fuse}$ 走一步，$\eta_L > \eta_U$，外层参数加 EMA。也就是**一阶交替优化 + 不同学习率 + EMA**。

- 没有隐式梯度（implicit function theorem）、没有 unrolling、没有超梯度；
- 这与"联合训练 + loss 权重 λ"、或"先重建预训练再微调融合"在文献里是常规操作；
- 消融只写 "we removed the bilevel optimization strategy"，**没有说明替代方案是什么**（联合训练？固定 λ？），因此 Table 2 里 4.268 vs 3.924 这 0.34 的 MI 差距无法归因。

### 1.4 表征问题：DINOv3 用得偏弱

| 现状                                                            | 证据                                     |
| ------------------------------------------------------------- | -------------------------------------- |
| 用的是 **ViT-S/16**（`dinov3_vits16`），不是 ViT-L                    | 仓库 README / config `net_type: "dino1"` |
| 只取 **l2 / l5 / l8 / l11** 四层，层选择无消融                           | 论文 §3.2                                |
| 训练 crop **128×128** → patch16 下只有 **8×8 = 64 个 token**        | config `H_size: 128`、`img_size: 128`   |
| DINOv3 完全**冻结**，红外 / PET / MRI 的 domain gap 只靠一个轻量 Adapter 硬扛 | 论文 §3.2                                |

对照工作 **RAESR**（*Super-Resolution in The Right Latent Space: A Frozen Vision-Foundation Substrate*）证明：冻结 **DINOv3-L 全 23 层融合**的潜空间是显著优于 VAE 潜空间的恢复 substrate。UniFusion 用 ViT-S + 4 层 + 64 token，等于把这个 substrate 用在了最低配档位 —— 而它的核心指标恰恰是纹理/边缘保留（VIF、Qabf）。

另外 DINOv3 论文自己最重要的技术贡献之一 **Gram Anchoring**（约束 patch 特征的二阶统计/结构一致性）恰好是"结构保留"的天然损失形式，UniFusion 完全没用。

### 1.5 评测问题：指标体系过时且有内部异常

**(a) 全部是无参考手工指标。** MI / VIF / Qabf / Qy / CC / PSNR 的已知缺陷：

- **MI** 偏爱"平均式"融合（A+B/2 就能拿很高 MI），受大面积背景主导，对空间结构不敏感；
- **Qabf** 偏爱过度锐化（镶边、硬轮廓也能高分），忽略平坦区色彩/亮度失真；
- **PSNR** 在融合任务里根本没有 GT，被迫拿源图当参考，逻辑上不成立。

M3FD 上 MI 从 TC-MoA 的 3.466 跳到 4.268（+23%）—— 这个幅度本身就需要解释。

**(b) 缺失的评测维度**：人类偏好（EVAFusion benchmark）、MLLM 打分（FuScore）、NIQE/BRISQUE/MUSIQ、LPIPS、下游任务（正文只有定性图，数字在附录）、效率（参数量/FLOPs/时延/显存，**完全没有**）。

**(c) Table 2 存在明显异常**：MEFB 的 CC 列 —— 四个消融变体分别是 0.489 / 0.362 / 0.393 / 0.393，而完整模型是 **0.906**；同时 Table 1 里所有 baseline 的 CC 都在 0.81–0.90。也就是说"去掉任意一个模块"都会让 CC 从 0.9 掉到 0.4，但 MI/VIF/PSNR 只变化几个百分点。这在物理上不合理，**高度疑似 CC 的实现口径与 Table 1 不同，或录入错误**。这条必须先查清楚。

### 1.6 基线选择偏旧

对比的 10 个方法：CDDFuse'23、CoCoNet'24、DeFuse'22、LRRNet'23、MGDN'23、ReCoNet'22、SwinFusion'22、U2Fusion'20、UMFusion'22、TC-MoA'24 —— **7 个是 2023 及更早**。

而以下工作**被引用了却没进对比表**：

| 工作                                                   | 引用编号 | 为什么必须比                |
| ---------------------------------------------------- | ---- | --------------------- |
| **EMMA**（CVPR'24, Equivariant multi-modality fusion） | [73] | 通用融合强基线，且引用量高         |
| **ReFusion**（IJCV'25）                                | [4]  | 概念重叠最大，必须正面对比         |
| **TDFusion**（CVPR'25 Highlight）                      | [2]  | 同上，meta-learning loss |
| **DCEvo**（CVPR'25）                                   | [37] | 同作者线，且是 EVAFusion 的底座 |
| **Text-IF**（CVPR'24）                                 | [63] | 文本引导通用融合              |
| **MulFS-CAP**（TPAMI'25, ESI Hot Paper）               | [24] | 未配准融合 SOTA            |
| **ERF**（NeurIPS'25, Efficient Rectified Flow）        | [54] | 扩散路线通用融合              |

### 1.7 架构扩展性限制

- **固定双分支**：4 个 cross-attention block 处理 2 路输入。而 MEFB 中常见 3 张以上曝光序列、MFF 也可能 >2 张。无法处理 N 路输入 —— 这是"unified"框架的一个硬边界，论文没有提。
- **假设已配准**：所有实验都在配准好的 benchmark 上；真实场景（无人机/车载）存在视差与未配准。
- **假设无退化**：论文说 "robust representation"、"adaptability to real-world scenarios"，但没有低光/雾/噪声下的融合实验。

### 1.8 可复现性问题

| 项                    | 论文                  | 仓库 config                            |
| -------------------- | ------------------- | ------------------------------------ |
| 学习率                  | 2e-4                | vif: **2e-5**，mff: 2e-4              |
| batch size           | 16                  | **9**                                |
| 训练步数                 | 10,000 iter         | milestones 设到 500k（SwinFusion 默认，未用） |
| DINOv3 变体            | 未说明                 | `dinov3_vits16`                      |
| EMA α                | 只写 $\alpha\in[0,1)$ | `E_decay: 0.999`                     |
| Adapter 结构 / loss 权重 | 描述性文字，无细节           | —                                    |

---

## 2. 调研路线（我会怎么做）

### 2.1 引用图谱：从"被引"和"共引"两端夹

- 用 Semantic Scholar / Connected Papers，从 UniFusion 出发生成引用图；
- **cited-by 方向**（后续工作）是最重要的：谁已经在这个基础上做改进、谁已经指出它的弱点；
- **co-citation 方向**：和 UniFusion 一起被引的方法，就是审稿人心目中的真实对比集；
- 重点追踪的种子：ReFusion、TDFusion、EMMA、DCEvo、Text-IF、ERF、MulFS-CAP、Instruction-driven fusion [62]。

### 2.2 代码侧核查（已部分完成，收益最高）

1. clone 仓库，核对 4 个 config 的实际训练协议 —— **已做，确认是 per-task 独立训练**；
2. 跑一遍推理，统计真实参数量 / FLOPs / 单图时延 / 显存（论文缺失）；
3. 读 `Metric/` 目录，**核对 Table 2 的 CC 异常**是否来自两套实现；
4. 爬 Issues / PR / commit history，找作者自己承认的坑；
5. 读 SwinFusion 上游（论文明确说 "codes are heavily based on SwinFusion"），确认哪些"改进"其实是继承来的。

### 2.3 Benchmark 侧

- 确认 M3FD / TNO / RoadScene / Harvard / MEFB / MFIF 当前 SOTA 与**统一评测脚本**（VIFB、MEFB、MMIF 等工具箱）；
- **关键**：不同开源实现的边界处理差异能造成几个百分点的差别。必须自己写一套统一脚本，把所有 baseline 重跑一遍，否则论文里的数字不可比。

### 2.4 同期工作梳理：把"偏好对齐"这条线梳清楚

CVPR 2026 同期已经形成一条清晰的技术路线，UniFusion 完全没接上：

| 工作                            | 核心                                                                       | 对 UniFusion 的意义                                       |
| ----------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------- |
| **EVAFusion**（CVPR'26）        | 首个 IVIF 人类反馈数据集（850 对 × 11 方法 = 9350 张，4 维评分 + 伪影热图）+ 奖励模型 + SAM 辅助 GRPO | 提供现成的**偏好奖励**，可直接作为 UniFusion 的 outer 目标              |
| **DPOFusion**（CVPR'26）        | PALDM 生成候选池 + 实例级 DPO（只在 mask 内迎合偏好，mask 外锁一致性），同时对齐人/VLM/检测/分割          | 提供**免奖励模型**的偏好对齐路径；"异质偏好"是 UniFusion "unified" 的另一种解读 |
| **FuScore**（arXiv:2605.06969） | MLLM（Qwen3-VL-8B LoRA）做 IVIF 质量打分，分布级软标签监督                               | 提供**评测**工具，补上"无人类偏好评测"的短板                             |
| **MagicFuse**（CVPR'26）        | 单图融合：从一张退化可见光图用双扩散流生成红外知识                                                | 重新定义问题边界（红外缺席时怎么办）                                    |

### 2.5 基础模型侧

- DINOv3 在低级视觉的用法：RAESR（冻结 DINOv3-L 23 层融合潜空间做 SR substrate）、SegDINO（冻结 backbone + 轻量 L-Decoder 做医学分割）；
- DINOv3 自身的 **Gram Anchoring**（二阶统计一致性）能否直接搬到融合的结构保留损失；
- 医学基础模型（MedDINOv3、RadFM、BiomedCLIP）vs 自然图像 DINOv3，量化 MIF 上的 domain gap；
- DINOv3 的 **RoPE 坐标随机缩放** 能否用来做"训练 128 / 测试任意分辨率"的泛化 —— 现在论文是靠 ViT 位置编码插值。

### 2.6 交叉领域：bilevel / meta-learning 在其它低级视觉任务的做法

- 去 SR / denoise / ISP / 3D 重建里找**真正用了隐式梯度或 unrolling** 的 bilevel 工作，看它们的实现成本和收益；
- 如果发现"一阶交替 + EMA"在其它任务里已经被证明等价于调 loss 权重，那 UniFusion 的 bilevel 卖点必须换说法。

### 2.7 复现基线（算力不限，所以必做）

把 UniFusion 跑通，拿到自己机器上的真实数字和 checkpoint。之后每一个改动都在同一套 pipeline 上做 A/B，否则所有结论都是空谈。

---

## 3. 改进方案（按优先级分三层）

### Tier 1 — 修漏洞（不改故事也能显著加分，成本低）

| #   | 改动                                | 具体做法                                                                                     | 成本 |
| --- | --------------------------------- | ---------------------------------------------------------------------------------------- | -- |
| 1.1 | **查清并修正 Table 2 的 CC 异常**         | 核对 `Metric/` 里的 CC 实现，必要时全部重算                                                            | 极低 |
| 1.2 | **补效率表**                          | 参数量 / FLOPs / 单图时延 / 峰值显存，与 TC-MoA、CDDFuse、SwinFusion 对比；"lightweight adapter" 的说法需要数据支撑 | 低  |
| 1.3 | **正文补下游任务数字**                     | 检测 mAP / 分割 mIoU 从附录搬到主表（M3FD 检测、FMB 分割）                                                 | 低  |
| 1.4 | **补齐基线**                          | 至少加 EMMA、ReFusion、TDFusion、DCEvo、Text-IF；全部用统一脚本重跑                                       | 中  |
| 1.5 | **补现代评测**                         | FuScore / EVAFusion benchmark / NIQE / BRISQUE / MUSIQ / LPIPS                           | 中  |
| 1.6 | **修正论文与代码不一致**                    | lr、batch size、DINOv3 变体、EMA α、训练步数逐项对齐并写进正文                                              | 极低 |
| 1.7 | **补 limitation 章节**               | domain gap、训练成本、双分支限制、未配准假设                                                              | 极低 |
| 1.8 | **加"与 ReFusion/TDFusion 的差异"讨论表** | 对比维度：重建位置（feature vs fused）、bilevel 层级、loss 是否可学、backbone、是否单模型                          | 低  |

### Tier 2 — 补强既有故事（中等成本，收益高）

#### 2.1 把 DINOv3 用到该用的档位

这是**投入产出比最高的一项**：

- **(a) ViT-S/16 → ViT-L/16（或 ViT-B）**，并做 backbone 规模消融（S/B/L），验证"更大的冻结底座 = 更好的保留"；
- **(b) 4 层 → 全层融合**（RAESR 式），并给出层选择的消融（现在 l2/l5/l8/l11 是拍脑袋的）；
- **(c) 128 crop → 256/512 crop**（64 token → 256/1024 token）。配合 DINOv3 的 RoPE 做分辨率外推实验；
- **(d) 加 Gram Anchoring 损失**：约束融合特征与源特征的 Gram 矩阵（二阶统计）一致。这比 L1 重建更直接对应"结构/纹理保留"，且是 DINOv3 原生的技术点；
- **(e) 打破"完全冻结"**：只对 qkv/proj 加 LoRA/DoRA（rank 8~16），做"冻结 vs LoRA vs 全量微调"三档消融，量化 domain gap 的真实代价；
- **(f) 医学任务换底座**：MIF 上对比自然图像 DINOv3 vs 医学基础模型，量化 domain gap。

#### 2.2 重建对齐：从"能重建"升级为"信息保留可测量"

现状问题：L1 重建只保证"特征里含有信息"，不保证"融合真的用到了"。

- **(a) 双向 / 跨模态重建**：同时要求"融合图 → 红外"和"融合图 → 可见光"都能重建（ReFusion 式），并与现有 feature-level 重建做消融；
- **(b) 信息论量化**：用 MINE / InfoNCE 估计 $I(F; I_x) + I(F; I_y)$，把"信息保留"从定性说法变成可测量的量，既作 loss 项也作评测项。这会给"source-aware preservation"一个坚实的理论落点；
- **(c) 退化鲁棒重建**：重建目标加入退化一致性（噪声/模糊/曝光扰动），让"保留"变成"保留本质"而非"保留像素"。

#### 2.3 消融的规范化

- **bilevel 的替代方案必须写清**：joint training（λ 扫描 0.1~10）、two-stage（重建预训练 → 融合微调）、first-order alternating（现方法）、full hypergradient（见 3.1）。四者同图对比，画收敛曲线 + 最终指标；
- **λ 敏感性曲线**：证明 bilevel 相比"调 λ"是鲁棒的，而不是"换了个方式调 λ"。


### Tier 3 — 换新故事（真正的贡献，成本高但决定论文高度）

#### 3.1 把 bilevel 做真：超梯度 / unrolling

现在的一阶交替没有"咬合"。真正有意义的设定是：

- **inner**：融合网络参数 $\theta$ 用当前 loss 走 K 步（K=1~5，unrolled）；
- **outer**：loss 的参数（或偏好奖励的权重）$\psi$ 用**下游/偏好目标**走一步，通过隐函数定理或 unrolling 反传超梯度。

这样 bilevel 才是"由外层目标决定内层怎么学"，而不是"两个 loss 轮流走"。算力不限的情况下，unrolled 3~5 步完全可行。**这一步做完，bilevel 才从工程技巧变成方法贡献。**

#### 3.2 把外层目标换成人类偏好奖励（我认为最值得做的一击）

现状：outer loss = SwinFusion 的手工 loss（SSIM + L1 + 梯度），而这正是 EVAFusion 批评的"与人类感知脱钩"。

改法：

- 用 **EVAFusion 已开源的奖励模型**（输出热保留/纹理保留/伪影/清晰度 4 维分 + 伪影热图）作为 outer-level reward；
- 用 **GRPO**（EVAFusion 路线）或 **实例级 DPO**（DPOFusion 路线）做对齐；
- 用 **FuScore** 做独立评测（避免自己训的 reward 自己评）。

这一改动**同时解决三个问题**：

1. 训练目标与人类感知脱钩；
2. bilevel 的 outer 层没有真实意义；
3. 评测只有手工指标。

**风险与缓解**：reward hacking —— 必须加 KL 正则（对 reference policy）+ 保留手工 loss 作为兜底，并在论文里诚实报告"偏好分上升时手工指标的变化方向"。

#### 3.3 把"unified"做实：真·单模型多任务

这是我认为**必须做**的一件事，否则"unified"这个标题词站不住：

- 一个共享权重，所有任务混在一个 batch（task-balanced sampler）；
- 任务/模态条件注入：learnable task token 或 modality embedding，通过 FiLM / LayerNorm 调制注入 Adapter（不能像 TC-MoA 那样搞 task-specific routing，否则又退化回 per-task）；
- 4 种任务专属 loss 统一：要么换成可学习 loss（3.1 的 $\psi$），要么用 uncertainty weighting；
- **核心实验：leave-one-task-out 零样本泛化** —— 用三个任务训练，在第四个任务上零样本测试。这是当前论文完全没有、也最有说服力的"cross-task generalization"证据。

做完这一步，论文从"4 个任务各自 SOTA"升级为"**1 个模型、4 个任务 SOTA、且具备零样本跨任务泛化**"，故事强度质变。

#### 3.4 扩展 unified 的边界（可作为后续工作或本文的加分项）

- **(a) N 路输入**：把双分支 cross-attention 换成 set-based 交叉注意力（query = 融合 token，key/value = 所有源 token），支持 MEF 的 3~7 张曝光序列。这是"unified"框架的硬边界，值得顺手解决；
- **(b) 未配准输入**：引入 MulFS-CAP 式的 correlation matrix / 可变形对齐。这里有一个很自然的卖点：**DINOv3 的 patch 级语义一致性本身就是为跨模态对齐准备的**，可以论证"语义一致的特征天然更好配准"；
- **(c) 真实退化场景**：低光 / 雾 / 噪声下的融合（M3FD、FMB、LLVIP），把 "robust representation" 这个词落到实处 —— 现在论文只说没做。

---

## 4. 优先级矩阵与建议路径

| 改动                                        | 成本  | 预期收益         | 风险             | 建议        |
| ----------------------------------------- | --- | ------------ | -------------- | --------- |
| 查 CC 异常 / 对齐论文代码                          | 极低  | 中（避免被审稿人抓）   | 无              | **立刻做**   |
| 补效率表 + 下游任务主表                             | 低   | 中            | 无              | **立刻做**   |
| 补基线（EMMA/ReFusion/TDFusion/DCEvo/Text-IF） | 中   | 高            | 复现成本           | **必做**    |
| 补现代评测（FuScore/EVAFusion/NIQE/LPIPS）       | 中   | 高            | 无              | **必做**    |
| DINOv3 升档（S→L、4 层→全层、128→256+）            | 中   | **高**        | 显存/时延          | **第一批实验** |
| Gram Anchoring 损失                         | 低   | 中~高          | 无              | 第一批实验     |
| 跨模态重建 + 信息论量化                             | 中   | 高            | 估计稳定性          | 第一批实验     |
| 真·单模型 + leave-one-task-out                | 中~高 | **极高（改写故事）** | 指标可能掉          | **核心实验**  |
| hypergradient / unrolled bilevel          | 高   | 高            | 实现复杂           | 核心实验      |
| 偏好奖励替换 outer loss                         | 高   | **极高**       | reward hacking | 核心实验      |
| N 路输入 / 未配准 / 真实退化                        | 中~高 | 中（扩展性）       | 工作量            | 视篇幅作为加分项  |

**建议执行顺序**：

1. **第 1 阶段（2 周）**：Tier 1 全部 + 复现 UniFusion + 统一评测脚本重跑所有基线。**这一步不做，后面所有对比都不可信。**
2. **第 2 阶段（3~4 周）**：Tier 2.1（DINOv3 升档 + Gram Anchoring）+ Tier 2.2（跨模态重建 + 信息论量化）+ Tier 2.3（规范消融）。这三项互相独立，可并行。
3. **第 3 阶段（4~6 周）**：Tier 3.3（真单模型 + leave-one-task-out）→ Tier 3.1（hypergradient bilevel）→ Tier 3.2（偏好奖励）。前者是故事骨架，后两者是方法深度。
4. **第 4 阶段（1~2 周）**：Tier 3.4 的 N 路输入（顺手做，作为 unified 边界的补全）+ 论文重写（重新定位贡献、补 limitation、与 ReFusion/TDFusion 的差异表）。

---

## 5. 我会怎么重写这篇论文的贡献声明

**现在**：

> 1. 统一融合架构，强跨任务泛化；2. DINOv3 模态一致特征 + 重建对齐；3. 双层优化平衡融合与保真。

**改后**：

> 1. **首个真正单模型多任务**的通用融合框架，在四个任务上达到 SOTA，并具备**零样本跨任务泛化**能力（leave-one-task-out）；
> 2. **语义一致的冻结底座 + 源感知保留**：系统论证了 DINOv3 规模/层选择/Gram 结构锚定对"源信息保留"的定量影响，并给出信息论层面的保留度量；
> 3. **偏好驱动的双层优化**：外层目标从手工损失升级为人类偏好奖励，用超梯度真正实现"外层决定内层如何学"，使融合结果同时对齐人类感知与下游任务。

---

## 附：关键外部参考（本次调研命中）

- ReFusion — IJCV 2025, arXiv:2312.07943, code: HaowenBai/ReFusion —— **概念重叠最大，必须正面对比**
- TDFusion — CVPR 2025 Highlight, code: HaowenBai/TDFusion —— meta-learning 可学习融合 loss
- EMMA — CVPR 2024 —— 通用融合强基线（被引 [73] 但未对比）
- EVAFusion — CVPR 2026, code: ALKA-Wind/EVAFusion —— IVIF 人类反馈数据集 + 奖励模型 + GRPO
- DPOFusion — CVPR 2026, arXiv:2605.06049 —— 实例级 DPO 对齐异质偏好
- FuScore — arXiv:2605.06969 —— MLLM 做 IVIF 质量打分（评测工具）
- MagicFuse — CVPR 2026, arXiv:2602.01760 —— 单图融合，问题边界重定义
- MulFS-CAP — TPAMI 2025（ESI Hot Paper）—— 未配准融合
- RAESR — *Super-Resolution in The Right Latent Space: A Frozen Vision-Foundation Substrate* —— 冻结 DINOv3-L 全层融合潜空间，支撑"DINOv3 用得太弱"的判断
- DINOv3 — arXiv:2508.10104 —— Gram Anchoring / RoPE 坐标缩放可被融合任务直接利用

---

## 6. 本地复现与已完成实验（截至 2026-12-05）

### 6.1 已核查的代码、数据和评测口径

- **训练入口与论文不同。** 上游实际把重建和融合损失相加，由一个 Adam 统一更新，活动模型每路用两块重建。论文描述的是每路四块重建，以及内层先更新 Adapter 和重建头、外层再用刷新后的特征更新 Fusion。本地实现了这一阶交替更新，外层仍使用原融合损失。论文只说明内层学习率通常高于外层，未给两者的确切初值或比例。公开配置中的 VIF 初值为 `2e-5`，其余三个任务为 `2e-4`，调度器也与论文描述的指数衰减不同。[论文与上游代码核对](compare.md) · [本地训练实现](../experiments/vif_m3fd/compare.py)
- **四任务的数据和权重已做目录核查。** 上游有四套任务配置，网盘模型包也有四任务各自的 G／E 权重条目。默认推理实际调用 netG，本地对照统一用 G。仍缺论文各表对应的训练样本清单、checkpoint 及 G／EMA 取用记录。MEF、MFF 的独立训练清单尚未追溯到，四任务单模型训练和跨任务泛化也还没有本地实验结果。[网盘包与评测核对](compare.md)
- **M3FD 的划分和近重复已筛查。** 最初使用 3,900 对训练、300 对官方测试。跨集合未发现同 ID 或文件哈希完全重复，但双模态近重复筛查发现 210 对训练候选关联到 33 对测试图。后续训练剔除这 210 对，固定 3,690 对训练，主表保留 300 对测试，同时报告去掉 33 对标记样本后的 267 对敏感性结果。这个筛查无法保证场景级独立。另从网盘 MSRS 图像与分割标签的交集中固定抽取 120 对，供第 9、12 层配比实验选组或选步。[M3FD 划分](../experiments/vif_m3fd/splits/m3fd-3690-300.json) · [实验记录](Experiment.md)
- **PET–MRI 已另建本地基准。** 核查 SwinFusion 后，确认论文写的是 249 对训练、20 对测试，但公开仓库缺原始样本 ID。本地从可取得的 269 对 Harvard PET–MRI 候选图中固定随机划出 249／20，检查了跨划分 ID 和文件哈希，病例级独立性尚未核实。用原版结构、4:1 双层更新训练了 10,000 步，测试 MI、VIF、Qabf、Qy 为 **3.52743、0.73922、0.70114、0.86231**。UniFusion 图 3 未给精确均值及测试 ID，当前只能按指标对照。[PET–MRI 划分](../experiments/pet_mri/splits/harvard-pet-mri-249-20-seed0.json) · [逐图指标](../experiments/pet_mri/results/original-4to1/metrics.csv)

### 6.2 已探究的改动及结论

| 实验 | 已完成的对照与结论 |
| --- | --- |
| 双层交替更新与重建深度 | 在原版 Cross-Attention 上做了联合／交替更新 × 每路两块／四块重建的 2×2 对照，随后进行了四块重建的 10,000 步正式复跑。短程对照中，交替更新加四块重建相对联合更新加两块，300 对上的 MI 和 VIF 分别提高 0.16009、0.03946。短程实验的步数和批量与正式训练不同。 |
| 内外层学习率 | 固定外层初值 `2e-4` 和同一指数衰减，扫描内外层初值比例 1.5:1、2:1、3:1、4:1、5:1。原版 4:1 的内层初值为 `8e-4`，在已测设置中与论文 M3FD 表 1 的四项平均绝对相对差最小（3.64%），因此保留为本地基线。选择基于同一个训练种子及重复使用的测试集，作者实际比例仍未知。 |
| 窗口化 MoT | 在与原版相同的 4:1、数据、步数和评测口径下重训。300 对上的 MI、VIF、Qabf、Qy 均低于原版，差值分别为 −0.28193、−0.03748、−0.00664、−0.00531。此改动已搁置。 |
| DINOv3 与 Fusion 逐层 Gram | 核实冻结骨干为 ViT-S/16，共 12 块，取用第 3、6、9、12 层。用原版 4:1 权重分析了 300 对图，覆盖 12 层、两路 Adapter、四轮 Fusion、重建图及融合图。Adapter 与第 9 层的全图 Gram RMSE 最大，远距离 patch 对的变化显著大于近邻。重建图重新编码后与各自源图的 Gram 距离已较小。融合图全图 Gram 更接近可见光，尚需目标区域或线性探针来判断是否丢失红外信息。 |
| 第 9、12 层的固定比例敏感性 | 冻结权重，分别扰动红外或可见光分支的配比。MSRS 上由 Qabf 选出的红外 `0.5:1.5` 比基线高 0.00020，在 M3FD 上低 0.00009。下调红外第 9 层系数反而让 Adapter 的 Gram 同时远离第 9、12 层，现有结果不支持直接按更低的全图 Gram RMSE 给层加权。 |
| 第 9、12 层的可学习比例 | 同一个 4:1 checkpoint 做两组各 2,000 步的双层微调，对比固定 `1:1` 与两路各学一个比例。验证共同选中 500 步。M3FD 上可学习组相对固定组的 MI、VIF、Qabf、Qy 分别变化 +0.001402、−0.000263、−0.000108、+0.000051，收益小且方向不一。2,000 步时红外系数为 `0.9857:1.0143`，可见光为 `1.0028:0.9972`。 |

当前 **M3FD 原版 4:1 G 基线**的 MI、VIF、Qabf、Qy 为 **3.81014、0.92254、0.63335、0.97589**，论文表 1 对应值为 **4.268、0.899、0.637、0.982**。本地仍有明显的 MI 差距，VIF 则高于论文报告值。后续改动可从此权重出发，在固定输入上做逐图配对对照。[完整实验与曲线](Experiment.md) · [4:1 基线权重清单](../checkpoints/README.md)（`m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth`）

### 6.3 对本方案评测工作的衔接

- **传统指标已有本地口径，现代基线还待补齐。** 已核对 MI、VIF 的两源图求和口径和 CC 的公开实现。MEFB 表 2 的 CC 异常尚未用同一批输入和对应消融输出定位。按本方案选定的较新外部基线还未做统一重跑。已有 DINOv3、Adapter、重建、Fusion 的分段计时脚本，首次运行在启动阶段超时，尚无有效的分段时延结果。[评测口径](compare.md) · [计时脚本](../experiments/vif_m3fd/profile_inference.py)
- **T1 的 MLLM 服务可以作为独立评测的候选入口。** 按现有部署信息，T1 已部署 `Qwen/Qwen3.8-Flash-Next-FP8`。接入时可先验证端点能否在一次请求中接收源红外图、源可见光图和两张候选融合图，再对同一批样本做盲测、交换 A/B 顺序复评，分别记录红外目标保留、可见光细节和伪影。与少量人工成对判断核对后，再和现有传统指标一起报告。UniFusion 的 MLLM 评测尚未运行。
- **Gram Loss 与层选择仍是开放问题。** 已有证据来自空间关系分析、固定比例干预和可学习比例微调。尚未训练加入 Gram Loss 的模型，也未完成带标签的逐层 Linear Probing、骨干规模对照、全层融合、多分辨率或医学底座消融。
