# UniFusion 论文与上游仓库复现清单

**截至 2026-12-03，作者仓库 `main` 的最新提交是 `edac73b`（Update README.md），和本地 HEAD 一致。** 清单用这个提交里的代码与 CVPR 2026 论文正文对照。文中提到的「上游仓库」指作者仓库，首页以后仍可能更新。本地后来加的双层训练入口另有标注。[作者仓库 main 的最新提交][upstream-main] · [固定提交][repo] · [CVPR 正文][cvpr] · [arXiv v1][paper]

## 先看有没有

| 项目 | 论文 | 上游仓库 |
| --- | --- | --- |
| Adam | **有** | **有**。一个 Adam，更新所有可训练参数 |
| 训练初始学习率 | **有**。`2e-4`，未指定内层或外层 | **有**。VIF 是 `2e-5`，其余三个任务是 `2e-4` |
| 内层学习率、外层学习率和比例 | **没有具体数值**。只说内层通常更高 | **没有**。配置只有一个 `G_optimizer_lr` |
| 双层交替更新 | **有**。§3.4 式 (5) | **没有**。实际入口对总损失反传一次、更新一次 |
| 每路四块重建 | **有** | **没有**。活动模型每路实际两块 |
| 医学、多曝光、多焦点的实际训练数据 | **没有**。给了评测集名称 | **没有随代码提供**。只有目录配置。网盘包有配对图，未见独立训练清单 |
| 表格对应的融合模型权重 | **没有给对应文件** | **没有随代码提供**。网盘包另有四种任务的 G、E 权重 |

[论文 §3.4][p34] · [论文 §4.1][p41] · [配置][options] · [优化器与训练步骤][optim] · [反传和更新][step] · [重建代码][rec] · [数据入口][readme] · [权重讨论][issue-checkpoint]

下表的 **有** 表示公开材料给出了该项，**没有** 表示代码未实现或资料未公开，**仅有部分** 表示给了路径、公式或文件名，但缺少完成复现所需的信息。我们的 `--inner-lr` 和 4:1 属于本地实验配置。[本地训练入口](../experiments/vif_m3fd/compare.py)

## 1. 数据集、样本和划分

**配置告诉你把图放哪里、脚本怎么用这些图。作者实际用了哪些图训练，仓库没有给出名单。** 默认加载器分别排序 A/B 目录，按相同索引组成输入对。训练时对两张图用同一坐标裁块并同步增强，测试时读取整图。默认配置给训练和测试传了同一对目录，所以直接照配置运行，两个阶段会读到相同的源图。作者论文实验的真实划分仍待确认。[数据加载器][dataset] · [四任务配置][options]

| 核对项 | 论文 | 上游仓库 |
| --- | --- | --- |
| 红外–可见光训练集 | **没有清单。** §4.1 列出 M3FD、TNO 和 RoadScene 为实验数据，未公布实际训练样本 ID、数量和集合间的训练分工 | **有 M3FD 目录，没给训练样本名单。** VIF 配置读 `Dataset/trainsets/M3FD/{ir,vi}`，训练与测试用同一路径。配置没有独立清单。[VIF 配置][vif] |
| 红外–可见光测试集 | **有基准，缺清单。** 表 1 分列 M3FD 与合并的 T&R。正文未给 TNO、RoadScene 的具体样本清单、配对方式或合并加权规则 | **仅有目录。** VIF 的默认测试目录是 M3FD。独立评测脚本另指向 `Dataset/trainsets/T&R/{ir,vi}`，没有拆出 TNO、RoadScene 各自的子集。[VIF 配置][vif] · [评测路径][metric-path] |
| 医学训练集 | **没有。** 没有给可识别的训练数据来源、病例名单或切片划分 | **有 MIF 目录，没给训练病例或切片名单。** 配置读 `Dataset/trainsets/MIF/{A,B}`，训练与测试同目录。Git 原始提交中没有这些图像或清单。[医学配置][med] |
| 医学测试集 | **有基准，缺清单。** Harvard Whole Brain Atlas。图 5 展示 PET–MRI。具体病例、切片、模态组合和配准步骤未公开 | **仅有部分。** `med` 配置只有通用 A/B 路径。独立评测脚本的 `mif` 项却指向 MFIF 的近远焦目录和多焦点输出目录。[Harvard 图谱][harvard] · [论文 §4.3][p43] · [评测路径][metric-path] |
| 多曝光训练集 | **没有。** 未说明实际用来训练的曝光对来源或划分。MEFB 官方提供的是 100 对测试图 | **有 MEFB 目录，没给独立训练集。** 配置的训练与测试都读 `Dataset/trainsets/MEFB/{under,over}`。它只说明目录布局，无法确认作者另用过哪些曝光对。[MEFB 官方说明][mefb] · [多曝光配置][mef] |
| 多曝光测试集 | **有基准，缺清单。** MEFB。表 1 给出结果，正文未给具体样本清单或预处理规则 | **仅有目录。** 配置和独立评测脚本都指向 `MEFB/{under,over}`，原始提交没有附这些样本。[论文 §4.4][p44] · [独立评测脚本][metric-path] |
| 多焦点训练集与权重来源 | **没有给出。** §4.1 概述每个任务训练 10,000 步，§4.5 说多焦点评测无需任务专属微调。未给出表格或图中使用的 checkpoint 的训练任务、训练集和训练样本 ID | **有 MFIF 目录，没给训练样本或 checkpoint 来源。** 有单独的 `mff` 训练配置，训练与测试都读 `Dataset/trainsets/MFIF/{A_Y,B_Y}`。只凭配置无法判断论文使用的是这个配置的产物还是其他任务的权重。[论文 §4.1][p41] · [论文 §4.5][p45] · [多焦点配置][mff] |
| 多焦点测试集 | **有基准，缺清单。** Lytro、MFFW、MFI-WHU 的组合。没有给各子集实际使用的 ID、数量和合并规则 | **仅有目录。** 目录统一命名 `MFIF`，没有三个子集的清单。路径名含 `_Y`，配置仍设为三通道读取，未见由原图制备该目录的脚本。[论文 §4.1][p41] · [多焦点配置][mff] · [读取代码][dataset] |
| 独立验证集、去重与泄漏检查 | **没有公开。** 未见独立验证清单、数据去重规则、视频场景隔离或医学病例级隔离规则 | **没有。** 四个配置均只列 `train` 和 `test`，且每个任务的训练和测试 A/B 路径相同。加载器没有跨集合检查。[四任务配置][options] · [读取代码][dataset] |
| 数据包及下载 | **有基准来源。** 引用评测基准及其发布方 | **有网盘链接，本地已核对目录。** README 把网盘链接描述为训练数据与 DINOv3 预训练模型的来源，仓库 `Dataset/` 仅有网盘说明。本地 `BaiduNet` 已核对三个压缩包的目录，见下方网盘包核对。[README][readme] · [Dataset 说明][dataset-readme] · [训练集讨论][issue-data] |
| 样本配对与对齐 | **没有详细规则。** 未给评测图的逐对索引、配准方法或错配处理规则 | **有按索引配对，缺校验。** A/B 目录各自排序，以相同索引配对。长度取 A；无按图名匹配、尺寸验证或在线配准。输入必须事先正确对齐。[路径排序][image-path] · [配对读取][dataset] |

M3FD 发布方列有 4,200 对完整数据和 300 对融合评测图。论文和上游配置都没有公布作者实际训练 ID。本地已经用过的 3,900 对和筛查后的 3,690 对均是我们构建的划分。[M3FD 官方说明][m3fd] · [本地正式实验记录](Experiment.md)

### 网盘包核对（2026-12-03）

用户复制到 `BaiduNet/` 的三个 RAR 均读到了档案结束标记。以下是压缩包目录核对结果。

| 文件 | 包内内容 |
| --- | --- |
| `testsets.rar` | M3FD 300 对，MEFB 100 对，MFI-WHU 120 对及清晰参考图，MFIF 153 对，MIF 764 对，MSRS 1,083 对及分割标签，RoadScene 221 对，T&R 79 对。T&R 与其他目录是否重复需另外核对。 |
| `test results.rar` | 作者随包给出的融合结果共 954 张。M3FD 300、MEFB 99、MFIF 63、MIF 214、RoadScene 221、TNO 57。配对目录和结果目录的文件数量不同，不能把全部输入直接当作论文对应的测试清单。 |
| `Model.rar` | 红外–可见光、PET–MRI 医学融合、多曝光、多焦点各有一份 `G.pth` 和 `E.pth`，共八份权重。已查到文件条目，尚未加载或验证对应的论文指标。 |
| DINOv3 ViT-S/16 权重 | 网盘文件和本地现用预训练权重的 SHA-256 一致。 |

`testsets.rar` 内部顶层名是 `trainsets`。其 README 提示把训练数据放进这个目录，包里未见明确标注每个任务训练、验证和测试样本的清单。本地项目此前的 M3FD 来自独立下载。网盘的 300 对 M3FD 与本地官方测试包的文件名和 CRC 全部对应。本地的训练数据来自额外下载的 M3FD 完整数据镜像。BaiduNet（本地 `BaiduNet`） · [本地 M3FD 划分](../experiments/vif_m3fd/splits/m3fd-3900-300.json)

### PET–MRI 可参考的 249／20 协议

SwinFusion 论文明确从 Harvard Medical 数据中选取 **249 对 PET–MRI 图像训练、20 对测试**。另一篇医学融合论文也报告了这个配置。UniFusion 的正文没有给出这两个数或对应清单。我们的网盘包中，`MIF/A`、`MIF/B` 各有 764 张，随包有 214 张编号融合结果。当前这些目录无法直接对应到 SwinFusion 的 249／20。可将该数量作为另建 Harvard PET–MRI 复现实验的参照，实际采用的 PET–MRI 对、病例分组与划分需要另外记录。[SwinFusion 论文][swin-pet] · [SwinFusion 数据准备说明][swin-data] · [另一项 249／20 实验][dual-pet] · [UniFusion §4.1][p41]

### SwinFusion 原仓库核对

已检查 SwinFusion 的 `ab8c9ee` 和其公开 Git 历史。附带的 `Dataset.zip` 只有目录和两份 README，PET–MRI 的训练、验证和测试目录都没有图像或文件清单。医学配置的 A 路是 `MRI`，B 路是 PET 的亮度通道 `PET_Y`。[数据包][swin-zip] · [医学配置][swin-config]

论文写的是 249 对训练、20 对测试。公开的多次训练日志记录的是 `Number of train images: 269`。日志没有样本 ID，无法确认代码读入的 269 对与论文中的 269 对是否相同，也无法据此判断是否有划分重叠。[训练日志][swin-log]

作者在 issue #7 说数据参考了 U2Fusion 和 EMFusion，训练和测试是随机划分的，似乎没有备份。原始配对和划分仍缺少可核实的清单。[作者回复][swin-issue]

另一个公开 Harvard 数据镜像的 `PET-MRI.zip` 有 269 对同名的 MRI/PET 图像。269 个 ID 在 UniFusion 网盘的 `MIF/A` 和 `MIF/B` 里也都能找到。镜像压缩包没有训练／测试分目录，SwinFusion 也未公开样本 ID，因此只能确认这是可取得的 269 对候选数据。压缩包 SHA-256 为 `ae1108327a6a006380cf89792bd6f19e06eec92818165f33d1859dd231fc31ec`。[Harvard 数据镜像][harvard-pet-269]

本地已用这批 269 对图像建立固定的 249／20 划分。测试 ID 由种子 0 从排序后的图对 ID 随机抽取，余下 249 对用于训练。两组无相同 ID 或相同文件 SHA-256。三个文件名前缀在两组中均出现，病例级独立性尚未核实。[固定划分清单](../experiments/pet_mri/splits/harvard-pet-mri-249-20-seed0.json)

## 2. 优化、训练和运行设置

| 核对项 | 论文 | 上游仓库 |
| --- | --- | --- |
| 优化器 | **有。** §4.1 明写 Adam。未分别列出两层的 Adam 配置 | **有。** `ModelPlain.define_optimizer()` 直接构造一个 `torch.optim.Adam`，收集所有可训练参数。没有从配置动态选择优化器。[优化器实现][optim] |
| 双层目标与更新 | **有。** §3.4 式 (4)–(5) 给出一阶交替更新。先用重建损失更新适配器与重建分支 `φ`，再将更新后的 `φ` 用于外层融合损失并更新 `θ` | **没有双层更新。** 每批只做一次模型前向、一次 `backward()` 和一次 `step()`。梯度、强度、SSIM 和重建损失相加后统一更新。活动训练路径没有各层参数分组、内层更新后的再次提取或独立外层更新。[论文 §3.4][p34] · [训练步骤][step] · [VIF 总损失][loss-vif] |
| 报告的初始学习率 | **有。** §4.1 只给 `2e-4`，没有将其标为内层或外层 | **有。** 单一 `G_optimizer_lr`，VIF 为 `2e-5`，医学、多曝光、多焦点为 `2e-4`。[VIF][vif] · [医学][med] · [多曝光][mef] · [多焦点][mff] |
| 内层与外层各自初值、比例 | **没有具体数值。** 式 (5) 后只说明内层通常较大，即 `ηL > ηU`。两层的具体初值和比例未披露 | **没有。** 无单独的 `ηL`、`ηU` 字段或比例。单一 G 学习率由所有可训练参数共用。[论文 §3.4][p34] · [优化器实现][optim] |
| 学习率调度 | **有形式，缺参数。** 指数衰减。无衰减因子、衰减间隔、末值、warmup 或两层分别调度的说明 | **有，且与论文不同。** `MultiStepLR`，四个配置的里程碑均为 250k、400k、450k、475k、500k，`gamma=0.5`。从零开始只训练 10k 步时不会触发第一次衰减。调度在当前步优化前调用。[训练循环][train-loop] · [调度器][optim] · [VIF 调度配置][vif-sched] |
| Adam 其他参数 | **未给细节。** 未给 β、ε、权重衰减、梯度裁剪或累积配置 | **有默认值。** β 和 ε 沿用 PyTorch Adam 默认值，`weight_decay=0` 在代码中写死。四个配置的裁剪项均为空，训练循环每批一步。[优化器实现][optim] · [训练步骤][step] · [四任务配置][options] |
| EMA | **有公式，缺系数。** §3.4 式 (6) 将 EMA 应用于外层融合参数 `θ`。只约束系数范围，未给具体 `α`，未说明表格用 G 还是 EMA | **有，范围不同。** 四个配置均为 `E_decay=0.999`。每步更新副本 E 的全部同名模型参数，EMA 更新函数遍历参数，不遍历 BatchNorm 等缓冲区。默认测试实际调用 G。[论文 §3.4][p34] · [EMA 代码][ema] · [测试实现][test-g] |
| 训练总量和停止条件 | **有。** 每项任务 10,000 次迭代 | **没有 10,000 步停止条件。** 入口循环上限为 5,000 个 epoch，每批递增步数，没有 10,000 步停止条件。评测脚本里示例目录名含 40,000、54,000 和 82,000，只能确认路径文字，无法据此确定论文取了哪些 checkpoint。[训练循环][train-loop] · [评测路径][metric-path] |
| 批量 | **有。** 16 | **有，三个任务不同。** 医学为 16，VIF、多曝光、多焦点为 9。分布式分支用配置批量除以 GPU 数做整数除法，加载器 `drop_last=True`。[四任务配置][options] · [加载器设置][loader] |
| 裁块、输入范围、颜色 | **有裁块和范围。** 随机裁切 128×128，归一化至 `[0,1]`。未说明翻转、旋转、灰度或色度处理细节 | **有。** 四任务训练裁块为 128，成对共用裁切坐标和随机翻转、旋转模式。图像以三通道载入、张量缩放至 `[0,1]`，模型内部还减去 RGB 均值。[读取与增强][dataset] · [张量转换][image-tensor] · [模型输入][forward] |
| 种子与重跑口径 | **没有公开。** 未见具体种子、重复训练次数或跨种子统计 | **有随机种子逻辑，缺论文种子。** 四个配置没有设置 `manual_seed`，入口在缺省时随机选 1–10,000 的种子，设置 Python、NumPy 和 PyTorch 的 RNG。未见固定论文种子或确定性开关。[训练入口][seed] |
| 硬件、混合精度和依赖 | **有 GPU，缺软件细节。** NVIDIA RTX 5090。正文未给 AMP 或确切软件栈 | **有依赖，缺论文运行环境。** README 推荐 CUDA 12.8、PyTorch 2.9.0、torchvision 0.24.0 等。四个配置各列一个 GPU ID，脚本及模型文件也会写 `CUDA_VISIBLE_DEVICES`。训练入口用 CLI 的 `--dist`（默认 `False`）覆盖 JSON 的 `dist: true`。能走 DataParallel 或分布式分支，活动训练步骤未使用 AMP。[环境][readme] · [四任务配置][options] · [设备包装][device] · [训练入口][train-config] · [模型模块][network-top] |
| 默认入口与恢复训练 | **没有完整命令。** 未公布每个表格对应的启动命令和断点 | **有。** README 的无参数训练命令实际在 `__main__` 选多焦点配置，无参数测试选 VIF。可用 `--opt` 指定配置。训练入口在加了时间戳的模型目录内查 G、E 与优化器断点，四任务配置为每 1,000 步保存/评测、每 200 步打印。[README][readme] · [训练入口与断点][train-config] · [训练默认任务][train-default] · [测试默认任务][test-entry] |

## 3. 模型结构与损失

| 核对项 | 论文 | 上游仓库 |
| --- | --- | --- |
| DINOv3 及预训练权重 | **有骨干描述，缺精确权重名。** 使用冻结的预训练 DINOv3 抽取多层语义特征。正文未明确 ViT-S/16 的权重文件名或散列 | **有文件名，权重另取。** `dino1` 走 `DinoFusion`，通过本地 Hub 打开 `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`。RGB 分支共用骨干对象，各有适配器，提取层索引 `[2,5,8,11]`。[论文 §3.2][p32] · [模型选择][model-select] · [适配器][adapter] |
| 骨干加载与冻结的实现顺序 | **有方法描述。** 描述冻结预训练骨干 | **有，但会重初始化。** 上游先 Hub 加载预训练权重，再构造整网。构造器对整网调用 `self.apply(self._init_weights)` 后才冻结骨干。这会覆盖共享骨干内的 `nn.Linear` 和 `nn.LayerNorm` 参数。随后若加载完整 G 权重，骨干值由该 checkpoint 决定。[模型选择][model-select] · [初始化与冻结][freeze] · [G 权重加载][load-model] |
| 适配器与共享方式 | **有。** 共享 DINOv3，模态适配器处理各自的特征，逐级融合和上采样 | **有。** 两路各用一个 `DinoV3_UNet`，对四层特征分级上采样并拼接输入跳连。运行分支的特征宽度为 64。[论文 §3.2][p32] · [适配器][adapter] · [VIF 网络配置][vif] |
| 重建分支层数 | **有，四块。** §4.1 写明每路四个 Transformer 块 | **有，两块。** 活动 `Reconstruction` 每路为两个 `TransformerBlock` 加一个 `1×1` 卷积。构造器签名里的 `Re_depths=[4]` 没有传入重建模块，配置中 `depths` 的传参也被注释。[论文 §4.1][p41] · [重建定义][rec] · [模型选择][model-select] |
| 重建输入 | **有，原文两处表述不同。** §3.3 式 (1) 与 §3.4 式 (2) 从每路适配特征重建源图。§4.1 的叙述中则把重建输入描述为融合后的表征 | **有。** `recA` 和 `recB` 在任何交叉注意力之前分别处理两路适配特征，与式 (1)–(2) 对应。[论文 §3.3–3.4][p33] · [论文 §4.1][p41] · [前向顺序][forward] |
| 融合块数量与注意力 | **有块数，缺计数口径。** §4.1 写四个 Cross-Attention 块。正文未明确四个指双向阶段数还是单向实例数 | **有。** 原版实际有四轮双向更新，每轮先更新 A，再用更新后的 A 更新 B。每路各有四个 `CrossTransformerBlock`，共八个单向实例。Q 与 K 在空间维做点积，得到通道间的注意力矩阵。两路最终通道拼接并进入融合输出头。[论文 §4.1][p41] · [交叉注意力实现][cross] · [块定义][blocks] · [前向顺序][forward] |
| 配置字段与实际生效值 | **未列这些值。** 正文未列注意力头数、窗口大小、嵌入宽度或 MLP 膨胀率 | **有，部分字段未生效。** 配置中 `window_size=8`，`num_heads=[6,6,6,6]`，`depths=[6,6,6,6]`。实际 `DinoFusion` 写死 16 用于反射补边，相关 Transformer 设 8 头、FFN 膨胀率 2。前向最终裁回原尺寸。[VIF 网络配置][vif] · [DinoFusion 构造][blocks] · [原尺寸裁回][forward] |
| 任务融合损失与重建损失 | **有原则，缺权重。** §4.1 引用 SwinFusion 的融合损失，并说明重建用 L1。正文没有列各任务各项权重或颜色通道处理细节 | **有。** 四种任务单独选损失类，源图重建为两路 L1 的平均。权重按「强度 / 梯度 / SSIM / 重建」为 VIF `20/20/10/5`、MEF `20/20/10/5`、MFF `20/20/10/10`、MIF `20/100/50/20`。MEF 和 MFF 的强度目标取两图平均，VIF 和 MIF 取逐像素最大值。医学和多曝光的梯度项用输入的首通道。[损失选择][loss-selection] · [VIF][loss-vif] · [多曝光][loss-mef] · [多焦点][loss-mff] · [医学][loss-med] |

## 4. 测试、指标和论文结果的追溯

| 核对项 | 论文 | 上游仓库 |
| --- | --- | --- |
| 权重与模型选择 | **有结果，缺权重文件。** 给出最终表格、样例和消融结果。正文未提供每项结果对应的文件名、checkpoint 哈希、训练步号和 G/EMA 选择 | **只有加载路径。** 默认测试脚本硬编码 `./Model/Infrared_Visible_Fusion/G.pth` 和 `E.pth`。它调用 `init_train()` 加载网络，但推理 `model.test()` 调用 `netG`。原始 Git 提交未附融合权重，GitHub issue 中有读者询问权重发布。[推理入口][test-weights] · [G 与 E 加载][load-model] · [实际推理][test-g] · [权重讨论][issue-checkpoint] |
| M3FD、T&R、MEFB 的指标及表 1 | **有。** M3FD 与 T&R 报 MI、VIF、Qabf、Qy，MEFB 报 MI、VIF、CC、PSNR。T&R 为合并列，正文没有给分别统计的代码或加权方式 | **有评测函数，缺完整入口。** 提供指标函数及独立评测脚本，默认推理脚本只写 PNG，里面的指标调用与日志代码被注释。评测脚本使用硬编码的作者路径和任务名。[论文表 1][p41] · [推理输出][test-output] · [独立评测入口][metric-path] |
| MIF、MFIF 主结果与消融 | **有图表，缺逐图结果。** 图 3 给 MIF、MFIF 的五项指标分布及均值、中位数。表 2 给 M3FD、MEFB 和 MFIF 的四项消融指标。点图/箱图背后的逐图值和选样没有随正文给出 | **没有图表复现脚本。** 独立评测脚本聚合均值并打印，没有给图 3 的逐图表或出图步骤。活动训练配置中也缺少与表 2 逐项对应的消融启动参数与权重。[论文图 3、§4.6 和表 2][p46] · [评测聚合][metric-pairs] · [四任务配置][options] |
| 灰度化、量化和 MI/VIF 口径 | **有指标名称，缺实现细节。** 指标名称明确，正文未给颜色空间、PNG 量化和实现版本 | **有。** 默认输出为 8 位 PNG。独立评测先用 PIL 将源图和融合图转 `L`，MI 用 256 级灰度联合直方图，分别计算融合图与两源图的互信息后相加。VIF 也对两源图分开算再相加。[推理输出][test-output] · [逐图指标][metric-one] · [MI][metric-mi] · [VIF][metric-vif] |
| MEFB 的 CC/PSNR 参考对象 | **没有说明。** 正文未说明表 1 的 PSNR 是否用单独参考图、哪种像素范围和具体实现 | **有实现。** 该评测函数的 CC 是融合图对两源图相关系数的均值。PSNR 将灰度输入按 255 缩放，先平均融合图相对两源图的 MSE，再转成 dB。需要核对该实现是否用于论文的 59.219 dB。[论文 §4.4][p44] · [CC][metric-vif] · [PSNR][metric-psnr] |
| 评测配对与缺失文件 | **没有说明。** 未给文件命名约定和缺失样本行为 | **有处理逻辑。** 按 A 目录枚举，用 `-A` → `-B` 定位 B，并用 `jpg` → `png` 定位融合图。融合图缺失时跳过。缺文件可能改变最终平均的样本集合。[配对与聚合][metric-pairs] |
| 下游检测和分割 | **有实验说明。** §4.2 引用附录中的下游感知实验 | **缺论文对应的脚本和清单。** 这个原始提交的 UniFusion 入口没有把融合结果接到论文下游检测、分割的完整任务脚本和样本清单。附带的 DINOv3 工具目录不能确认论文用的下游实验配置。[论文 §4.2][p42] · [上游目录][repo] |

### 论文公开的核心数值

| 位置 | 数据 | 指标与 UniFusion 报告值 |
| --- | --- | --- |
| 表 1 | M3FD | MI 4.268，VIF 0.899，Qabf 0.637，Qy 0.982 |
| 表 1 | T&R | MI 3.599，VIF 0.805，Qabf 0.565，Qy 0.980 |
| 表 1 | MEFB | MI 6.861，VIF 1.484，CC 0.906，PSNR 59.219 |
| 表 2 | MFIF | MI 6.253，VIF 1.159，CC 0.973，Qabf 0.685 |
| 图 3 | MIF、MFIF | 五项指标的逐图分布及均值、中位数标记。正文未附逐图值 |

[论文表 1、图 3 和表 2][paper]

## 5. 复现时需要确认的信息

- [ ] 每项任务的训练、验证和测试清单。医学需明确按病例的配对与划分，多曝光需明确独立训练源，多焦点需明确测试 checkpoint 的训练域，T&R 需明确两个集合的样本选择和汇总方式。
- [ ] 双层更新的训练代码及超参数。包括内层和外层初始学习率、衰减方式、Adam 参数、EMA 系数和 EMA 的评测用途。
- [ ] 各表格与消融对应的模型定义和 checkpoint。特别是四块重建的实现来源、冻结时的骨干参数状态和 10,000 步选权重方式。
- [ ] 指标脚本、颜色和量化口径、参考图约定，以及 MIF/MFIF 的逐图分数。
- [x] 本地记录了与作者资料的边界。M3FD 用的是我们自己的筛查划分，双层更新和四块重建来自本地实现。内层初值扫过 `3e-4`、`4e-4`、`8e-4`，外层初值固定 `2e-4`。4:1 是本地试验取值，作者实际比例待确认。[本地实验记录](Experiment.md) · [开发路线](DevRoute.md)

[cvpr]: https://openaccess.thecvf.com/content/CVPR2026/papers/Li_UniFusion_A_Unified_Image_Fusion_Framework_with_Robust_Representation_and_CVPR_2026_paper.pdf
[paper]: https://arxiv.org/html/2603.14214v1
[p32]: https://arxiv.org/html/2603.14214v1#S3.SS2
[p33]: https://arxiv.org/html/2603.14214v1#S3.SS3
[p34]: https://arxiv.org/html/2603.14214v1#S3.SS4
[p41]: https://arxiv.org/html/2603.14214v1#S4.SS1
[p42]: https://arxiv.org/html/2603.14214v1#S4.SS2
[p43]: https://arxiv.org/html/2603.14214v1#S4.SS3
[p44]: https://arxiv.org/html/2603.14214v1#S4.SS4
[p45]: https://arxiv.org/html/2603.14214v1#S4.SS5
[p46]: https://arxiv.org/html/2603.14214v1#S4.SS6
[repo]: https://github.com/dusongcheng/UniFusion/tree/edac73bfd12e4772f0979d320f12a37e575f0f1d
[readme]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/README.md#L13-L33
[dataset-readme]: https://github.com/dusongcheng/UniFusion/tree/edac73bfd12e4772f0979d320f12a37e575f0f1d/Dataset
[options]: https://github.com/dusongcheng/UniFusion/tree/edac73bfd12e4772f0979d320f12a37e575f0f1d/options
[vif]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/options/train_unifusion_vif.json
[med]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/options/train_unifusion_med.json
[mef]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/options/train_unifusion_mef.json
[mff]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/options/train_unifusion_mff.json
[vif-sched]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/options/train_unifusion_vif.json#L96-L105
[optim]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/model_plain.py#L143-L160
[step]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/model_plain.py#L190-L235
[ema]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/model_base.py#L188-L193
[device]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/model_base.py#L97-L110
[load-model]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/model_plain.py#L49-L76
[test-g]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/model_plain.py#L275-L282
[loss-selection]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/model_plain.py#L114-L132
[loss-vif]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/loss_vif.py#L75-L126
[loss-med]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/loss_med.py#L38-L126
[loss-mef]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/loss_mef.py#L28-L125
[loss-mff]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/loss_mff.py#L62-L130
[model-select]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/select_network.py#L202-L217
[network-top]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/network_dinov3.py#L12-L16
[adapter]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/network_dinov3.py#L250-L327
[rec]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/network_dinov3.py#L329-L340
[cross]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/network_dinov3.py#L148-L185
[blocks]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/network_dinov3.py#L342-L391
[freeze]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/network_dinov3.py#L393-L407
[forward]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/models/network_dinov3.py#L417-L483
[train-config]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/main_train_unifusion.py#L23-L70
[train-default]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/main_train_unifusion.py#L249-L250
[seed]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/main_train_unifusion.py#L96-L105
[loader]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/main_train_unifusion.py#L114-L141
[train-loop]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/main_train_unifusion.py#L165-L206
[test-entry]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/main_test_unifusion.py#L27-L45
[test-weights]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/main_test_unifusion.py#L75-L78
[test-output]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/main_test_unifusion.py#L136-L167
[dataset]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/data/dataset_wogt.py#L18-L103
[image-path]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/utils/utils_image.py#L67-L87
[image-tensor]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/utils/utils_image.py#L287-L291
[metric-one]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/Metric/eval_torch.py#L17-L58
[metric-pairs]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/Metric/eval_torch.py#L60-L159
[metric-path]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/Metric/eval_torch.py#L161-L175
[metric-mi]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/Metric/Metric_torch.py#L478-L509
[metric-psnr]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/Metric/Metric_torch.py#L357-L369
[metric-vif]: https://github.com/dusongcheng/UniFusion/blob/edac73bfd12e4772f0979d320f12a37e575f0f1d/Metric/Metric_torch.py#L450-L459
[issue-data]: https://github.com/dusongcheng/UniFusion/issues/2
[issue-checkpoint]: https://github.com/dusongcheng/UniFusion/issues/1
[m3fd]: https://github.com/JinyuanLiu-CV/TarDAL#m3fd-dataset
[mefb]: https://github.com/xingchenzhang/MEFB#dataset
[harvard]: https://www.hms.harvard.edu/aanlib/home.html
[swin-pet]: https://www.researchgate.net/publication/361608928_SwinFusion_Cross-domain_Long-range_Learning_for_General_Image_Fusion_via_Swin_Transformer
[swin-data]: https://github.com/Linfeng-Tang/SwinFusion#medical-image-fusion-med
[dual-pet]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11876600/
[swin-zip]: https://github.com/Linfeng-Tang/SwinFusion/blob/ab8c9ee46a4111527b9b55b6d0e77715f2593ada/Dataset.zip
[swin-config]: https://github.com/Linfeng-Tang/SwinFusion/blob/ab8c9ee46a4111527b9b55b6d0e77715f2593ada/options/swinir/train_swinfusion_med.json#L23-L49
[swin-log]: https://github.com/Linfeng-Tang/SwinFusion/blob/ab8c9ee46a4111527b9b55b6d0e77715f2593ada/Model/Medical_Fusion-PET-MRI/Medical_Fusion/train.log#L94
[swin-issue]: https://github.com/Linfeng-Tang/SwinFusion/issues/7
[harvard-pet-269]: https://github.com/HaoZhang1018/Harvard-Medical-Image-Dataset/blob/488798f7762b91542787f150a7b116b79d9bbb6c/PET-MRI/PET-MRI.zip
[upstream-main]: https://api.github.com/repos/dusongcheng/UniFusion/commits/main
