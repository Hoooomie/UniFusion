# UniFusion 第三轮实验计划｜反差方向、下游效用与跨模态表征

2026-12-16 · 交给运行机器上的 Agent · 单机最多 6 张 H100 · 从接手到交付不超过 10 小时

**执行目标**　请在运行机器的 UniFusion 仓库中实现缺少的实验入口、跑实验、核查结果并提交本地报告。本文可以单独交接。原始代码基线为 [Hoooomie/UniFusion 的 e9e3893](https://github.com/Hoooomie/UniFusion/tree/e9e389380a6b4c1155d2d6f0f987e07f0e71eb83)，分支为 `experiment/dino-spatial-gate-s0`。下文路径均从仓库根目录算起。本文描述的是待执行方案，带有 R3 标记的命令和功能需要先实现。

**首要决策**　只在训练时加入方向监督，能否在不同种子、不同下游模型上改善行人识别？如果简单浅层模型已经能获得这些收益，DINOv3 在什么条件下才值得保留？同时检查反差幅度、方向及可见光纹理分别起了什么作用。不要按 D 的单项排名决定是否复跑。

## 0　交接时先做这几步

1. 记录 `git rev-parse HEAD`、`git status --short --branch`、本地差异摘要与环境。若已在后续提交，先核对本计划涉及的函数及评测协议，保留远端已有改动。不要重置工作区、覆盖历史运行或推送。若需更新源码，设 `GIT_LFS_SKIP_SMUDGE=1`，优先用机器上现成的数据、环境和权重。不要把任何权重同步到交接人的电脑。
2. 建立 `RUN=runs/vif_m3fd/r3/<run_id>` 和 `REP=reports/m3fd/r3/<run_id>`。先写 `RUN/manifest.json`、`RUN/jobs.json` 和 `REP/status.md`。旧目录均只读，现有套件互斥锁除外。复用旧结果须登记路径、哈希及通过的检查。
3. 先验收数据和旧模型，**尽早并行启动缺少的 E2 父模型**。父模型可用已有代码运行。之后一边训练一边实现方向损失、独立评测和表征诊断。保留用于已启动训练的代码快照，避免子进程加载到不同版本。
4. 用一组训练和完整评测校准时间。按第 3 节排队，在保住主对照的前提下尽量跑完扩展组。出现缺项时继续独立可做部分，写明缺失及影响。交付时列出实际完成数，不能把已排队、冒烟或仅训练完的模型当成完整实验。

## 1　动机与预先锁定的问题

上轮的 M3FD 发现集有 300 对，100 张图含 199 个反向行人侧窗。其中 192 个为红外亮、可见光暗。设 `d` 为躯干中位灰度减同侧背景中位灰度，反向指 $d_I d_V<0$。窗口缺口

$$
D=[\min(|d_I|,|d_V|)-|d_F|]_+ .
$$

D 的单位是 8 位灰度级。直接输出任一源图就有 D=0，抹平反差则会增大 D。两端都不能单独代表融合质量。下表是旧 **seed 0** 的点估计，供校验与提出假设使用。

| 旧配置 | M3FD 反向 D | M3FD 行人 AP50 | MSRS 行人 IoU |
|---|---:|---:|---:|
| Aref | 7.391 | 17.01% | 46.45% |
| A11 | 6.412 | 16.65% | 45.85% |
| A11-Base-Lconf | 6.116 | 16.56% | 45.66% |
| A11-Base-VIS-Ldir | 10.112 | 18.68% | 48.71% |
| B12-Sign-Auto-Lconf | 5.396 | 16.58% | 46.12% |
| B12-Sign-VIS-Ldir | 13.380 | 18.76% | 49.38% |

在 11 对匹配配置中，Ldir 相对 Lconf 的行人 AP50 和 IoU 点估计全部上升，M3FD 的 D 有 9 对增大。它们共享数据和种子。A11-Sign-Auto-Ldir 的 D/AP50 为 5.549/17.06%，同权重推理时强制 VIS 变成 9.441/16.28%，按 VIS 重新训练则为 13.529/18.62%。训练目标、底图和推理修正需要拆开。可在 `reports/m3fd/polarity-s0/{summary,paired,cost,screening}.csv` 复查。

| 编号 | 要区分的解释 | 关键实验 | 会改变判断的结果 |
|---|---|---|---|
| Q1 | 保住幅度、选对方向、偏向自然 RGB 外观 | 同架构 L0、Lconf、VIS、IR，第二检测器及昼夜分组 | 只有当前 MobileNetV3 家族受益，结论限于该评测条件 |
| Q2 | 训练改变了底图，或末端修正本身有效 | 无末端修正的独立重训，另在同一底图做等幅换向 | 强制换向且实测符号已改变仍无收益，降低末端选择器优先级 |
| Q3 | 普通局部门控、显式冲突、ViT 容量或预训练贡献 | 同损失 Aref/A00/A01/A10/A11/A1R | A11 未优于同构随机骨干，不能归因预训练语义 |
| Q4 | IR 表征弱、两路空间不一致、语义迁移差、输入分布失配 | 分层检索、同域及跨域探测、预处理与对齐对照 | 定位提高但跨场景语义或下游无增益，不能称对齐解决了融合问题 |

## 2　运行前检查与资源清单

### 2.1 只读预检

以下命令使用 Linux Bash，位于仓库根目录。先检查所分配设备、缓存与测试依赖，最后一条 pytest 只在限制好可用卡、确认能离线运行后执行。参考环境是 `.venv-unifusion`，Python 3.10、PyTorch 2.9.0+cu128、TorchVision 0.24.0。若机器已有可用环境，沿用并记录版本。不要在共享环境中盲目更新包。

~~~bash
export GIT_LFS_SKIP_SMUDGE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=.venv-unifusion/bin/python
if [ ! -x "$PY" ]; then PY="$(command -v python)"; fi
EXP=experiments/vif_m3fd
SPLIT="$EXP/splits/m3fd-3690-300.json"
git rev-parse HEAD
git status --short --branch
date -u
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv
df -h . runs 2>/dev/null || df -h .
df -i .
"$PY" -B -c 'import sys,torch,torchvision,cv2,numpy; print(sys.version,torch.__version__,torchvision.__version__,torch.version.cuda,torch.cuda.device_count(),torch.hub.get_dir())'
sha256sum "$SPLIT"
"$PY" -B -m pytest -p no:cacheprovider -q "$EXP"
~~~

已有测试中用到 GPU 的部分也要纳入互斥调度。记录旧测试失败再修改代码。参考 `run_polarity.environment`，原环境会清除 `LD_LIBRARY_PATH` 并重定向 `TORCH_HOME`。先确认实际可用的 CUDA 和缓存，避免把有效缓存隐藏起来。

### 2.2 文件逐项核验

| 资源 | 位置及检查 | 缺失时处理 |
|---|---|---|
| 训练与测试 | `data/M3FD/{train,test}/{ir,vi}/`、`data/M3FD/split.json`、`experiments/vif_m3fd/splits/m3fd-3690-300.json`。最后一项 SHA-256 为 `7033997e00cac63a4656376ef63afeaf4c596fc0b6ec821f5b16e09539b1b0dd` | 检查同机原始包、已有挂载和清单。固定 3,690 训练、300 测试，训练侧剔除的 210 对不得回流。旧 `split.json` 可能有 3,900 训练 ID，始终传 `--split-manifest`。训练数据缺失可先评历史输出 |
| 检测与窗口 | `data/M3FD/labels/*.xml`、`runs/vif_m3fd/gate-s0/sources.json`、`windows.csv`。对照 `reports/m3fd/contrast-conflict/all-scores.csv` 和 `reports/m3fd/benchmark/detection/label-manifest.json` | 有原 XML 就用 `gate_windows.source_table` 的逻辑在新目录重建。已有 sources 可核验后复用。缺两者则暂停依赖真值的项目，不用检测预测充当真值。不能假设训练图带框 |
| DINOv3 ViT-S/16 | `weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`，SHA-256 为 `08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d` | 首查同机缓存、原实验记录和许可覆盖的已有文件。只有已核对内容的骨干才可代用。已有 E2 时 Aref/A00 可独立微调。`compare.build_model` 从头训练 E2 会先读 ViT 再移除，不能默默换随机骨干 |
| 父模型与旧运行 | `runs/vif_m3fd/gate-s0/E2/10000_G.pth`、同级 `Aref,A00,A01,A10,A11,A1R`（按存在情况）、`runs/vif_m3fd/polarity-s0/` | 以各自 `protocol.json`、`analysis.json` 或 `manifest.json`、G 哈希和步数验收。缺 E2 按种子重训。Git 中旧 xattn 和 MoT 权重都不是 E2。先检查是否为 LFS 文本指针 |
| M3FD 检测器 | 查现有 `TORCH_HOME`、`.experiment-tmp/torch/hub/checkpoints/` 的 `fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth`，记录完整哈希 | 防止 TorchVision 自动联网。若主评测器缺失且没有同协议缓存预测，用可用的第二检测器另列结果，标明主指标不可比 |
| MSRS | `runs/vif_m3fd/msrs-grid-s0/inputs/{ir,vi,Segmentation_labels}/`、`protocol.json`。逐 ID 核对 `reports/msrs/value-grid-s0/inputs.csv` 中的尺寸与三路哈希 | 可从现有 `.experiment-tmp/transfer/msrs.zip` 按 `run_msrs_grid.py` 的固定提交和 SHA 解出必要文件。切勿混用开发图 |
| MSRS 分割器 | `.experiment-tmp/transfer/lraspp.pth`，SHA-256 为 `d234d4eae9d55d5f76de18b77cf0dc62c66fe5c5482758209d00f950c92bb280` | 未找到时照做无模型的掩码反差和画质。其他分割器单列，不能填入 LR-ASPP 栏 |

优先复用运行机本地资源。不要执行全仓库 LFS 拉取，默认禁止下载模型权重。缺权重时先找已有授权的本地缓存、挂载和旧运行，仅在另获明确许可后才能下载。依赖不可用就记录 `blocked` 并启动其余独立任务。`gate_labels.py`、`prepare_data.py`、`run_msrs_grid.prepare()` 会访问网络或重写已有数据，先读代码，禁止把整套准备过程当作默认预检。

**划分验收**　所有 ID 按字符串保留前导零。M3FD 全集必须复现 1,090 名行人、124 图、193 个有窗口的行人、311 个侧窗（反向 199、同向 99、零 13），其中双反向 68 人。剔除 `reports/m3fd/ablations/bilevel-ablation-2000/near-duplicate-screen.json` 的 33 个测试 ID 得到 267 图、84 张反向图、165 个反向窗。MSRS 为 361 对，day 179、night 182，`gap>5` 得 159 对。159、267 是敏感性子集，之前都看过，不能写成全新独立验证。禁止用上述测试标签、检测结果或窗口选择训练区域、调参、选层和提前停止。

## 3　时间账与调度

### 3.1 预算依据

`reports/m3fd/semantic-gate-s0/training.csv` 中，双卡 E2 的 10k 步累计 1,179.8 秒，Aref、A00、A01 的 2k 步约 187–189 秒。`reports/m3fd/polarity-s0/cost.csv` 中单卡原尺寸前向中位数约 82–99 ms/图。前向时间未包含写图、检测、分割及重采样。新损失和整套评测的实际墙钟未知。

启动前临时按每个双卡父模型 35 分钟、每个双卡微调 12 分钟（含独立冒烟）、每个单卡 M3FD 完整评测 18 分钟、每个单卡 MSRS 完整评测 12 分钟预留。以上是**调度假设**，不是性能保证。以 24 个核心单元完全重算为例，三个父模型一波 35 分钟，微调 $8\times12=96$ 分钟，两套评测 $4\times30=120$ 分钟。合计约 251 分钟，尚未算开发、校准、探测、排队和报告。若扩至 40 个单元，对应估计为 $35+14\times12+7\times30=413$ 分钟。用首轮数据修正，避免按 60 GPU·小时均摊就承诺全部跑完。

| 相对 T0 | 计划与验收点 |
|---|---|
| 0–20 分 | 清点资源、锁定协议和可用卡、检验旧状态，先复用或排队 E2 |
| 20–95 分 | 缺失的 E2 最多三组双卡并行。同时写 R3 队列和损失、做单测，能启动的源图探测穿插进行 |
| 95–145 分 | 优先让 A11/VIS 完成首个全流程，Aref/IR 验方向分支。若 A11/VIS 可复用，则用下一未跑的同架构单元计时。核对种子 0 基线、吞吐与峰值磁盘。若开发超时，先保无末端修正的核心实验 |
| 145–390 分 | 核心 24 单元滚动训练和评测，优先完成匹配对。并行做首批等幅换向、第二检测器和 DINO 诊断。每 15 分钟重估 |
| 390–510 分 | 按剩余量准入扩展包。若核心延迟，先收齐已有对照。有余量可提前开始扩展 |
| 510–540 分 | 停止发新训练，收齐已准入的评测和重试。全部本轮 GPU 进程在 540 分钟内退出 |
| 540–590 分 | 完成配对统计、核验、图表、报告及复现记录，核对进程和文件 |
| 590–600 分 | 只处理异常收尾，交付已完成结果，不再发任务 |

### 3.2 资源硬约束

- 单机只使用分配给本任务且空闲的 GPU，最多 6 张。沿用 `run_gate.idle` 的 UUID 筛选和空闲等待，尊重上游 `CUDA_VISIBLE_DEVICES`。复用 `runs/vif_m3fd/gate-s0/suite.lock` 的非阻塞 `flock`。检测到旧任务时不抢锁、不改其队列。等待也计时。训练一组 2 卡 DDP，最多 3 组并行。评测每组 1 卡。常用混排为 2 训 + 2 评或 1 训 + 4 评。不要用 6 卡 DDP 硬分全局 batch 16。
- 每个任务以独立进程组启动，记录 PID、进程组、卡 UUID、开始时间、阶段与日志。看门狗独立于队列，检查剩余秒数、心跳和磁盘。无论预测如何，T+535 停止发新 GPU 任务并通知本轮 worker 在最近的保存点退出。T+538 对仍在运行的自有进程组发 TERM，宽限 60 秒后只强制结束已核实属于本轮的残留。禁止全局杀进程或重置 GPU。
- 首个模型记录双卡训练、M3FD 前向/写图、检测、MSRS 前向/分割、统计、峰值显存、磁盘与 CPU 时间。至少再测一轮真实并发。冷启动按上表，实测后按同类任务并发墙钟的保守上界（少于 3 组取已测最大值，否则取 P90），另加 25% 余量。每次准入模拟已在跑任务的剩余时间与父子依赖，完成训练后还需预留其评测。可用保守分波上界 `ceil(训练数/floor(空闲卡数/2))×训练耗时 + ceil(评测数/空闲卡数)×评测耗时`，无可用槽时等待并重估，不得除零。
- 一次只准入能在 T+540 前完成**整个匹配包**的扩展。暂时没有空卡可执行 CPU 统计或审计。若预测超时，依次取消未启动的探索变体、附加种子扩展、次要画质与可视化，保住核心对照和独立复跑。极限情况下保住 A11 与 Aref 的 VIS/Lconf 配对，再补 L0、IR。不能只给某个配置少训或用早期检查点替代终点。
- 训练前测试输出盘原子改名和硬链接，`compare.py` 使用硬链接建立 `final.pt`。仓库盘始终保留 30 GiB，另查输出盘空闲空间和 inode。按首个完整模型实际占用 × 待跑数 × 1.25 估算。默认只保存必需的 G、恢复状态、指标和 8 位 PNG，逐像素中间量只留诊断样本。磁盘不足先减扩展，不删除历史文件。

## 4　从清单生成实验，不按结果选种子

### 4.1 运行清单

把下面唯一的 JSON 代码块另存为 `RUN/design.json`，在运行前写脚本展开。每个 block 内取 `seeds × models × losses × token_modes` 的笛卡尔积。一个单元是一次从对应 E2 独立微调到 2,000 步及两套终点评测。父模型、共同源图、推理干预、表征诊断和第 8 节候选另计。

~~~json
{
  "version": "r3.1",
  "baseline": "e9e389380a6b4c1155d2d6f0f987e07f0e71eb83",
  "time_minutes": {"wall": 600, "last_train_start": 510, "gpu_stop": 540, "report_due": 590},
  "max_gpus": 6,
  "train_world": 2,
  "eval_world": 1,
  "parent_steps": 10000,
  "tune_steps": 2000,
  "id": "s{seed}__{model}__{loss}__{token_mode}",
  "blocks": [
    {"block": "C0",  "seeds": [0],   "models": ["A11","Aref"], "losses": ["VIS","Lconf","L0","IR"], "token_modes": ["native"]},
    {"block": "C12", "seeds": [1,2], "models": ["A11","Aref"], "losses": ["VIS","Lconf","L0","IR"], "token_modes": ["native"]},
    {"block": "G0",  "seeds": [0],   "models": ["A00"],        "losses": ["VIS","Lconf","L0","IR"], "token_modes": ["native"]},
    {"block": "S0",  "seeds": [0],   "models": ["A01","A10","A1R"], "losses": ["VIS"], "token_modes": ["native"]},
    {"block": "N0",  "seeds": [0],   "models": ["A11"],        "losses": ["VIS"], "token_modes": ["imagenet"]},
    {"block": "G12", "seeds": [1,2], "models": ["A00"],        "losses": ["VIS","Lconf","L0","IR"], "token_modes": ["native"]}
  ]
}
~~~

- **核心 C0 + C12 共 24 个**。先按种子凑齐 `A11/Aref × VIS/Lconf` 的 4 个，再补同种子的 L0、IR。种子 1、2 独立复跑，不因种子 0 的 D 或 AP 好坏改变顺序或准入。没有对应父模型时，先跑其他已就绪的完整配对。
- **首批诊断**与核心穿插。第 6 节六个等幅干预、第 7 节冻结表征和第 9 节第二检测器优先于扩展训练。GPU 吃紧时用同一次前向产生六个输出，检测与分割仅对未命中缓存的图重跑。
- **扩展 G0 → S0 → N0 → G12**，分别新增 4、3、1、8 个。全表 40 个唯一 ID，其中 36 个构成 3 架构 × 4 目标 × 3 种子的完整交叉。加 3 个父模型最多 110,000 正式训练步。提前验收可复用项，节省的时间按此顺序补齐，再做第 8 节。分配按任务 ID 去重，不能把同一基线作为多次独立运行计数。
- 复用候选仅限同协议的种子 0 旧 Aref/A00/A11（L0）以及 A11-Base-Lconf、A11-Base-VIS-Ldir。验明父模型、训练参数、数据顺序、输出路径、终点 G、评测图及代码等价性。若仅缺逐样本评测就用原 G 重测，只有汇总表则重训。旧 Base 带的标记 buffer 由旧入口严格加载，对比输出后登记映射，不用 `strict=False` 隐藏不匹配。种子 0 的历史复用只算探索证据。

### 4.2 固定模型与训练协议

| 模型 | 对照内容 | 主要可解释的差值 |
|---|---|---|
| E2 | 原网络只保留输入分支，在同种子下训练父模型 | 给该种子的所有子模型同一起点 |
| Aref | E2 继续微调，无门控、无 DINO | 测纯训练目标能做到多少 |
| A00 | 仅用局部特征的空间门控 | A00−Aref 测普通局部门控 |
| A01 / A10 | 局部门控分别加预训练 DINO 或显式冲突图 C | 与 A00 比较各自增益 |
| A11 | 局部 + C + 冻结预训练 DINO，均进入 gate | A11−A10 测给定 C 时的 DINO 增量 |
| A1R | A11 等结构，骨干换为冻结的同构随机 ViT | A11−A1R 测预训练相对随机特征的增量 |

主表全部直接输出融合底图 $F_0$，不开 Sign、Auto、末端滤波或推理重加权。A11−Aref 包含门控、C 和 ViT 三项变化。只有 S0 与 G0 结合才可拆项，S0 的解释限于 VIS 和 seed 0。原跨模态注意力在每头的通道维做相关，单头矩阵为 $8\times8$。同一空间增益加到双向 V 不能直接指定哪个模态提供亮暗方向。上轮已扫过 16 条路径，本轮不重复全扫。

1. 固定 `original`、VIF、ViT-S/16、`rec_depth=4`、全局 batch 16、双卡各 8、每进程 3 workers、128×128 裁剪。沿用原数据增强、取样器、优化器与 AMP 策略，前向 BF16，损失和统计 FP32。每个种子独立给 E2 跑满 10,000 步，原 bilevel 内外层 LR 分别为 `8e-4`、`2e-4`，按原指数调度降至 0.1 倍。不得用 seed 0 父模型替代 seed 1/2。
2. 每个子模型都重新装入该种子 E2 的 `10000_G.pth`，重置 Adam 和数据流。按 `start_gate_tuning` 冻结表示模块及其 BN 缓冲、重建分支和骨干，只训练原可训练融合部分及存在的门控，固定 LR 分别为 `2e-5`、`2e-4`。同种子共享可比参数初值及批次，沿用 `gate_experiment.configure`。`random_vit(seed)` 已内部加 10000，不要重复加。
3. 100 步保存恢复状态，保留第 500、2,000 步独立 G。500 步只看训练轨迹，正式结果固定 2,000 步，不挑最佳步或替换为 EMA。每次恢复检查协议签名、种子、父 G、步数、优化器和取样器状态。

### 4.3 同一个训练目标，只改方向项

对未做编码器归一化的 [0,1] 输入和未裁剪融合输出取 $Y=0.299R+0.587G+0.114B$，单通道直接用。5×5 均值平滑只计有效像素。在正 x、正 y 上分别取距离 8、16、32 的有效边 $e$，每条算一次，无环绕。差分 $B_e$ 定义为远端减近端。记三路平滑差分为 $i,v,f$。对源图、符号、掩码和权重停梯度。

$$
m=\min(\lvert i\rvert,\lvert v\rvert),\qquad
w=\mathbf1[iv<0]\,\mathrm{clip}((255m-5)/15,0,1),
\quad L = L_{\rm fusion}+\lambda\frac{\sum_e w_e\ell_e}{\sum_e w_e+10^{-8}},\quad\lambda=1.
$$

| 代号 | $\ell_e$ | 解释 |
|---|---|---|
| L0 | $0$ | 原 `models/loss_vif.py` 中 `fusion_terms` |
| Lconf | $[m-\lvert f\rvert]_+$ | 只要求绝对反差过下限，两个方向均可 |
| VIS | $[m-\mathrm{sign}(v)f]_+$ | 同一幅度下限，要求匹配可见光方向 |
| IR | $[m-\mathrm{sign}(i)f]_+$ | 同一幅度下限，要求匹配红外方向 |

这是训练边上的代理量。行人侧窗 D 使用中位数，不能拿边损失直接替代。VIS/IR 对选错方向的边仍有梯度，Lconf 在足够强的反向边上已为零。故 VIS−Lconf 同时改变了监督方向与有效梯度分布。**VIS−IR** 是等式结构更接近的方向对照，仍需结合第 6 节的实测幅度解释。

DDP 对分母和覆盖统计做 `all_reduce(SUM)`，分子保持本地计算图，各卡返回 `world_size * local_num / (global_den + 1e-8)`，再由 DDP 平均梯度。空掩码时构造 `fused.sum()*0`，即使一张卡为空也要参加所有集合通信。全局记录有效边比例、权重和、激活的 hinge 比例、各项 loss 及额外损失对融合 RGB 的梯度范数与原损失之比。只作解释，不根据测试结果调整 λ。

## 5　给实现 Agent 的代码与验收约定

### 5.1 按最小改动接入

在 `experiments/vif_m3fd/` 增加独立的 R3 调度、评测和汇总入口，参数化输出根目录。让调度入口支持生成清单、只打印命令、执行、按原截止恢复和只汇总。沿用下列函数及计算协议。**不要直接启动** `run_gate.py`、`run_polarity.py`、`polarity_suite.py` 或 `run_msrs_grid.py` 的整个旧流程，它们有固定目录、旧矩阵、额外数据依赖和旧复跑条件。

| 改动位置 | 最小实现与检查 |
|---|---|
| `compare.py` | 新增 `--r3-loss {L0,Lconf,VIS,IR}` 和 `--r3-token-mode {native,imagenet}`，未指定时完全保留旧行为。`--experiment` 继续指定原架构。R3 参数写入协议、断点签名及独立 G 的伴随元数据，训练、重载、评测校验一致。不要注册与 `A11` 等重名的 `Cell` |
| `gate_experiment.tune_step`、`polarity.py` | 沿用 `stage="predict"` 得到的 fused，按 4.3 调用独立损失。原 `contrast_loss` 在 `logits is None` 时默认取 VIS，IR 必须显式选 `di`。不要为了改符号加可训练方向头。同步修改 `loss_window` 的长度、指标索引与记录条件，避免 `cell=None` 时漏算 |
| `models/network_dinov3.py` | 原生路径保持原样。仅 N0 在抽取 token 前另取分支做归一化。若做适配器，冻结抽特征可放在 `no_grad`，训练投影须移出该作用域 |
| `compare.evaluate`、`gate_windows.evaluate_images`、`gate_detection.detect`、`gate_stats.aggregate` | 实现训练后串接，核查输入是 RGB、A 为 IR、B 为 VIS。`evaluate_images` 和 `aggregate(name,root=...)` 内仍会从旧 `OUT` 读 `sources.json`，显式传入核验后的来源。并发任务禁止共享可写文件 |
| `run_msrs_grid.probe`、`polarity_report.msrs_contrast` | 抽出只读数据入口，分别传入 MSRS 源图根目录、模型 PNG 目录和新结果目录。避免 `other_sets` 连带要求其他外部数据。预先确认模型缓存，禁用自动下载 |

### 5.2 可移植命令模板

以下是**各任务工作进程**的模板。E2 使用已有入口，子模型的两个 R3 参数须先按上节实现。由调度器在每个进程传入第 2 节变量及 `SEED,OUT,MODEL,LOSS,TOKEN,PARENT_G,DATASET,EVAL_OUT` 中所需项，导出该任务专用的 `CUDA_VISIBLE_DEVICES`。`OUT` 为该父或子训练独占目录，`EVAL_OUT` 另按数据集分开。一个任务只调用对应的一个函数。把实际展开的完整命令保存到日志。

~~~bash
set -euo pipefail
train_e2() {
  "$PY" -B -m torch.distributed.run --standalone --nproc-per-node=2 \
    "$EXP/compare.py" train --variant original --optimization bilevel \
    --experiment E2 --rec-depth 4 --batch 16 --inner-lr 8e-4 --outer-lr 2e-4 \
    --patch-size 128 --workers 3 --seed "$SEED" --amp --split-manifest "$SPLIT" \
    --steps 10000 --save-every 100 --verify-resume --output "$OUT"
}
tune_r3() {
  "$PY" -B -m torch.distributed.run --standalone --nproc-per-node=2 \
    "$EXP/compare.py" train --variant original --optimization bilevel \
    --experiment "$MODEL" --rec-depth 4 --batch 16 --inner-lr 8e-4 \
    --patch-size 128 --workers 3 --seed "$SEED" --amp --split-manifest "$SPLIT" \
    --r3-loss "$LOSS" --r3-token-mode "$TOKEN" --init-checkpoint "$PARENT_G" \
    --gate-lr 2e-4 --outer-lr 2e-5 --lr-final-multiplier 1 \
    --steps "$TUNE_STEPS" --save-every 100 --verify-resume --output "$OUT" "$@"
}
render_r3() {
  case "$DATASET" in
    m3fd) set -- --split-manifest "$SPLIT" ;;
    msrs) set -- --test-data "$MSRS_INPUT" ;;
    *) return 2 ;;
  esac
  "$PY" -B -m torch.distributed.run --standalone --nproc-per-node=1 \
    "$EXP/compare.py" test --variant original --rec-depth 4 --seed "$SEED" --amp \
    --experiment "$MODEL" --r3-loss "$LOSS" --r3-token-mode "$TOKEN" \
    --checkpoint "$OUT/2000_G.pth" --output "$EVAL_OUT" "$@"
}
~~~

正式微调传 `TUNE_STEPS=2000`，`PARENT_G` 必须指向同种子的 E2。`MSRS_INPUT` 默认为 `runs/vif_m3fd/msrs-grid-s0/inputs`。`render_r3` 只产融合图和通用画质指标，随后仍需调用窗口、检测或分割、统计与完整性检查。为避免并发重载造成冲突，训练与评测在不同进程执行。

### 5.3 以下检查不过，不扩大相应队列

1. **数值单测**。先对差分函数的输出测试。以灰度级列 $(i,v,f)=(40,-20,10)/255$，$w=1$，Lconf、VIS、IR 单边惩罚乘 255 后依次为 10、30、10。改 $f=30/255$ 后应为 0、50、0。交换两源应交换 VIS/IR，三路同时取负应保持损失。检查同号、零、5/20 阈值、边界不环绕、常量图、单通道与 RGB。对激活的非折点验证梯度方向。核对单进程整批与双卡平均梯度，包括一张卡空掩码、两卡同时为空。
2. **连续与恢复**。每种新执行路径至少一组在独立 `smoke/` 下以 `TUNE_STEPS=20` 执行 `tune_r3 --stop-after 10`，同目录执行 `tune_r3` 接到第 20 步。另在空目录连续跑 20 步作对照。核对步数、数据与 LR 轨迹，记录数值偏差。检查应训练参数有有限梯度、冻结项无梯度、冻结哈希和 BN 缓冲未变。确认独立 G 严格重载、状态摘要一致，在 127×125 非整齐裁剪上与在线 eval 前向一致（`rtol=0, atol=1e-5`）。正式训练始终另起目录。
3. **比较是否匹配**。核对两 rank 各自第 1、20、200、2,000 步的批次指纹，同种子不同配置按 rank 对齐，父子检查共有步。同种子的 E2 G 哈希须一致。`common_hash` 排除了 gate 和骨干，另存 gate 共有部分、完整 gate 和 ViT 的初值哈希。确认零初始化门控输出为 0.5，固定 IR/VIS 对应项产生不同梯度。
4. **旧协议回归**。用同一旧 G 和相同输入复算一项，先比 ID、输出尺寸及 PNG 哈希。若不一致，定位环境、量化或代码原因。作为本轮排错警戒值，D 差超过 0.05 级、AP50 或 IoU 绝对差超过 0.001、Qabf 差超过 0.0005 时停止混用旧缓存。它们只用于同权重回归，不约束重训结果。缺旧 G 时标明无法做此项，优先核对源图和旧逐图统计。

## 6　锁住同一张底图，分离方向和幅度

### 6.1 主干预 F0 + 2×3 组，无需训练

取 `s0__A11__L0__native` 的同一次未裁剪、未量化 $F_0$ 前向，转 FP32。若该权重确实不可用，整个包统一替换成同种子 Aref/L0，另列结果。旧 `polarity.target(method="Sign")` 在固定门控 g 时，将参考从 VIS 换成 IR 会同时把目标幅度改变 $(|i|-|v|)/2$。这解释了为什么仅比较旧 `fixed_ir` 与 `fixed_vis` 还不能识别方向效应。

| 目标幅度 $a_e$ | 锁定 VIS 方向 | 锁定 IR 方向 |
|---|---|---|
| $\min(\lvert i\rvert,\lvert v\rvert)$ | V-min | I-min |
| $(\lvert i\rvert+\lvert v\rvert)/2$ | V-mean | I-mean |
| $\max(\lvert i\rvert,\lvert v\rvert)$ | V-max | I-max |

沿用 `polarity.smooth/edges/difference/transpose` 和 4.3 的权重。对每个组合设 $t_e=\mathrm{sign}(v_e)a_e$ 或 $\mathrm{sign}(i_e)a_e$，以 $S$ 表示 5×5 平滑。计算

$$
f_e=B_e S(Y(F_0)),\qquad
\delta=\frac1{24}\sum_e B_e^\top\{w_e(t_e-f_e)\},\qquad
F'=F_0+(\delta,\delta,\delta).
$$

每组均从 $F_0$ 出发，只做一次同强度更新。源图权重、边集合、尺度、后续裁剪与量化一致。$B_e^\top$ 向近端减、远端加，不另乘平滑转置。验证零权重时输出完全不变，量化前各通道修正和近零。**不要从已落盘 PNG 倒推 $F_0$**。测试标签只在算分阶段使用。

- 在 M3FD 300 图跑完六个组合及原图。预先指定 **V-mean 对 I-mean** 为首要换向对照，两者各自再与 $F_0$ 比。固定方向看 max−min，比较两行换向效应之差。MSRS 至少迁移原图和 mean 这一对，有时间补齐其余四组。
- 每个组合保存有权重边的加权目标符号命中率、实际 $|f'|$、$\lvert f'-t\rvert$、相对底图的翻向率、亮度改动 MAE、裁剪比例以及行人窗口的同类统计。边级以 $w$ 加权，窗口按图汇总。记录 PNG 量化前后差距。邻边耦合会让**目标等幅、实现幅度不等**。若符号几乎没动，说明此次干预太弱，不能推出方向不重要。若幅度也明显改变，只能报告两种目标策略的总效应。
- 把任务指标、D、方向命中率、纹理变化放在同一张图。若在某个方向下增大目标幅度能减小 D，却让 AP/IoU 下降，说明该干预中存在取舍。只有 D 与任务分数的相关性，无法说明应主动增大 D。

### 6.2 已有模型的低成本复核

1. 旧 `A11-Sign-Auto-Ldir`、`A11-Sign-VIS-Ldir` 若有原 G 或可追溯的逐图结果，在各自权重内比较 `normal/off/fixed_vis/fixed_ir`。固定 `off` 再跨权重比较，可估计训练后底图差别。末端差值仅用于复核，不能混入 6.1 的等幅矩阵。若 Auto 选向几乎恒定，报告选择比例及按源强弱分组的比例。
2. 对 `A11/VIS` 和可用的 `A01/VIS` 种子 0 比较原 g、每图有效区均值广播、`identity` 的 0.5、`shuffle` 的共用空间置换。均值只在未填充区域求，再广播到计算所需网格。只改 g，保持其余输出路径一致。原 g 优于均值支持局部变化有用。均值优于 0.5 仅支持全局偏好。置换属于分布扰动，独立重训的 A10 对照更适合判断增量价值。

## 7　DINO 的跨模态表征检查

重点区分三个问题。IR 自身能否读出行人和车辆？训练在 VIS 的同一读出器能否迁移到 IR？融合器是否从这种迁移中获益？三者要分别给证据。

### 7.1 固定抽取条件

- 复用 `models/network_dinov3_joint.py` 的 `load_dino_backbone`。构造完成后再加载、核对并冻结骨干，防止外层递归初始化覆盖预训练权重。`eval()`，关闭梯度。一次调用 `get_intermediate_layers(x,n=[2,5,8,11],norm=True,reshape=True)`，依次对应第 3、6、9、12 个 block。用 patch token，排除 CLS、register 与不完整的补边块。主表预先指定最后一层，其余只画趋势。
- `native` 复刻 `DinoFusion.prepare_pair`，单通道复制成 RGB，右、下反射补齐到 16 的倍数，用仓库均值 (0.4488, 0.4371, 0.4040) 和原 `img_range`，无逐通道标准差。`imagenet` 在同样补齐后的原始 [0,1] RGB 上按 (0.485, 0.456, 0.406) 减均值再除以 (0.229, 0.224, 0.225)。**只改变 token 输入**，保持浅层、C 和损失输入不变。检查没有重复减均值。N0 训练和推理均用同一新预处理。
- 先做预训练 native、同构随机 native、预训练 imagenet。增加 VIS 灰度复制对照，比较 IR↔彩色 VIS 和 IR↔灰度 VIS。用同一批 ID、同一坐标，保存特征范数、空间方差、有效秩或两两余弦分布以识别塌缩。按图分批，尽量不存完整特征。

### 7.2 空间对应诊断，不把同位置相似当作语义

在 M3FD 300 与 MSRS 361 分开做。时间紧时先以 `sha256("r3|"+id)` 升序取各 100 图，不看输出选样。记录 ID。每图按相同规则固定最多 128 个有效查询块，候选为另一模态该图全部有效块。L2 归一化后余弦检索，分别报 IR→VIS、VIS→IR 的同格 Top-1、切比雪夫距离 ≤1 格的命中率、中位像素误差和正确格相对远处候选的相似度差。先按图平均。对行人内部、轮廓和背景分开复查，列出有效查询数。

| 负对照或参照 | 实施方法 | 能排除的解释 |
|---|---|---|
| 位置捷径 | 同尺寸不同场景配错图，仍以同坐标算伪命中。另做候选坐标随机置换 | 绝对位置、常见天空/路面布局或随机命中 |
| 已知位移 | 提取前将 VIS 向右平移 32 像素，无环绕，剔除越界和补边附近查询，分别以原位置和移后位置判分 | 命中是否跟随内容移动。若仍偏原坐标，不能把高 Top-1 全解释为对应 |
| 同模态参照 | VIS 与灰度 VIS、IR 与轻微亮度扰动的 IR 做相同检索 | 配准、纹理和颜色变化造成的困难程度 |

不同场景以来源/序列分组后确定性错配，缺序列标签时记录近似分组方法。检查遮挡、过曝、低纹理和配准误差。已有错位可使精确命中下降，同时 ±1 格仍高。不能用测试时选出的最优平移去改融合输入。

### 7.3 语义迁移探测

1. 从 `run_msrs_grid.DEV` 读取原有 120 个 **MSRS train** ID，核对已有归档 `train/{ir,vi,Segmentation_labels}` 是否齐全。冻结训练清单，确认与测试 ID、像素哈希无重叠。按相同序列分组，约 80% 组拟合、20% 组检查，只在开发侧验代码。无序列时按去后缀的数值 ID 每 20 帧分块并记录近邻风险。单独报告与 120 个开发 ID 保持间隔的 159 测试图。
2. 每个 16×16 块忽略 255，在有效像素 ≥128 且多数类占比 ≥60% 时赋标签。类别为 person=2、car=1、其余有效像素合并 other。每张图每类最多固定抽 32 个训练块，测试用全部合格块。报告被剔除的小目标比例。以 L2 归一化 token 为输入，带截距的三分类线性层，类别权重为训练频率倒数后归一化，固定 AdamW、LR 0.003、weight decay 0.01、batch 512、20 epochs、seed 0。每层每种输入独立拟合，无测试调参或挑 checkpoint。
3. 同一 VIS 拟合头分别在测试 VIS/IR 上评估，再按 IR 拟合反向做。报告四格的逐类召回、macro-F1、混淆矩阵和图像配对区间。对固定目标 IR，计算 `IR→IR − VIS→IR`，固定目标 VIS 时算 `VIS→VIS − IR→VIS`。同目标差值可以控制目标模态本身的难度。互换训练域时保持图与标注样本相同。探测器只作诊断，不得向融合网络传入标签或梯度。
4. 如果缺开发标签，做免拟合的跨场景同类检索。固定两组不重叠的场景作查询与图库，反向重复，按类平衡图库，禁止同图、同序列和近邻帧互检。逐类报 Top-1 与随机基准，标为描述性证据。若连掩码或可用框都不齐，只交空间对应，明确语义迁移尚未测量。

**判读**　IR 域内也很弱，优先查输入与红外特征质量。两域域内均好、跨域明显下降，才有较强理由做轻量对齐。空间或语义读出改善而 N0、S0、下游均无对应收益，应检查融合网络是否真正利用了这些信息。线性探测受读出能力限制，失败不能证明表征中完全没有语义。

## 8　有余量再按顺序加做的实验包

先确保主表、首批诊断和报告都能在时限内交付。每包单独计时，补做的代码、步数和指标独立登记，**不计入 40 组**。下列五包是候选上限，预算不足时整包跳过。所有额外重训固定 seed 0、同 E2 和 2k 步，独立目录。若只有单个条件可跑且无法形成对照，优先补一项缺失评测。

### P1　有符号梯度基线，新增 2 次微调

参考 [AngularFuse 的梯度向量选择](https://arxiv.org/html/2510.12260v1) 与 [DM 梯度策略](https://arxiv.org/abs/2510.13067) 的动机。当前 `models/loss_vif.py:Sobelxy` 会返回 $|G_x|+|G_y|$，已丢掉符号。另写保留正负的两个 Sobel 核，在亮度上计算，只用有效内区，两个核均除以 8。保持 Aref 原损失，附加两种目标各一组。

- `VecMax` 选择 $\|G_I\|_2>\|G_V\|_2$ 时的完整 $G_I$，其余取完整 $G_V$。
- `AxisMax` 在 x、y 各选绝对值更大的带符号分量，平局取 VIS。两轴可能来自不同源。
- 两组同用 $L_{\rm extra}=\mathrm{mean}_{p,c}|G_F(p,c)-T(p,c)|$，$c\in\{x,y\}$，系数 1。对照 Aref/L0、Lconf、VIS、IR，报告额外梯度量级。它们同时改变支持范围与尺度，只是把已有选择规则移植到本仓库，不能宣称复现整篇论文或纯粹比较方向。若机器已有 [GTF](https://github.com/jiayi-ma/GTF/blob/master/Demo.m) 可运行实现，可额外做免训练参照，记录模态顺序、默认参数与灰度转 RGB 流程，不阻塞上述两组。

### P2　轻量跨模态对齐，新增 2 个适配器和 2 次微调

目的是检验**真实配对信息**能否带来额外收益。训练只用 M3FD 的 3,690 对 train，不用测试框或 MSRS 标签。保留 A11 两路局部细节、强度和 C，仅对门控接收的 IR 最后一层 384 维 token 加残差映射 $P(z)=z+W_2\,\mathrm{GELU}(W_1z)$，瓶颈 64，末层零初始化。VIS 作为冻结锚点。浅层 IR 仍单独进入融合网络，避免强迫温度线索与可见光外观逐点相同。

1. 两个适配器同初值、同训练批次，冻结 DINO。单卡固定 1,000 步，batch 16 对、同步 128 裁剪、每图固定随机抽 16 个不同格，AdamW、LR 0.001、weight decay 0.01。归一化后以余弦相似度、温度 0.1 做双向 InfoNCE。正例为同图同格，其余图的同坐标及其他坐标作负例，屏蔽本图非正例。反向按相同规则。加 $0.1\,\mathrm{mean}\|P(z)-z\|_2^2/384$ 限制改动。
2. `matched` 用真实配对。`scrambled` 将批内 VIS 图像循环错开一位，保持格坐标与训练预算相同，按新配对关系构造正负索引。两组记录方差、有效秩、训练损失和样本重复情况。错配可能有害，必须保留未经适配的 **A11/VIS 原生恒等映射** 作为第三个对照。
3. 先冻结适配器，再各自重跑 A11/VIS 2k，适配器权重入 G，校验冻结哈希。重测第 7 节最后一层和两套下游。若 matched 只超过 scrambled 而未超过原始 A11，尚无部署价值。若只改善同坐标检索，优先查位置捷径、未配准与投影塌缩。正负对可能受重复场景干扰，记录此限制。

### P3　能否按局部可靠性切换，新增 1 次微调

在 A11 上使用 4.3 的相同权重和幅度。取 VIS 边两端 5×5 平滑亮度的均值 $b$（8 位），仅在可见光亮度极端且红外反差更强时选 IR。精确定义为 `((b < 32) or (b > 223)) and (abs(i) > abs(v))`，其余选 VIS。只用源图，勿在测试集调阈值。报告按权重计算的 IR 选择率及 day/night 分布，比较同种子的固定 VIS 与固定 IR。若几乎不切换，只能说明规则没有充分改变处理。若旧 Auto 的两方向基线不全，不声称优于已学习的最优选择器。

### P4　首轮注意力 V 的方向性，新增 2 次微调

固定 A11/VIS 的门控与 token 路径，给第一个双向交叉块增加相同大小、零初始化的 `3→8` 冲突图投影，令 $h=0.5\tanh(WC)$，插值到 V 分辨率，放在 KV 深度卷积之后、注意力乘 V 之前。`shared` 两次均乘 $1+h$，`opposed` 在可见光作为供体的 A0 乘 $1+h$，另一方向 B0 乘 $1-h$。保留原顺序更新，B0 的供体已含 A0 交换信息，不能把它解释为纯 IR。两组再对无 V 修改的 A11/VIS。只检验共享增益与反向增益，不能由此推论所有 Q/K 注入方式。测 h 的均值、离散度及置零后变化。

### P5　换编码器只做有条件的冻结探测

只有机器**已有**可用的热红外或多光谱权重、输入规范、许可证和训练数据说明时，才按第 7 节加一个冻结候选，固定同样图、分辨率口径和读出预算。可查 [UNIV](https://arxiv.org/abs/2509.15642)、[SpectraDINO](https://arxiv.org/html/2605.02258v2#S4.T8) 等选择依据。先列出模型规模、预训练数据与 M3FD/MSRS 重叠情况。对 [UNIP](https://arxiv.org/html/2502.02257v2#A6.T20) 等可能已见评测图的候选，标明数据重叠，不能作为未见场景泛化证据。不把本轮时间用于获取大权重或全量换骨干重训。缺资源就省略此包。

## 9　评测、统计与决策规则

### 9.1 共同评测协议

用相同原尺寸输入，`eval()`、无梯度、BF16 前向，输出按 `float().clamp(0,1).mul(255).round().to(uint8)` 保存为 RGB PNG。全部评测器读这套 PNG。原始浮点越界统计需在写图前记录。运行一次共同基线 IR、VIS、RGB 算术均值、RGB 逐通道最大值。检查两个单源的有效反向 D 均为 0。始终报告融合模型相对 VIS 与 IR 各自的差值，避免把复制某一源的特长当成新增信息。

| 数据与任务 | 主指标 | 配套检查 |
|---|---|---|
| M3FD 300，检测 | 行人 AP50，101 点插值 | 267 图敏感性，五类 mAP50、mAP50–95，按行人组别报告召回 |
| MSRS 361，分割 | 行人 IoU | 159 图、day/night、汽车 IoU、逐图交并计数 |
| 两套反差 | 反向 D、同向 D、方向跟随率、实际反差 | 源极性、强度、边与窗口分开，反向/同向/零各列样本数 |
| 两套画质与成本 | Qabf、VIF、延迟、峰值显存 | MI、Qy、强边误差、伪纹理、饱和与越界、参数量、训练 GPU·小时 |

**M3FD。** 按 `gate_detection.py` 原样用冻结的 `FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1`，`box_score_thresh=0.001`。按置信度降序、同类一对一匹配。类别映射 People/Car/Bus/Motorcycle/Truck 分别为 COCO 1/3/6/4/8。IoU 0.50 到 0.95 每 0.05 一档。行人 IoU≥0.5 且分数≥0.30 作命中，另报 0.10、0.50。保留未命中计 0 的每人分数及配对命中变化。单列 68 名双反向行人、同向、混合、单侧、无有效侧窗与面积小于 $32^2$ 的小目标。条件子组用全图匹配后的召回，不能只筛 GT 后把其他人当误检。AP 在完整图集上算，含无行人图。

**MSRS。** 用冻结 `LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1` 的官方 transform，按旧代码将 logits 双线性还原至 480×640 后 argmax，预测类按官方类名取。真值 person=2、car=1，忽略 255。IoU 用全组交集总和除并集总和，不能取逐图 IoU 平均。反差用 `report_msrs_grid.regions` 的 8 邻域行人连通域，内部距边界 >2 像素，背景环距 5–15 像素，排除人、255 和标签 0，内部及背景各至少 32 像素。补报允许 0 的敏感性。按 ID 末尾 D/N 分昼夜。此处的掩码区域与 M3FD 框侧窗不合并。

**第二检测器。** 两个主探测器都是 MobileNetV3 系列且面向 RGB 数据。若有缓存，预先指定 `FCOS_ResNet50_FPN_Weights.COCO_V1`，`score_thresh=0.001`，其余保持该模型默认，冻结所有参数。用 `weights=None, weights_backbone=None` 按正确类别数构造并严格装载已有权重，避免联网。复用完全相同的 M3FD RGB PNG、GT、匹配和统计，另存 `predictions-fcos.json`。先测 IR、VIS、mean、max 及三种子 A11/Aref 的 VIS/Lconf 配对，再补 IR/L0 和 6.1。两检测器只比较各自内部的增量。若无缓存标为缺证据，不以同一模型换阈值充数。换主干后仍共享 COCO/RGB 偏好，不能据此断言热红外下游普遍改善。

**方向与画质。** 侧窗按 `gate_windows.per_image` 先图内平均，再对有该类窗口的图等权平均。单列 D>0、D≥5、$|d_F|$、与 IR/VIS 同号和近零率。按 $d_I>0,d_V<0$ 及相反极性、IR 更强/VIS 更强/平局、较弱源幅度 ≥10 或 ≥20 分组。199 个反向窗中 166 个 IR 更强，逆于主流极性的只有 7 个窗，所有小组标出图、人、窗数，罕见组只作描述。保留 `polarity_eval.diagnostics` 的边级计数、平坦背景伪纹理、饱和与越界率。M3FD 的 `edge_mae` 用同一 VIS Sobel 幅值最高 10% 位置。VIF 复用 `compare.vif_score` 的 IEEE 卷积精度。延迟参照 `gate_eval.profile`，以固定前 10 图循环，原尺寸单图、单卡，预热 20 次后计时 100 次并同步 CUDA，分别报前向中位数/P90 与含写盘的全流程时间。记录卡型、并发情况、参数总量、可训练量和峰值显存。

### 9.2 先指定比较，再看结果

令 $Y_{s,a,l}$ 为种子 s、架构 a、目标 l 在一个数据集和一个指标上的终点值，表中均按前项减后项。AP、IoU、召回以百分点（pp）报告差值，同时保存 [0,1] 原值。D 用灰度级，成本用毫秒与 GPU·小时。不要合成单一总分。

| 层级 | 预先指定的比较 | 含义 |
|---|---|---|
| 主比较 | A11 的 VIS−Lconf，分别看 AP50 和行人 IoU | 方向约束相对纯幅度下限的任务收益 |
| 必要参照 | 同一 A11 的 VIS−L0、VIS−IR、IR−Lconf | 是否优于原始训练、是否依赖参考模态 |
| 简单模型 | Aref 复做以上比较，并算 A11/VIS−Aref/VIS | 方向训练能否脱离复杂门控，以及复杂化的附加价值 |
| 交互 | $(VIS-Lconf)_{A11}-(VIS-Lconf)_{Aref}$ | DINO 与 C 门控这一整套架构是否放大监督收益 |
| 解释性 | A00、S0、N0 的同目标差，6.1 的方向、幅度及交互，P1–P5 | 分解前述差异的可能来源。单种子只列候选 |

1. 逐种子计算每个差值，单列 0 和新增的 1、2。主表给三种子配对均值、标准差、最小/最大值，同时给只看新种子的均值。若不齐全，以实际完整配对数和 ID 为准，不能用另一种子或历史论文数值补洞。
2. 按 `gate_stats.bootstrap` 对同一数据集和子集固定排序的图像 ID，用 seed 0 生成 5,000 组有放回的图像权重。原始全 1 行只作点估计。模型、条件和种子共用每次抽样，同图所有人、窗口、边一起进入。AP 每次用 `ap_samples` 重算，IoU 重算交并比，D 按图内均值重算。对**同次抽样内的差值**取 2.5% 和 97.5% 分位。种子均值也须先在同次抽样内平均差值再求区间。分母为零的重采样标 NA 并报告数量。
3. 图像区间只覆盖给定模型下的图像抽样波动。三个种子的跨度另报，不把模型数乘图数当独立样本。若有序列 ID，另按序列整组重采样做敏感性。两个主终点同时报告 97.5% 双侧区间（各取 1.25% 和 98.75% 分位，Bonferroni 控制两个终点）。其他多组结果只做探索，不宣传从 40 组中选出的最高点具有显著优势。测试集之前已参与提出假设，不能把换种子称为全新测试集复现。

### 9.3 报告必须做出的判断

以下是**本次建议的工程取舍标准**，用于决定下一轮投入。无论是否越线，都交连续数值、区间和代价，不能用来提前取消复跑。

- **是否继续方向训练**。若主比较两项三种子均值都为正，至少一项达到 +1.0 pp，新增两个种子在该项都同向，且相对 L0 的主指标均值没有下降超过 0.5 pp，列为优先候选。再看校正区间、第二检测器、去重与昼夜。只有一套 RGB 探测器受益时限定结论。若 VIS 和 IR 都好于 Lconf 且彼此接近，优先考虑有符号约束或优化强度的解释。
- **D 应否更大**。明确区分任务改善伴随 D 上升、固定方向调幅后发生取舍、无论方法为何都应主动增大 D 三种命题。前两者不能推出第三者。若只有白天识别改善、夜间行人召回或纹理明显受损，报告分场景取舍并列出失败样本。
- **是否保留 DINO/C**。若同损失 Aref 与 A11 的两主指标平均差都在 ±0.5 pp 内且 Aref 明显更快，优先交付 Aref 作为后续基线。区间很宽时写“精度差异未定”，不要声称等效。若 A11 明显领先，再用 A00、A10、A01、A1R 拆分。A11 优于 Aref 单独不足以证明预训练语义有效。
- **是否做对齐或换骨干**。按第 7 节的同域能力、跨域差距与第 8 节 matched 对双基线的增益判断。若保留 IR 私有细节后对齐能改善读出及下游，再投入多种子验证。若 IR 域内始终很弱，才优先考虑热红外预训练。若简单模型已足够，停止为融合器增加无下游收益的骨干成本。

## 10　运行记录与交付验收

### 10.1 最低交付结构

路径名称可按仓库习惯调整，但保留一份入口索引。以下 `RUN`、`REP` 使用第 0 节的同一 run_id。先生成可持续更新的部分报告，训练完一个匹配包就汇总一次，不把全部统计留到最后 50 分钟。

~~~text
RUN/
  design.json  manifest.json  jobs.json  commands.jsonl  timing.csv
  inputs/                   核验过的清单、哈希、划分和 sources 引用
  parents/s{seed}/          E2 的协议、断点、G、日志或只读复用指针
  smoke/                    单测、连续与恢复、重载和数值对照
  cells/{id}/train/         训练命令、协议、轨迹、批次指纹、G 和恢复状态
  cells/{id}/m3fd/          fused、flanks、edges、people、检测预测和逐图指标
  cells/{id}/msrs/          fused、regions、segmentation 和逐图指标
  controls/  interventions/  probes/  extensions/
REP/
  README.md  status.md  reproduce.md  environment.json  changes/
  cells.csv  paired.csv  by_seed.csv  subsets.csv  costs.csv
  interventions.csv  representation.csv  failures.csv
  bootstrap/  figures/  examples/  checksums.sha256
~~~

- `manifest.json` 记录基线、实际代码差异摘要、环境、数据和权重哈希、起止 UTC、任务占用上限与实际 GPU UUID。`commands.jsonl` 逐任务记录工作目录、可重放 argv、必要环境变量、输入/输出、退出码、运行时长和重试原因。环境只收集白名单字段，不收集密钥。
- `jobs.json` 每条含 ID、所属包、依赖、种子、架构、目标、token 模式、父 G 哈希、阶段、状态、起止时间、卡、预测剩余时长、产物位置和原因。区分 `pending/running/reused/done/failed/blocked/skipped_budget`。`train,m3fd,msrs,stats` 分别记状态，另列可选 FCOS 与诊断。原子落盘。完成单元须四阶段均为 `done` 或已核验的 `reused`，且无缺图、重复 ID 或未解释的非有限主指标。
- `paired.csv` 至少包含 `dataset,subset,probe,metric,unit,left,right,seed,n_images,n_people,n_regions,estimate,ci_low,ci_high,n_boot,valid_draws`。跨种子行另列 seed IDs、标准差及范围。明确差值符号和缺失分母。每个汇总值都能追到逐图记录和原始预测。
- `changes/` 保存本次源码差异、新增脚本及测试或其可重建快照，区别运行前已有修改。`reproduce.md` 给出实际可执行的环境、生成清单、单项运行、恢复、只评测和只汇总命令。对协议、脚本、输入清单、G 和最终表生成 SHA-256。权重、数据留在运行机，不打入报告，不外传、不推送。

### 10.2 最终报告的阅读顺序

1. 第一屏用一张表回答**做了多少、哪种方向有效、还需不需要 DINO、最大代价和未知是什么**。列出核心完成数 /24、主表完成数 /40、其中复用数、另做的推理与探测包、墙钟、峰值并行卡数、GPU·小时、未完成原因。报告中把旧结果、本轮新增和推测分栏。
2. 给出逐种子的配对效果及区间图、D 与 AP50/IoU 的分数据集散点图、同底图 2×3 的目标/实际反差与下游变化图、表征迁移四格表、质量与推理成本表。图上标明样本数、单位、种子和方向。表优先，预算不足可减少图。
3. 展示至少一组事前按 ID 哈希固定的白天、夜间、双反向和同向样本。另列代表性改善及退化案例，注明按何种差值排序选出。对齐展示 IR、VIS、L0、Lconf、VIS 监督、IR 监督、局部放大和检测/分割结果。不能用精选图估计总体成功率。
4. 末尾逐题给出证据、竞争解释、哪些观察会改变判断及下一步。说明哪些实验值得扩大、哪些可以停止，证据不足时直接说明无法取舍。每项失败记录错误、已做的恢复、是否可复用及影响范围。若硬件或依赖不足，先交可复算的部分结果，不补造数字。
5. **退出前检查**。复核唯一 ID、种子与父子映射、无测试泄漏、bootstrap 对齐、PNG 数量和指标单位。从原始预测独立复算一对主比较。确认没有本轮残留进程、没有越过 T+540 的 GPU 实验计算、没有改写旧结果。T+590 前向交接人返回报告绝对路径、复现入口、实际完成清单与截止时间。
