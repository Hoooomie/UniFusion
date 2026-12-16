# UniFusion 第三轮实验

本轮以 `第三轮实验计划_6xH100_10h.md` 中的 r3.1 协议为准。时间预算仅用于进度评估。所有 40 组微调从对应种子的 E2 独立启动，复用 seed 0 的 E2。P1–P4 另含七组微调和两组投影训练。没有合规本地候选时跳过 P5。

## 使用

在仓库根目录运行。每次独立实验使用新的编号。以下命令依赖同机数据与权重。

```bash
export TMPDIR=/tmp PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TORCH_HOME="$PWD/.experiment-tmp/torch"
unset LD_LIBRARY_PATH
py="$PWD/.venv-unifusion/bin/python"
exp=experiments/vif_m3fd
id="r3-$(date -u +%Y%m%dT%H%M%SZ)"
run="runs/vif_m3fd/r3/$id"
rep="reports/m3fd/r3/$id"
CUDA_VISIBLE_DEVICES='' "$py" -B -m pytest -q -p no:cacheprovider "$exp"
CUDA_VISIBLE_DEVICES='' "$py" -B "$exp/run_r3.py" init --run "$run" --fetch-fcos
"$py" -B "$exp/run_r3.py" plan --run "$run"
"$py" -Bu "$exp/run_r3.py" run --run "$run" --max-gpus 6
```

`--fetch-fcos` 仅允许从 TorchVision 指定的 PyTorch 官方地址获取 FCOS COCO_V1，校验完整 SHA-256。去掉该选项可离线运行，已有权重放在该运行目录的 inputs 下。所有训练与评测 worker 使用冻结的源码压缩包，在本机临时目录重建代码并只读引用数据和旧权重。队列同时尊重上游可见卡和设备空闲条件。调度器独占队列锁，训练与单卡评测使用旧套件共享互斥锁。

## 恢复、评测和报告

沿用上面的环境和运行编号。停止的队列可接续。单项训练会自动解析前置依赖和测试。仅评测要求最终模型、协议和侧录元数据齐全。报告可在运行中重建。运行记录中的临时源码路径可从 code/r3.zip 恢复。

```bash
"$py" -Bu "$exp/run_r3.py" resume --run "$run"
"$py" -Bu "$exp/run_r3.py" resume --run "$run" --only s0__A11__VIS__native
"$py" -Bu "$exp/run_r3.py" eval --run "$run" --only s0__A11__VIS__native
CUDA_VISIBLE_DEVICES='' "$py" -B "$exp/r3_audit.py" "$run" "$rep"
CUDA_VISIBLE_DEVICES='' "$py" -B "$exp/r3_fcos_audit.py" "$run" "$rep"
CUDA_VISIBLE_DEVICES='' "$py" -B "$exp/run_r3.py" report --run "$run"
```

对已经验收的任务，恢复与评测命令会跳过。独立重训请使用新的编号。不要对已有套件执行数据准备或覆盖历史结果。

## 证据和口径

- 以 jobs.json、commands.jsonl、timing.csv 和各模型目录中的 protocol.json、步数、权重摘要与预测为准。训练固定 2,000 步，500 步仅用于轨迹核查。父模型 10,000 步。独立 G 的伴随 JSON 校验种子、架构、方向、额外分支和归一化配置。
- M3FD 和 MSRS 的原图尺寸与 RGB 顺序保持一致。Faster R-CNN 与 FCOS 分开计算 AP。MSRS 的 IoU 汇总逐图交并计数。主表增量为前项减后项，AP、召回与 IoU 增量以百分点表示。反差以 8 位灰度级表示。
- 同底图干预重用一次未量化前向。F0 的命中率与误差以 V-mean 为参考。旧 Sign 控制另列。MSRS 开发集与测试图的像素哈希已分开。行人窗口和分割标注只在统计与独立探测中使用。
- 表征探测在 CPU 上以 BF16 前向和 FP32 读出执行。固定每图至多 128 个坐标，错图候选需同尺寸、不同编号分块且编号间距超过 5。邻近帧可能跨分块，MSRS159 和 M3FD267 仅用于敏感性分析。空间检索的轮廓块含部分行人像素，M3FD 用矩形框近似。消融表征的线性头只在开发拟合组训练。
- 所有图像重采样按固定 ID 共享 5,000 行权重，原始全 1 行只做点估计。主比较使用 Bonferroni 校正的 97.5% 双侧区间。所有其他区间是探索性证据。跨种子行记录实际种子集合和完整配对数。

## 本次运行

读取既有任务时，沿用上面的环境，将编号设为 `r3-20261216-01`，并重新赋值 run 和 rep。当前运行从已有清单启动，父模型预排队切换至完整版队列时没有训练任务在运行。本轮起初在本机 0–7 号空闲卡中最多并用六张，后按用户要求放宽至八张。进程位于本机 tmux 的独立服务器 unifusion-r3。

```bash
id=r3-20261216-01
run="runs/vif_m3fd/r3/$id"
rep="reports/m3fd/r3/$id"
cat "$rep/status.md"
tmux -L unifusion-r3 list-sessions
tail -n 20 "$run/queue.log"
```

未设置强制截止时间。多次调度时由同一任务目录恢复。初次提前启动的 CPU 表征任务可用以下命令在独立新目录中复算。

```bash
for mode in native random imagenet; do
  for kind in semantic spatial; do
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$py" -Bu "$exp/r3_probe.py" "$run" "$kind" "$mode"
  done
done
```

## 独立 CPU 核查

将下列命令用于已初始化的独立目录。控制组按原尺寸生成相同的 RGB 输入。CPU 复核与正式 GPU 结果分目录保存，控制组只复核任务指标与反向窗口 D。历史复核需保留上一轮的归档目录。

```bash
for input in IR VIS mean max; do
  for dataset in msrs m3fd; do
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      "$py" -Bu "$exp/r3_controls_cpu.py" "$run" "$input" "$dataset"
  done
done
CUDA_VISIBLE_DEVICES='' "$py" -Bu "$exp/run_r3.py" report --run "$run"
```

`bootstrap/draws.json` 记录按子集排列的字符串 ID 和重采样矩阵摘要。核对时调用 `gate_stats.bootstrap(ids)`，按小端 float32 行序计算 SHA-256。第 0 行为点估计，另外 5,000 行用于区间。配对值仅比较同一子集的同次抽样。

本轮队列按阶段冻结训练和评测代码。请按 `commands.jsonl` 中每个作业的 `code` 字段，与 `changes/source*.zip` 的 SHA-256 对照选择快照。独立复核和报告生成器使用 `changes/` 中同名脚本的后续版本。若从快照重建，在独立副本中将这些脚本放入 `experiments/vif_m3fd/` 后运行。历史配对值由 `r3_audit.py` 与 `r3_fcos_audit.py` 复算，CPU 控制组不改变主表的完成状态。

CPU 的 Gloo 双进程验证使用 FP32，并在独立临时目录复核中断恢复、批次一致性、学习率和权重重载。正式准入还需通过 NCCL 及 BF16 验收。重放时使用新的输出目录，避免与旧状态混合。

```bash
cpu_out="$(mktemp -d)"
export PYTHONPATH="$PWD/$exp:$PWD"
CUDA_VISIBLE_DEVICES='' "$py" -Bu -m torch.distributed.run --standalone --nproc-per-node=2 \
  "$exp/r3_worker.py" gradient "$cpu_out/gloo" cpu
for spec in "A11 VIS" "Aref IR"; do
  read -r arch objective <<< "$spec"
  for phase in stop resume straight; do
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      "$py" -Bu -m torch.distributed.run --standalone --nproc-per-node=2 \
      "$rep/changes/cpu_pipeline.py" "$cpu_out/$arch" "$arch" "$objective" "$phase"
  done
done
CUDA_VISIBLE_DEVICES='' "$py" -Bu "$exp/r3_control_pairs.py" "$run" "$rep"
CUDA_VISIBLE_DEVICES='' "$py" -Bu "$exp/run_r3.py" report --run "$run"
```

### 本次复核记录

- 空闲观察期为 45 秒。第一版在 6 号卡空闲时启动，随后同卡出现另一任务。为让出该卡，已停止本轮进程，保留 `smoke/initial-m3fd`，不计入正式结果。两版源码分别对应 `changes/source-first.zip` 和 `changes/source-core.zip`。
- 第一版在设备上除以 255。恢复旧版 RGB 解码并在 CPU 做 FP32 归一化后，逐图核查了 300 对 M3FD 和 361 对 MSRS 的 CPU 输入。三张初始 PNG 存在至多 1 级的差异，须以完整的同权重 GPU 回归判定是否消除。
- 三组语义探测的原始任务先于源码格式整理。用冻结的第一版脚本复跑后，三组的混淆矩阵、覆盖率与统计表逐字节一致。对应摘要保存在 `smoke/frozen-replay/identical.sha256`。
- `commands.jsonl` 中独立 CPU 任务按完成文件补录了重放参数，未捕获的退出码记为 null。双卡训练及调度器直接启动的评测任务由队列实时记录。

本机已把两组 CPU 验收模型和轨迹放在 `$run/smoke/gloo/{A11,Aref}`。核验脚本还会检查 2,644 张控制图哈希和冻结重放文件，以下命令可在本轮已有目录复核。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/$exp:$PWD" "$py" -B "$rep/changes/validate_cpu.py" "$run" "$rep"
CUDA_VISIBLE_DEVICES='' "$py" -B "$exp/run_r3.py" report --run "$run"
(cd "$rep" && sha256sum -c checksums.sha256)
```

### 核心评测恢复记录

种子 1 和 2 的 E2 会写入 parent.log 和每个 rank 的独立批次指纹。原验证器尝试读取旧版 train.log，导致 32 个评测任务失败。修正后重新核对全部核心模型的父权重哈希，并对照两个 rank 在第 1、20、200、2000 步的批次。核心 24 组训练保留，未重训。核对明细位于运行目录的 `smoke/core-fingerprints.csv`，原始状态保留在 `smoke/before-parent-fix/`。

`changes/source-core.zip` 保存核心训练时的快照，`changes/source-serial.zip` 保存恢复评测所用快照。实际作业使用的快照哈希见 `commands.jsonl`。

### 并行调度

```bash
"$py" -Bu "$exp/run_r3.py" resume --run "$run" --max-gpus 8 --eval-per-gpu 2 --pipeline-extensions
```

- `--eval-per-gpu 2` 为完整队列增加一次独立的吞吐量核查。使用同一张卡和同一组输入，将种子 0 的 A11 VIS、Lconf 各跑 M3FD 前 40 图。先串行、再并行。图像生成和画质检查包含写盘和从 PNG 读取，另计含进程启动、模型加载和独占测速的总时间。此测试不含检测、分割和统计。两种时间都下降且 80 张 PNG、画质表、诊断表逐字节一致时，才开启共卡评测。
- 稳定空闲的设备一次准入一组任务，每组最多两个独立评测，显存按 CUDA 进程分配。已有外部进程的卡不准入。每卡两项评测独立加载，互斥完成各自的延迟测试后才进入图像生成。设备各自最多驻留两个评测，同一时刻使用的物理卡总数不超过本次的 `--max-gpus` 上限。双卡训练、双卡冒烟和单卡适配器训练均独占设备，失败重试退回独占评测。
- 新设备保持 45 秒空闲观察。对刚由本轮任务释放的卡，连续两次空闲采样且间隔至少 2 秒，发起下一个任务时再核对一次。实际 GPU 小时按设备的占用时间累计，共卡时由活跃任务平分。任务的墙钟时间各自保留。预测卡时使用单任务时长作保守估计。
- `--pipeline-extensions` 允许在核心 24 组验收后，按优先级用空余资源提前做扩展冒烟。P1 正式训练等主表 40 组验收，P2 至 P4 依次等上一包的训练完成，可与上一包的评测重叠。P2 仍需先训练和冻结对应适配器。所有训练预算、数据划分和评测输入保持不变。
- 如需暂停新的共卡安排，可创建运行目录下的 `single-eval` 空文件。已在执行的评测继续完成，删除该文件后恢复使用核查结果。每个评测的 `profile_group` 标记及卡 UUID 见 `timing.csv` 和 `commands.jsonl`。

本轮在核心 24 组的训练、双数据集评测和统计全部结束后切换调度器。切换前的作业快照为 `changes/source-serial.zip`，切换后、放宽设备限制前的版本为 `changes/source-parallel6.zip`。运行目录中 `smoke/scheduler-upgrade/` 保留切换时的任务状态、进度、日志和计时。


### 使用八张空闲卡

上面的并行恢复命令适用于本轮扩容。新运行默认使用最多六张卡，`--max-gpus` 可指定 1 至 8。恢复时若省略该选项，则使用该运行目录 `manifest.json` 的 `max_gpus`。每次修改会记入 `gpu_limit_changes`。可见设备范围、空闲检查、互斥锁和每组双卡训练的全局批量保持不变。八张卡都空闲且任务就绪时，最多可同时训练四组。评测与训练混排时按实际可用卡数调度。

2026-12-16 03:26 UTC，主队列在所有运行中作业结束后将上限从六张调至八张。03:27 UTC 已在八张卡上同时执行三组双卡验证和四项评测。切换前的作业记录保存在 `smoke/scale-eight/at-switch/`。切换后调度器和测试代码见 `changes/source.zip`。所有已完成的实验沿用原始快照及权重，任务使用的快照哈希见 `commands.jsonl`。
