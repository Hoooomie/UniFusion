# UniFusion 第七轮 · 服务器执行入口

先读[损失函数扫描计划](损失函数扫描计划.md)和[逐种子矩阵](r7_matrix.csv)。本轮基于 [R6 全量结果](../../reports/m3fd/r6/r6-20261217-01/README.md)，第一项实验是 **D2 的两倍 VIS 方向监督与 C3 的局部强度降权同时开启**。先做同种子配对，再看提高系数能带来多少收益。

本轮运行 `r7-20261217-01` 完成了 159 次固定矩阵微调、6 次匹配对照和 6 次 F4 复核。查看[完整分析报告](../../reports/m3fd/r7/r7-20261217-01/README.md)、[审计结果](../../reports/m3fd/r7/r7-20261217-01/audit.json)和[运行说明](../../experiments/vif_m3fd/R7.md)。

## 给服务器 agent 的任务

> 按 docs/R7/损失函数扫描计划.md 实现 R7 独立的训练、评测、配对分析及断点恢复。先核对 R6 归档，复用通过检查的历史单元。用相同输入验证旧损失及其梯度，完成双卡 20 步恢复测试。按 docs/R7/r7_matrix.csv 的 first、main 顺序执行三种子核心实验。先报告联合方案与 D2、C3、等量降权、错位降权的配对差值及交互，再按计划处理扩展和 F4 验证。只使用本地数据与权重，不覆盖历史运行。缺项记录原因，继续能够独立完成的任务。保存实际命令和报告。

## 在仓库根目录预检

```bash
export GIT_LFS_SKIP_SMUDGE=1 HF_HUB_OFFLINE=1
py="$PWD/.venv-unifusion/bin/python"
git status -sb
git rev-parse HEAD
"$py" -B docs/R7/plan.py
"$py" -B docs/R7/plan.py --archive runs/vif_m3fd/r6/r6-20261217-01
"$py" -B docs/R6/preflight.py --parents
```

- [plan.py](plan.py) 仅需 Python 标准库。默认核对矩阵、训练划分、R5 与 R6 协议和 R6 逐种子表。加 `--archive` 会进一步核验 21 个历史 F2 单元的 42 份统计文件，路径可改为实际归档根。只有维护计划时才用 `--write` 重建 CSV。
- 最后一条按默认 R5 路径检查三份 F2 父权重。F4 复核前还须按 [r6_common.py](../../experiments/vif_m3fd/r6_common.py) 的 `init_g` 和 [manifest.json](../../reports/m3fd/r6/r6-20261217-01/manifest.json) 单独核对其父权重。服务器需另查输入图、评测器、GPU 和可用磁盘。
- `reuse` 行指向已完成的 R6 单元，`new_steps=0`。若统计归档缺失，优先从核验过的逐图输出或终点在新目录重算。报告中的种子均值只能复核点估计。没有配对数据时不要推算区间。

## 分批执行

| 阶段 | 新增 F2 微调 | 步数 | 可回答的问题 |
|---|---:|---:|---|
| first | 30 | 60,000 | D2 与 C3 能否叠加、VIS 单独加到 8 的走势、关闭 VIS 后降权是否仍有效 |
| main | 45 | 90,000 | 固定方向强度改变局部降权幅度、检查较高系数下的位置效应 |
| complete | 48 | 96,000 | 补齐 8 × 5 的 F2 主网格 |
| constant | 36 | 72,000 | 固定降低全图强度系数能否达到相似效果 |

优先完成前两阶段，合计 **75 次、150,000 步**。四阶段全跑为 159 次新增微调。追加的匹配对照与 F4 不计入此表。每批完成即输出结果，允许在资源不足时停在完整阶段。矩阵始终只读，运行状态写入 `runs/vif_m3fd/r7/<id>/`，报告写入 `reports/m3fd/r7/<id>/`。
