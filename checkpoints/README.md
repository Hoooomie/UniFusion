# UniFusion 权重清单

本目录记录七份 M3FD 权重和一份 PET–MRI 权重的文件名、参数与校验值。权重文件只保存在本地。下表的七组模型均使用种子 0 训练 10,000 步，并在同一批 300 对 M3FD 官方测试图上评测。
G 文件是可直接评测的 PyTorch 模型状态，包含 DINOv3 骨干。DINOv3 材料适用随仓库提供的 [DINOv3 License](../models/backbones/dinov3/LICENSE.md)。

文件名中的 `m3fd3900` 或 `m3fd3690` 是训练对数，`xattn` 是原版 Cross-Attention，`mot-w8` 是 8×8 窗口化 MoT。
`joint` 表示单优化器联合训练，`bilevel` 表示双层优化，`rec2/rec4` 表示每路重建块数。
`in/out` 标初始学习率，`r4to1` 表示 4:1，`10k/s0/G` 表示 10,000 步、种子 0、最终 G 权重。

| 文件 | MI ↑ | VIF ↑ | Qabf ↑ | Qy ↑ |
|---|---:|---:|---:|---:|
| `m3fd3900-xattn-joint-rec2-lr2e-4-10k-s0-G.pth` | 3.24378 | 0.77283 | 0.59426 | 0.97017 |
| `m3fd3900-mot-w8-joint-rec2-lr2e-4-10k-s0-G.pth` | 3.36939 | 0.80950 | 0.61937 | 0.97726 |
| `m3fd3690-xattn-bilevel-rec4-in3e-4-out2e-4-r1p5to1-10k-s0-G.pth` | 3.49445 | 0.83504 | 0.62580 | 0.98090 |
| `m3fd3690-xattn-bilevel-rec4-in4e-4-out2e-4-r2to1-10k-s0-G.pth` | 3.31512 | 0.84264 | 0.62732 | 0.97559 |
| `m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth` | 3.81014 | 0.92254 | 0.63335 | 0.97589 |
| `m3fd3690-mot-w8-bilevel-rec4-in4e-4-out2e-4-r2to1-10k-s0-G.pth` | 3.38019 | 0.82011 | 0.62336 | 0.97853 |
| `m3fd3690-mot-w8-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth` | 3.52821 | 0.88506 | 0.62671 | 0.97057 |

## 本地校验

将已有的 G 权重按清单中的文件名放到 `checkpoints/`。从仓库根目录运行以下命令可校验全部八个文件。当前分支只跟踪本说明、训练清单和 SHA-256 校验值。历史版本中的 Git LFS 指针仍保留在原提交中。

```bash
(cd checkpoints && sha256sum -c SHA256SUMS)
```

[完整训练参数及指标](manifest.json) · [SHA-256 校验和](SHA256SUMS) · [训练与评测命令](../experiments/vif_m3fd/README.md)

## PET–MRI

`petmri249-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth` 是原版 Cross-Attention 的 PET–MRI 最终 G 权重。训练用 249 对，测试用 20 对，内外层初值为 8e-4 和 2e-4。详见[训练与评测说明](../experiments/pet_mri/README.md)。
