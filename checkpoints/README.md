# UniFusion 已训练权重

这里发布本分支七组已完成 10,000 步、种子 0 的完整 G 权重。所有指标都在同一批 300 对 M3FD 官方测试图上计算。
G 文件是可直接评测的 PyTorch 模型状态，包含 DINOv3 骨干。DINOv3 材料适用随仓库提供的 [DINOv3 License](../dinov3/LICENSE.md)。

文件名中的 `m3fd3900` 或 `m3fd3690` 是训练对数，`xattn` 是原版 Cross-Attention，`mot-w8` 是 8×8 窗口化 MoT。
`joint` 表示单优化器联合训练，`bilevel` 表示双层优化，`rec2/rec4` 表示每路重建块数。
`in/out` 标初始学习率，`r4to1` 表示 4:1，`10k/s0/G` 表示 10,000 步、种子 0、最终 G 权重。

| 文件 | MI ↑ | VIF ↑ | Qabf ↑ | Qy ↑ |
|---|---:|---:|---:|---:|
| [m3fd3900-xattn-joint-rec2-lr2e-4-10k-s0-G.pth](m3fd3900-xattn-joint-rec2-lr2e-4-10k-s0-G.pth) | 3.24378 | 0.77283 | 0.59426 | 0.97017 |
| [m3fd3900-mot-w8-joint-rec2-lr2e-4-10k-s0-G.pth](m3fd3900-mot-w8-joint-rec2-lr2e-4-10k-s0-G.pth) | 3.36939 | 0.80950 | 0.61937 | 0.97726 |
| [m3fd3690-xattn-bilevel-rec4-in3e-4-out2e-4-r1p5to1-10k-s0-G.pth](m3fd3690-xattn-bilevel-rec4-in3e-4-out2e-4-r1p5to1-10k-s0-G.pth) | 3.49445 | 0.83504 | 0.62580 | 0.98090 |
| [m3fd3690-xattn-bilevel-rec4-in4e-4-out2e-4-r2to1-10k-s0-G.pth](m3fd3690-xattn-bilevel-rec4-in4e-4-out2e-4-r2to1-10k-s0-G.pth) | 3.31512 | 0.84264 | 0.62732 | 0.97559 |
| [m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth](m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth) | 3.81014 | 0.92254 | 0.63335 | 0.97589 |
| [m3fd3690-mot-w8-bilevel-rec4-in4e-4-out2e-4-r2to1-10k-s0-G.pth](m3fd3690-mot-w8-bilevel-rec4-in4e-4-out2e-4-r2to1-10k-s0-G.pth) | 3.38019 | 0.82011 | 0.62336 | 0.97853 |
| [m3fd3690-mot-w8-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth](m3fd3690-mot-w8-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth) | 3.52821 | 0.88506 | 0.62671 | 0.97057 |

这些文件使用 Git LFS。安装 Git LFS 后，可以只拉取所需的一份权重。

```bash
git lfs install
git lfs pull --include="checkpoints/m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth"
```

[完整训练参数及指标](manifest.json) · [SHA-256 校验和](SHA256SUMS) · [训练与评测命令](../experiments/vif_m3fd/README.md)

## PET–MRI

[petmri249-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth](petmri249-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth) 是原版 Cross-Attention 的 PET–MRI 最终 G 权重。训练用 249 对，测试用 20 对，内外层初值为 8e-4 和 2e-4。详见[训练与评测说明](../experiments/pet_mri/README.md)。
