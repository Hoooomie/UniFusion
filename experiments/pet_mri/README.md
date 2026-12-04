# PET–MRI 4:1 基线

使用 [Harvard PET–MRI 数据包](https://github.com/HaoZhang1018/Harvard-Medical-Image-Dataset/blob/488798f7762b91542787f150a7b116b79d9bbb6c/PET-MRI/PET-MRI.zip) 和 [249／20 固定划分](splits/harvard-pet-mri-249-20-seed0.json)。将图像按清单放在 `data/PET-MRI/{train,test}/{MRI,PET}/{id}.png`。环境和 DINOv3 训练初始权重见 [VIF 复现指南](../vif_m3fd/README.md)。

```bash
torchrun --standalone --nproc-per-node=8 experiments/vif_m3fd/compare.py train \
  --task pet-mri --variant original --optimization bilevel --rec-depth 4 \
  --inner-lr 8e-4 --steps 10000 --batch 16 --workers 2 --seed 0 \
  --split-manifest experiments/pet_mri/splits/harvard-pet-mri-249-20-seed0.json \
  --output runs/pet_mri/original-bilevel-r4to1-10000-seed0
```

评测可将上述命令的 `train` 改为 `test`，沿用输出目录。也可用 `--checkpoint` 加载[发布的 G 权重](../../checkpoints/README.md)。使用 `--checkpoint` 时仍需传入 `--task pet-mri --variant original --rec-depth 4` 和同一份划分清单。

[指标汇总](results/original-4to1/summary.json) · [逐图分数](results/original-4to1/metrics.csv) · [损失曲线](results/original-4to1/loss-vs-step.png)
