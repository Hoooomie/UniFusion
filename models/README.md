# 模型代码

| 入口 | 用途 |
|---|---|
| [network_dinov3.py](network_dinov3.py) | 原版 UniFusion、重建分支与空间门控 |
| [network_dinov3_joint.py](network_dinov3_joint.py) | Joint Attention 融合网络 |
| [backbones/](backbones/) | DINOv3 本地加载入口和[上游源码](backbones/dinov3/) |
| [select_network.py](select_network.py) | 按 `netG.net_type` 选择网络 |
| [model_plain.py](model_plain.py) | 基础训练和评测封装 |
| [loss_vif.py](loss_vif.py) | 红外与可见光融合损失。其他任务对应同目录下的 `loss_*.py` |

共享预训练参数放在仓库根目录的 `weights/`。默认骨干文件为 `weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`。如需指定不同文件，设置配置项 `netG.dino_weights`。骨干遵循 [DINOv3 License](backbones/dinov3/LICENSE.md)。

```python
from models.backbones import load_dino_backbone
from utils.paths import DINO_WEIGHTS

encoder = load_dino_backbone(DINO_WEIGHTS["vits16"]).eval()
```

加载器使用仓库内的源码和本地权重。只传 `backbone="vits16"` 而不传权重时，会创建随机初始化的网络。原有 `models.network_dinov3_joint.load_dino_backbone` 入口仍可用。

[checkpoints/](../checkpoints/README.md) 记录完整融合模型的文件名、参数和 SHA-256 校验值。权重文件在本地单独保存。实验中间状态、优化器和逐步权重保留在 `runs/` 下各自的实验目录。

原版 `main_test_unifusion.py` 可通过 `--checkpoint` 指定与配置匹配的 G 权重。未指定时，优先使用配置中的 `path.pretrained_netG`，再查找 `checkpoints/<任务名>/G.pth`，最后兼容 `Model/<任务名>/G.pth`。原版与 Joint 的默认输出统一写到 `runs/unifusion/<任务名>/`。复跑发布的 M3FD 模型请使用[实验脚本](../experiments/vif_m3fd/README.md#评测发布的权重)以匹配网络结构。
