
# UniFusion

This is the official Pytorch implementation of ["UniFusion: A Unified Image Fusion Framework with Robust Representation and Source-Aware Preservation"](http://arxiv.org/abs/2603.14214), which has been accepted by **The IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026 highlight)**!
## Repository guide

| Directory | Contents |
|---|---|
| [models/](models/README.md) | UniFusion networks, losses and the [DINOv3 backbone](models/backbones/dinov3/) |
| [data/](data/README.md) | Local datasets, archives and Python data loaders |
| [options/](options/) | Training and evaluation configurations |
| [experiments/](experiments/) | Reproduction scripts, splits and tests |
| [docs/](docs/README.md) | [Round 7 loss sweep](docs/R7/README.md), [Round 6 results](reports/m3fd/r6/r6-20261217-01/README.md), research notes and slides |
| [reports/](reports/) | [Round 3 results](reports/m3fd/r3/r3-20261216-01/README.md), [four-dataset comparison](reports/m3fd/r4/r4-20261216-01/README.md) and [VIS supervision and fusion ablations](reports/m3fd/r5/r5-20261216-01/README.md) |
| [checkpoints/](checkpoints/README.md) | Checkpoint manifest and SHA-256 checksums (weights stay local) |

Shared pretrained weights belong in `weights/`. Local experiment outputs live in `runs/`.
Run `python -m data` from the repository root to list local assets and check paired image IDs.

## Abstract
Image fusion aims to integrate complementary information from multiple source images to produce a more informative and visually consistent representation, benefiting both human perception and downstream vision tasks. Despite recent progress, most existing fusion methods are designed for specific tasks (i.e., multi-modal, multi-exposure, or multi-focus fusion) and struggle to effectively preserve source information during the fusion process. This limitation primarily arises from task-specific architectures and the degradation of source information caused by deep-layer propagation. To overcome these issues, we propose \textbf{UniFusion}, a unified image fusion framework designed to achieve cross-task generalization. First, leveraging DINOv3 for modality-consistent feature extraction, UniFusion establishes a shared semantic space for diverse inputs. Second, to preserve the understanding of each source image, we introduce a reconstruction-alignment loss to maintain consistency between fused outputs and inputs. Finally, we employ a bilevel optimization strategy to decouple and jointly optimize reconstruction and fusion objectives, effectively balancing their coupling relationship and ensuring smooth convergence. Extensive experiments across multiple fusion tasks demonstrate UniFusion’s superior visual quality, generalization ability, and adaptability to real-world scenarios.
<img src="img/first.png" alt="The motication of the proposed UniFusion." style="zoom:80%;" />

## Framework
![The framework of the proposed UniFusion for multi-modal image fusion.](img/network.png)
The framework of the proposed SwinFusion for multi-modal image fusion and digital photography image fusion.

## Experiment

For this fork's M3FD experiments, see the [reproduction guide](experiments/vif_m3fd/README.md)
and the [checkpoint inventory](checkpoints/README.md). The [RoadScene benchmark](reports/roadscene/README.md)
reports cross-dataset IVIF results for nine checkpoints on 221 image pairs.
The [experiment materials index](reports/m3fd/README.md) links to the report, slides, plots, and evaluation data.

### Data and pretrained weights

Follow the [data layout](data/README.md) for M3FD and other tasks.
The [original download](https://pan.baidu.com/s/1N9VWfRL4ysWR6y46zAYESw?pwd=tnf6) includes the training data and the ViT-S/16 weights.
Place the backbone weights at `weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`.
Use distinct train and test folders, for example `data/M3FD/train/{ir,vi}` and `data/M3FD/test/{ir,vi}`.

The standard entry points write to `runs/unifusion/<task>/`. For the released M3FD checkpoints, use the [matching evaluation command](experiments/vif_m3fd/README.md#评测发布的权重).

### To Train
    python main_train_unifusion.py --opt options/train_unifusion_vif.json

### To Test
    python main_test_unifusion.py --opt options/train_unifusion_vif.json --checkpoint /path/to/G.pth

### Visual Comparison
![Qualitative comparison of UniFusion with several state-of-the-art methods on visible and infrared image fusion](img/visual.png)
Visual comparison of infrared and visual image fusion results with SOTA methods on M3
FD (top) and T&R (bottom) datasets.

## Recommended Environment
 - [x] cuda 12.8
 - [x] torch 2.9.0
 - [x] torchvision 0.24.0
 - [x] tensorboard  2.20.0
 - [x] numpy 2.1.3

## Citation
```tex
@article{li2026unifusion,
  title={UniFusion: A Unified Image Fusion Framework with Robust Representation and Source-Aware Preservation}, 
  author={Li, Xingyuan and Du, Songcheng and Zou, Yang and Xu Haoyuan and Jiang Zhiying and Liu Jinyuan},
  journal={arXiv preprint arXiv:2603.14214}, 
  year={2026},
 }
```
## Acknowledgement
The codes are heavily based on [SwinFusion](https://github.com/Linfeng-Tang/SwinFusion). Please also follow their licenses. Thanks for their awesome works.
