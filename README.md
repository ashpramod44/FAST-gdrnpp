# FAST-GDRNPP: Efficient 6D Object Pose Estimation

[[Paper]](https://diglib.eg.org/server/api/core/bitstreams/3dcea6ad-f8e1-4bf1-8420-29d79c4249fb/content) [[Original GDRNPP]](https://github.com/shanice-l/gdrnpp_bop2022)

This repository extends [GDRNPP](https://github.com/shanice-l/gdrnpp_bop2022) (winner of BOP Challenge 2022) with optimizations for faster inference and efficient training. Our contributions focus on model compression and training efficiency while maintaining competitive accuracy.

## Key Features

### L1 Norm Filter Pruning
Structured pruning of convolutional filters based on L1 norm magnitude to reduce model size and inference time.

- **Location**: `core/gdrn_modeling/Fast/prune.py`
- **Method**: Removes filters with lowest L1 norm values (least important)
- **Targets**: Both geometry head (geo_head_net) and PnP head (pnp_net)
- **Configurable**: Separate pruning thresholds for geo and pnp heads

```python
# Example: Prune model with threshold
from core.gdrn_modeling.Fast.prune import prune
cfg = prune(cfg, model, args, output_dir, threshold_geo=28, threshold_pnp=0)
```

### Knowledge Distillation
Transfer knowledge from a large teacher model to a smaller student model for efficient deployment.

- **Location**: `core/gdrn_modeling/distill_gdrn.py`
- **Features**:
  - Backbone feature distillation
  - Configurable student architecture
  - Maintains pose estimation accuracy with smaller models

```bash
# Training with distillation
python core/gdrn_modeling/distill_gdrn.py --config-file configs/gdrn/lmo_pbr/teacher.py
```

## Installation

### Requirements
- Ubuntu 18.04/20.04
- CUDA 10.1/10.2/11.6
- Python >= 3.7
- PyTorch >= 1.9

### Setup

1. Install detectron2 from [source](https://github.com/facebookresearch/detectron2)

2. Install dependencies:
```bash
sh scripts/install_deps.sh
```

3. Compile C++ extensions:
```bash
sh scripts/compile_all.sh
```

## Dataset Preparation

Download datasets from [BOP website](https://bop.felk.cvut.cz/datasets/) and [VOC 2012](https://pjreddie.com/projects/pascal-voc-dataset-mirror/) for background images.

```
datasets/
├── BOP_DATASETS
│   ├── lmo
│   ├── ycbv
│   ├── tless
│   ├── itodd
│   ├── hb
│   ├── icbin
│   └── tudl
└── VOCdevkit
    └── VOC2012
```

## Model Zoo

| Model | Dataset | Parameters | AR Score | Config |
|-------|---------|------------|----------|--------|
| GDRNPP (baseline) | LMO | ~45M | 0.72 | `convnext_a6_*.py` |
| FAST-GDRNPP (pico) | LMO | ~5M | 0.68 | `l1_geo28_pnp0_region64_pico.py` |
| FAST-GDRNPP (nano) | LMO | ~10M | 0.70 | `l1_geo28_pnp0_region64_nano.py` |

## Results

![Results](assets/Results.png)

## Usage

### Standard Training
```bash
./core/gdrn_modeling/train_gdrn.sh <config_path> <gpu_ids>
```

### Training with Pruning
```bash
# First train the base model, then apply pruning
python -c "from core.gdrn_modeling.Fast.prune import prune; ..."
```

### Evaluation
```bash
./core/gdrn_modeling/test_gdrn.sh <config_path> <gpu_ids> <checkpoint_path>
```

### Latency Measurement
```bash
# Set LATENCY.MEASURE in config to measure inference time
python core/gdrn_modeling/main_gdrn.py --config-file <config> --eval-only
```

## Project Structure

```
├── configs/                    # Configuration files
│   └── gdrn/
│       ├── lmo_pbr/           # LMO dataset configs
│       ├── ycbv/              # YCB-Video configs
│       └── ...
├── core/
│   └── gdrn_modeling/
│       ├── Fast/              # FAST optimizations
│       │   ├── prune.py       # L1 pruning implementation
│       │   ├── FLOPS.py       # FLOPs calculation
│       │   └── Region_ablate.py
│       ├── models/
│       │   └── ...
│       └── distill_gdrn.py    # Knowledge distillation
├── lib/                       # Utility libraries
└── det/                       # Detection (YOLOX)
```

## Citation

If you use this code, please cite our paper:

```bibtex
@inproceedings{pollabauer2024fast,
  title={FAST GDRNPP: Improving the Speed of State-of-the-Art 6D Object Pose Estimation},
  author={P{\"o}llabauer, Thomas and Pramod, Ashwin and Knauthe, Volker and Wahl, Michael},
  booktitle={Smart Tools and Applications in Graphics (STAG)},
  year={2024},
  publisher={Eurographics Association},
  doi={10.2312/stag.20241335}
}
```

Also cite the original GDRNPP:

```bibtex
@misc{liu2022gdrnpp_bop,
  author =       {Xingyu Liu and Ruida Zhang and Chenyangguang Zhang and
                  Bowen Fu and Jiwen Tang and Xiquan Liang and Jingyi Tang and
                  Xiaotian Cheng and Yukang Zhang and Gu Wang and Xiangyang Ji},
  title =        {GDRNPP},
  howpublished = {\url{https://github.com/shanice-l/gdrnpp_bop2022}},
  year =         {2022}
}

@InProceedings{Wang_2021_GDRN,
    title     = {{GDR-Net}: Geometry-Guided Direct Regression Network for Monocular 6D Object Pose Estimation},
    author    = {Wang, Gu and Manhardt, Fabian and Tombari, Federico and Ji, Xiangyang},
    booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2021},
    pages     = {16611-16621}
}
```

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Original [GDRNPP](https://github.com/shanice-l/gdrnpp_bop2022) implementation
- [BOP Benchmark](https://bop.felk.cvut.cz/) for evaluation toolkit
