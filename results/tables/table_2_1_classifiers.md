# Table 2.1: Milestone 2 Step 1 Classifiers from Scratch vs. Milestone 1 Baselines (100% Labels)

| Classifier | Winning Run ID | Params | Scaling | VAL Acc (%) | VAL Macro-F1 (%) | TEST Acc (%) | TEST Macro-F1 (%) | Train Time (s) | Peak VRAM (MB) | Device | Notes |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| M2 Step 1: SmallResNet (Residual CNN) | `m2_s1_resnet_lr3e-3_wd2e-2_d0.2` | 2,797,610 | TRAIN norm_stats.json (z-score) | 90.23 | 90.14 | 90.00 | 89.97 | 671.0 | 1873.8 | Tesla T4 | M2 Step 1 WINNER (by VAL Macro-F1; handed off to Steps 2 & 5) |
| M2 Step 1: SmallMobileNetV2 (Efficient MBConv) | `m2_s1_mobilenet_lr3e-3_wd1e-2_d0.2` | 900,298 | TRAIN norm_stats.json (z-score) | 89.45 | 89.32 | 88.80 | 88.73 | 424.7 | 2833.9 | Tesla T4 | M2 Step 1 scratch family best (VAL selection) |
| M2 Step 1: SmallViT (8x8 Patch ViT) | `m2_s1_vit_lr5e-4_wd5e-2_d0.1` | 2,721,226 | TRAIN norm_stats.json (z-score) | 77.27 | 77.09 | 78.80 | 78.30 | 282.6 | 912.0 | Tesla T4 | M2 Step 1 scratch family best (VAL selection) |
| M1 Ref: Fine-Tuned AE Encoder (C2) | `c2_ft_100_lr1e-3_m1.0_wd1e-4` | 1,215,818 | [0, 1] | 76.17 | 75.77 | 77.40 | 76.68 | 201.9 | 208.2 | Quadro T1000 | M1 pre-trained AE encoder fine-tuned (100% labels) |
| M1 Ref: Supervised Baseline CNN (C3) | `c3_sup_100_lr3e-4_wd1e-2` | 1,215,818 | [0, 1] | 75.08 | 74.88 | 77.80 | 77.31 | 235.7 | 129.7 | M1 GPU | M1 3-conv ConvEncoder trained from scratch (100% labels) |
| M1 Ref: Pretrained ResNet-18 (C4) | `c4_resnet18_100_224_lr1e-4_wd1e-2` | 11,181,642 | ImageNet norm (224x224) | N/A (leaked) | N/A (leaked) | 96.60 | 96.61 | 267.1 | 1716.0 | M1 GPU | ImageNet-1k pretrained; VAL leaked — compare TEST only |

- All 3 Milestone 2 Step 1 classifiers initialized from random weights (zero pretrained weights), trained on 64×64 RGB images normalized with TRAIN-only `configs/norm_stats.json` (`normalize=True`), M1 augmentations (`RandomCrop(64, pad=4, reflect)` + `RandomHorizontalFlip(0.5)`), `batch_size=128`, `max_steps=3000`, `patience=5` on `VAL Macro-F1`, `<=4` trials per family.
- Hardware note: Mixed hardware across trials (Quadro T1000, Tesla T4); wall-clock times reflect each run's logged GPU.
- Winner selected strictly on `VAL Macro-F1`; each family's best checkpoint was evaluated **once** on `TEST`. M1 Pretrained ResNet-18 (`C4`) is compared on `TEST` only due to ImageNet-1k VAL overlap.
