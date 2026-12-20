# Table 2.1-Trials: Milestone 2 Step 1 Complete Trial Log (<= 4 Trials per Family, 100% Labels)

| Run ID | Arch | LR | WD | Drop | Params | Best Step | VAL F1 (%) | VAL Acc (%) | TEST F1 (%) | TEST Acc (%) | Time (s) | Peak VRAM (MB) | Device | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `m2_s1_mobilenet_lr1e-3_wd1e-2_d0.2` | small_mobilenetv2 | 0.001 | 0.01 | 0.2 | 900,298 | 2600/3000 | 86.95 | 87.11 | - | - | 422.9 | 2833.9 | Tesla T4 | - |
| `m2_s1_mobilenet_lr1e-3_wd1e-4_d0.1` | small_mobilenetv2 | 0.001 | 0.0001 | 0.1 | 900,298 | 1500/2000 | 84.69 | 84.84 | - | - | 282.1 | 2833.9 | Tesla T4 | - |
| `m2_s1_mobilenet_lr3e-3_wd1e-2_d0.2` | small_mobilenetv2 | 0.003 | 0.01 | 0.2 | 900,298 | 2900/3000 | 89.32 | 89.45 | 88.73 | 88.8 | 424.7 | 2833.9 | Tesla T4 | family_best |
| `m2_s1_mobilenet_lr3e-3_wd1e-4_d0.1` | small_mobilenetv2 | 0.003 | 0.0001 | 0.1 | 900,298 | 2900/3000 | 87.76 | 87.89 | - | - | 422.8 | 2833.9 | Tesla T4 | - |
| `m2_s1_resnet_lr1e-3_wd1e-2_d0.1` | small_resnet | 0.001 | 0.01 | 0.1 | 2,797,610 | 2800/3000 | 89.26 | 89.38 | - | - | 972.2 | 1312.7 | Quadro T1000 | - |
| `m2_s1_resnet_lr1e-3_wd1e-4_d0.0` | small_resnet | 0.001 | 0.0001 | 0.0 | 2,797,610 | 2600/3000 | 88.69 | 88.83 | - | - | 1004.6 | 1312.7 | Quadro T1000 | - |
| `m2_s1_resnet_lr3e-3_wd1e-2_d0.1` | small_resnet | 0.003 | 0.01 | 0.1 | 2,797,610 | 2900/3000 | 89.56 | 89.69 | - | - | 979.9 | 1312.7 | Quadro T1000 | - |
| `m2_s1_resnet_lr3e-3_wd2e-2_d0.2` | small_resnet | 0.003 | 0.02 | 0.2 | 2,797,610 | 2900/3000 | 90.14 | 90.23 | 89.97 | 90.0 | 671.0 | 1873.8 | Tesla T4 | winner |
| `m2_s1_vit_lr1e-3_wd5e-2_d0.1` | small_vit | 0.001 | 0.05 | 0.1 | 2,721,226 | 2900/3000 | 75.63 | 75.94 | - | - | 283.2 | 912.0 | Tesla T4 | - |
| `m2_s1_vit_lr1e-3_wd5e-2_d0.2` | small_vit | 0.001 | 0.05 | 0.2 | 2,721,226 | 2700/3000 | 74.06 | 74.22 | - | - | 283.2 | 912.0 | Tesla T4 | - |
| `m2_s1_vit_lr3e-4_wd1e-2_d0.1` | small_vit | 0.0003 | 0.01 | 0.1 | 2,721,226 | 2200/2700 | 76.07 | 76.33 | - | - | 260.1 | 912.0 | Tesla T4 | - |
| `m2_s1_vit_lr5e-4_wd5e-2_d0.1` | small_vit | 0.0005 | 0.05 | 0.1 | 2,721,226 | 2900/3000 | 77.09 | 77.27 | 78.3 | 78.8 | 282.6 | 912.0 | Tesla T4 | family_best |
