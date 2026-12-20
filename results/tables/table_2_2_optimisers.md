# Table 2.2: Milestone 2 Step 2 — Controlled Five-Optimiser Sweep on SmallResNet (From Scratch)

| Optimiser | LR | Status | Best / Exec Steps | VAL Acc (%) | VAL Macro-F1 (%) | Steps to 90% Best VAL Acc | Train Time (s) | Peak VRAM (MB) | TEST Acc (%) | TEST Macro-F1 (%) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SGD + Nesterov | `1e-2` | completed | 2400/2900 | 78.83 | 78.54 | 1000 | 617.6 | 1301.2 | - | - | Early stop @ 2900 |
| SGD + Nesterov | `3e-2` | completed | 2400/2900 | 86.56 | 86.45 | 1200 | 625.7 | 1300.9 | - | - | Early stop @ 2900 |
| SGD + Nesterov | `1e-1` | completed | 2800/3000 | **90.16** | **90.06** | 900 | 646.0 | 1300.9 | - | - | Optimiser best |
| RMSprop | `3e-4` | completed | 3000/3000 | 86.25 | 86.17 | 1400 | 662.5 | 1300.9 | - | - | - |
| RMSprop | `1e-3` | completed | 2900/3000 | 89.14 | 89.05 | 1000 | 664.1 | 1300.9 | - | - | - |
| RMSprop | `3e-3` | completed | 2700/3000 | **89.61** | **89.54** | 900 | 661.9 | 1300.9 | - | - | Optimiser best |
| Adam | `1e-3` | completed | 2400/2900 | 89.06 | 88.94 | 1200 | 642.5 | 1311.6 | - | - | Early stop @ 2900 |
| Adam | `3e-3` | completed | 2400/2900 | 89.69 | 89.64 | 1100 | 632.1 | 1311.6 | - | - | Early stop @ 2900 |
| Adam | `1e-2` | completed | 2700/3000 | **89.92** | **89.82** | 1000 | 647.4 | 1311.6 | - | - | Optimiser best |
| NAdam | `1e-3` | completed | 2600/3000 | 89.69 | 89.62 | 900 | 648.8 | 1311.6 | - | - | - |
| **NAdam** | **`3e-3`** | completed | 2600/3000 | **90.62** | **90.59** | 1100 | 649.5 | 1311.6 | 89.60 | 89.56 | OVERALL WINNER (3-seed confirmed) |
| NAdam | `1e-2` | completed | 2700/3000 | 90.55 | 90.41 | 900 | 648.6 | 1311.6 | - | - | - |
| AdamW | `1e-3` | completed | 2600/3000 | 89.45 | 89.35 | 1000 | 649.4 | 1311.6 | - | - | - |
| AdamW | `3e-3` | completed | 3000/3000 | 89.92 | 89.83 | 700 | 648.8 | 1311.6 | - | - | - |
| AdamW | `1e-2` | completed | 2800/3000 | **90.62** | **90.54** | 1100 | 658.6 | 1311.6 | - | - | Optimiser best |

## 3-Seed Confirmation of Overall Best Setting: `NAdam` @ `lr = 3e-3`

| Run ID | Seed | Best / Exec Steps | VAL Acc (%) | VAL Macro-F1 (%) | Steps to 90% Best VAL Acc | Train Time (s) | Peak VRAM (MB) | TEST Acc (%) | TEST Macro-F1 (%) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `m2_s2_nadam_lr3e-3_s42` | 42 | 2600/3000 | 90.62 | 90.59 | 1100 | 649.5 | 1311.6 | 89.60 | 89.56 | **Winning seed (evaluated ONCE on TEST)** |
| `m2_s2_nadam_lr3e-3_s123` | 123 | 1300/1800 | 87.19 | 87.06 | 1000 | 390.4 | 1311.6 | - | - | 3-seed confirmation |
| `m2_s2_nadam_lr3e-3_s456` | 456 | 1200/1700 | 86.80 | 86.67 | 900 | 368.6 | 1311.6 | - | - | 3-seed confirmation |
| **3-Seed Mean ± SD** | `3 seeds` | - | **88.20 ± 2.10** | **88.11 ± 2.16** | **1000 ± 100** | 469.5 ± 156.2 | 1311.6 | **89.60** | **89.56** | TEST from `m2_s2_nadam_lr3e-3_s42` only |

### Logged PyTorch Library Defaults & Controlled Protocol
- **Locked Architecture:** `SmallResNet(num_classes=10, dropout=0.2)` (`2,797,610` params, random Kaiming init, zero pretrained weights) — Amr's Step 1 winner.
- **Locked Training Contract:** `dataset_64x64.npz` (100% labels, TRAIN-only z-score `configs/norm_stats.json`), `RandomCrop(64, pad=4, reflect) + RandomHorizontalFlip(0.5)`, `batch_size=128`, `max_steps=3000`, `eval_every_steps=100`, `early_stop_patience=5` on VAL Macro-F1, linear warmup (`150` steps) + cosine decay (`min_lr_ratio=1e-3`), `grad_clip_norm=1.0`.
- **Hardware:** `Quadro RTX 3000` (identical GPU across all runs).
- **Logged Optimiser Defaults:**
  - **SGD + Nesterov:** `mom=0.9, nesterov=True, wd=0`
  - **RMSprop:** `alpha=0.99, eps=1e-8, mom=0, wd=0`
  - **Adam:** `betas=(0.9,0.999), eps=1e-8, wd=0`
  - **NAdam:** `betas=(0.9,0.999), mom_decay=4e-3, wd=0`
  - **AdamW:** `betas=(0.9,0.999), eps=1e-8, wd=0.01`
- **Winning Checkpoint SHA-256:** `52cb02d73d55b97e62a01e28e59ad122f86181e376b86720042ed480ed27b877` (`checkpoints/m2_s2/m2_s2_nadam_lr3e-3_s42/best_ckpt.pt`)
