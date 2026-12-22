# CSE473 — Team T05: Representation Learning, Classification & Generative Modelling (Milestones 1 & 2)

Reproducible PyTorch pipeline for **Milestone 1** and **Milestone 2** of CSE473 (Computational Intelligence) on Team T05's deterministic 10-class `64×64` ImageNet-1k subset:
- **Milestone 1:** Deterministic `64×64` dataset & splits, from-scratch Convolutional Autoencoder (+ Bonus ConvVAE `vae_run5_beta4`), latent-space analysis, and 100%/10% classification parity study (frozen probes, fine-tuned AE, supervised baseline, pretrained ResNet-18 reference).
- **Milestone 2:** Three from-scratch classifiers (`SmallResNet`, `SmallMobileNetV2`, `SmallViT`), a controlled 5-optimiser sweep + from-scratch `AdamW` equivalence study, VAE latent-Gaussian generation & FID-5000 / Classifier Agreement / copy-check evaluation, from-scratch stabilized Convolutional VAE-GAN, and a zero-label-leakage 10%-label synthetic-data usefulness benchmark.

> **Large Artifacts (Google Drive):** (https://drive.google.com/drive/folders/1YTGWv9HS26t4umpmYcdTEfyUMXgHFrtC?usp=sharing)
> Contains `ci_project/dataset/dataset_64x64.npz` and all `.pt` model checkpoints verified via SHA-256 in [`results/checkpoints.csv`](results/checkpoints.csv).

---

## Team T05 Members & Ownership

### Milestone 1
| Member | Ownership | Key Deliverables |
|---|---|---|
| **Abdullah Fouad** | Repo Lead, Dataset Pipeline & Verification (Step 1) | Repo scaffold, deterministic `64×64` dataset + splits (`configs/splits/`), `src/utils/tracking.py`, `src/eval_checkpoint.py`, `src/utils/git_report.py`, **Table 1.1**, **Fig. 1** |
| **Youssef Michael** | Convolutional Autoencoder (Step 2) | From-scratch `ConvEncoder`/`ConvDecoder`, 4 controlled AE runs, VAL winner selection (`run3_latent128`), **Table 1.2**, **Figs. 2–3** ([`README_step2.md`](README_step2.md)) |
| **Abdulrhman Khalifa** | Latent Space Analysis & Bonus VAE (Step 3 + Bonus) | VAL latent extraction, 2D t-SNE/UMAP map, class-overlap analysis, traversals, LERP/SLERP, **Fig. 4** ([`docs/step3_latent_space_analysis.md`](docs/step3_latent_space_analysis.md)), Bonus ConvVAE `vae_run5_beta4` ([`README_vae.md`](README_vae.md)) |
| **Amr Sakr** | Frozen Probes & Fine-Tuned Encoder (Step 4A) | Shared fair-comparison trainer (`src/train_classifier.py`), Frozen Linear/MLP Probes & Fine-Tuned AE at 100% and 10% labels (3 seeds) |
| **Ali Habib** | Baselines, ResNet-18 & Error Analysis (Step 4B) | Random-init Supervised Baseline (100% & 10% 3 seeds), Pretrained ResNet-18 upper reference (TEST only), **Tables 1.3–1.4**, **Fig. 5** |

### Milestone 2
| Member | Ownership | Key Deliverables |
|---|---|---|
| **Amr Sakr** | Three Classifiers from Scratch (Step 1) | `SmallResNet`, `SmallMobileNetV2`, `SmallViT` (`src/models/m2_classifiers.py`, `src/train_m2_classifier.py`), `≤4` trials/family, **Table 2.1**, **Fig. 1** |
| **Abdullah Fouad** | Five Optimisers Study & Custom AdamW (Step 2) | From-scratch `CustomAdamW` (`src/optim/custom_adamw.py`), 15-run LR sweep + 3-seed confirmation on `SmallResNet` (`NAdam @ lr=3e-3`), `eval_checkpoint.py` M2 support, **Table 2.2**, **Fig. 2** |
| **Youssef Michael** | VAE Generation, FID-5000 & Copy Check (Step 3) | TRAIN-only latent Gaussians (`src/generation/latent_gaussian.py`), FID-5000 / Classifier Agreement / copy-check utilities (`src/generation/eval_gen.py`, `scripts/run_step3.py`, `scripts/cov_ablation.py`), **Fig. 3**, **Fig. 6** |
| **Abdulrhman Khalifa** | Stabilized Convolutional VAE-GAN (Step 4) | From-scratch `ConvDiscriminator` (`src/models/discriminator.py`), alternating trainer (`src/train_vaegan.py`), SN + label smoothing + TTUR + λ warmup vs. 2 documented failure modes, **Table 2.3**, **Figs. 4, 5, 7** |
| **Ali Habib** | 10%-Label Usefulness Study & M2 Aggregator (Step 5) | Zero-label-leakage 10%-only synthetic pool & Ratio 0 vs. Ratio 1 3-seed trainer (`src/train_m2_usefulness.py`), M2 tables aggregator (`src/analysis/aggregate_m2_tables.py`), **Tables 2.3–2.4**, **Fig. 8** |

---

## Dataset Summary (Team T05 — 10 ImageNet-1k Classes)

`64×64` RGB images (EXIF-transposed, Grayscale/CMYK → RGB, center-cropped, Lanczos-resized) with zero split overlap and TRAIN-only normalization stats (`configs/norm_stats.json`):

* **Classes (0–9):** `box turtle`, `peacock`, `Leonberg`, `Newfoundland`, `howler monkey`, `fire engine`, `milk can`, `snowplow`, `toilet seat`, `geyser`
* **Splits:** `11,517` TRAIN · `1,151` TRAIN (10% stratified subset) · `1,280` VAL · `500` TEST (50/class, evaluated once at the end)
* **Full breakdown:** [`results/table_1_1_dataset.csv`](results/table_1_1_dataset.csv) and [`results/figures/fig1_class_samples.png`](results/figures/fig1_class_samples.png)

---

## Key Milestone 2 Results

### Step 1 — Three Classifiers from Scratch ([`results/tables/table_2_1_classifiers.md`](results/tables/table_2_1_classifiers.md), [`Fig. 1`](results/figures/fig1_classifiers.png))
| Classifier | Winning Run | Params | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| **SmallResNet (Winner)** | `m2_s1_resnet_lr3e-3_wd2e-2_d0.2` | 2,797,610 | **90.23%** | **90.14%** | **90.00%** | **89.97%** |
| **SmallMobileNetV2** | `m2_s1_mobilenet_lr3e-3_wd1e-2_d0.2` | 900,298 | 89.45% | 89.32% | 88.80% | 88.73% |
| **SmallViT (8×8 patches)** | `m2_s1_vit_lr5e-4_wd5e-2_d0.1` | 2,721,226 | 77.27% | 77.09% | 78.80% | 78.30% |
| *M1 Ref: Pretrained ResNet-18* | `c4_resnet18_100_224_lr1e-4_wd1e-2` | 11,181,642 | N/A* | N/A* | 96.60% | 96.61% |

### Step 2 — Five Optimisers on `SmallResNet` ([`results/tables/table_2_2_optimisers.md`](results/tables/table_2_2_optimisers.md), [`Fig. 2`](results/figures/fig2_m2_optimisers.png))
* **Winner (15-run sweep, strict PyTorch defaults):** `NAdam` @ `lr=3e-3` (`m2_s2_nadam_lr3e-3_s42`) — **90.62% VAL Acc / 90.59% VAL Macro-F1**, **89.60% TEST Acc / 89.56% TEST Macro-F1** (3-seed VAL Macro-F1: `88.11 ± 2.16%`).
* **From-scratch `CustomAdamW`:** Verified mathematically equivalent to `torch.optim.AdamW` in `tests/test_adamw_scratch.py` and [`results/tables/adamw_scratch_equivalence.csv`](results/tables/adamw_scratch_equivalence.csv).

### Steps 3 & 4 — M1 ConvVAE vs. Stabilized VAE-GAN ([`results/tables/table_2_3_generation.md`](results/tables/table_2_3_generation.md), [`Figs. 3–7`](results/figures/))
| Generator (`d=128`, `β=4.0`) | VAL MSE `[0,1]` | VAL PSNR (dB) | FID-5000 (Class-Cond) | Cls. Agreement (%) | Notes |
|---|---:|---:|---:|---:|---|
| **M1 ConvVAE (`vae_run5_beta4`)** | 0.021871 | 16.60 | 318.78 | 13.78% | Carried-over M1 winner (`0bdbc2bd...`) |
| **Step 4 VAE-GAN (`vaegan_stable_sn_ttur`)** | **0.021748** | **16.63** | **280.21** | 11.68% | SN + LS + TTUR + λ warmup (`2b695128...`); **lower FID (−38.57), selected for Step 5** |

* **Documented Failed Runs (Fig. 7):** `vaegan_fail_d_dominance` and `vaegan_fail_high_lambda` (both `status: failed`).

### Step 5 — Usefulness of Generated Images at 10% Labels ([`results/tables/table_2_4_usefulness.md`](results/tables/table_2_4_usefulness.md), [`Fig. 8`](results/figures/fig8_usefulness_10pct.png))
| Condition (3 Seeds: 42 / 123 / 456) | Real + Gen | VAL Acc (%) | VAL Macro-F1 (%) | TEST Acc (%) | TEST Macro-F1 (%) | Verdict (`|Δ| > max SD`) |
|---|---:|---:|---:|---:|---:|---|
| **Ratio 0 (10% Real Only)** | 1,151 + 0 | 76.59 ± 0.97 | 76.27 ± 0.94 | 77.20 ± 0.40 | 76.71 ± 0.44 | Baseline |
| **Ratio 1 (10% Real + 1:1 VAE-GAN)** | 1,151 + 1,151 | 68.52 ± 2.81 | 68.39 ± 2.49 | 68.00 ± 2.20 | 67.50 ± 1.85 | **HARM (real drop)** |

---

## Key Milestone 1 Results

* **Selected Autoencoder (Step 2, VAL-only):** `run3_latent128` (`latent_dim=128`, VAL MSE `0.01172`, fixed linear probe VAL Macro-F1 `46.88%`) — [`results/tables/table_1_2_ae_settings.md`](results/tables/table_1_2_ae_settings.md)
* **100%-Label Classifier Comparison (Step 4, [`results/tables/table_1_3.md`](results/tables/table_1_3.md)):**

| Classifier | Winning Run | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 | Trainable Params |
|---|---|---:|---:|---:|---:|---:|
| **1a. Frozen Linear Probe** | `c1a_lin_100_lr3e-4_wd1e-4` | 45.47% | 44.74% | 49.20% | 48.16% | 1,290 |
| **1b. Frozen MLP Probe** | `c1b_mlp_100_h256_lr1e-3_d0.4` | 53.36% | 53.14% | 54.80% | 54.20% | 35,594 |
| **2. Fine-Tuned AE Encoder** | `c2_ft_100_lr1e-3_m1.0_wd1e-4` | 76.17% | 75.77% | 77.40% | 76.68% | 1,215,818 |
| **3. Supervised Baseline (Scratch)** | `c3_sup_100_lr3e-4_wd1e-2` | 75.08% | 74.88% | 77.80% | 77.31% | 1,215,818 |
| **4. Pretrained ResNet-18 (Ref, 224×224)** | `c4_resnet18_100_224_lr1e-4_wd1e-2` | 97.73%* | 97.73%* | **96.60%** | **96.61%** | 11,181,642 |

*\*ResNet-18 is pretrained on ILSVRC-2012 (which overlaps TRAIN/VAL); it serves strictly as an upper reference compared on **TEST only** and is excluded from best-classifier selection.*

* **10%-Label Efficiency Study (3 seeds):** [`results/tables/table_1_4.md`](results/tables/table_1_4.md)
* **Pre-Run Predictions (M1 & M2):** [`results/predictions.md`](results/predictions.md)

---

## Quickstart & Verification

### 1. Environment Setup
```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux/macOS:          source .venv/bin/activate
pip install torch torchvision pyyaml numpy pandas scikit-learn matplotlib pillow pytest umap-learn torchmetrics torch-fidelity
```
Place `dataset_64x64.npz` (from the shared Drive) at `data/dataset_64x64.npz`.

### 2. Run Full Unit Test Suite (114 Tests)
```bash
python -m pytest -v
```

### 3. Reproduce Any M1 or M2 Checkpoint Live (SHA-256 Verified)
`src/eval_checkpoint.py` verifies the checkpoint's SHA-256 against `results/checkpoints.csv` and evaluates every M1/M2 model family (`autoencoder`, `vae`, `vaegan`, `encoder_classifier`, `resnet18`, `m2_classifier`, `m2_step5_classifier`) on `val` or `test`:

```bash
# M2 Step 2 Winning Classifier (SmallResNet + NAdam @ 3e-3)
python -m src.eval_checkpoint --checkpoint checkpoints/m2_s2/m2_s2_nadam_lr3e-3_s42/best_ckpt.pt --split val
python -m src.eval_checkpoint --checkpoint checkpoints/m2_s2/m2_s2_nadam_lr3e-3_s42/best_ckpt.pt --split test

# M1 Bonus ConvVAE & Step 4 VAE-GAN Generator (auto-detected; reports MSE & PSNR)
python -m src.eval_checkpoint --checkpoint checkpoints/vae_run5_beta4/last_ckpt.pt --split val
python -m src.eval_checkpoint --checkpoint checkpoints/vaegan/stable_sn_ttur/vaegan_generator.pt --split val

# M2 Step 5 Usefulness Classifier (Ratio 0 or Ratio 1; auto-detected)
python -m src.eval_checkpoint --checkpoint checkpoints/m2_s5_r0_s42/best_ckpt.pt --split test

# M1 Autoencoder / Classifiers / Pretrained ResNet-18
python -m src.eval_checkpoint --checkpoint checkpoints/run3_latent128/last_ckpt.pt --split val --model-type autoencoder --latent-dim 128
python -m src.eval_checkpoint --checkpoint checkpoints/c4_resnet18_100_224_lr1e-4_wd1e-2/best_ckpt.pt --split test
```

### 4. Milestone 2 Pipelines
```bash
# Step 1: 3 from-scratch classifiers
python -m src.analyze_m2_step1 --data data/dataset_64x64.npz --ckpt-dir checkpoints

# Step 2: 5-optimiser sweep + 3-seed confirmation + Table 2.2 / Fig. 2
python -m src.train_m2_optimisers --sweep --device cuda
python -m src.analysis.m2_step2_report

# Step 3: M1 VAE generation, FID-5000, Classifier Agreement, Figs. 3 & 6
python -m scripts.run_step3 --data data/dataset_64x64.npz --vae-ckpt checkpoints/vae_run5_beta4/last_ckpt.pt --classifier-ckpt checkpoints/m2_s2/m2_s2_nadam_lr3e-3_s42/best_ckpt.pt --device cuda
python -m scripts.cov_ablation --data data/dataset_64x64.npz --vae-ckpt checkpoints/vae_run5_beta4/last_ckpt.pt --device cuda

# Step 4: VAE-GAN training & Figs. 4, 5, 7
python -m src.train_vaegan --run-id stable_sn_ttur --init-ckpt checkpoints/vae_run5_beta4/last_ckpt.pt --device cuda
python -m src.analysis.eval_vaegan

# Step 5: 10%-label usefulness study (zero label leakage) & M2 aggregator / audit
python -m src.train_m2_usefulness --run-suite --optimizer nadam --lr 3e-3 --weight-decay 0.0 --generator-ckpt checkpoints/vaegan/stable_sn_ttur/vaegan_generator.pt --generator-name vaegan_stable_sn_ttur --eval-test-after
python -m src.analysis.aggregate_m2_tables --include-fig8 --audit
```

### 5. Regenerate Git Contribution Report
```bash
python -m src.utils.git_report
```
Outputs [`results/git_contributions.csv`](results/git_contributions.csv) and [`results/figures/git_weekly_commits.png`](results/figures/git_weekly_commits.png).

---

## Repository Structure

```text
├── configs/                 # Shared base.yaml, run configs, norm_stats.json, split CSVs
├── docs/                    # M1 Step 2/3 & AE-vs-VAE analysis markdown docs
├── notebooks/               # Colab training/evaluation notebooks (M1 & M2)
├── report/                  # Final Milestone 1 PDF report
├── results/
│   ├── figures/             # M1 Figs. 1–5, M2 Figs. 1–8, and git_weekly_commits.png
│   ├── runs/                # Per-run JSON logs (M1 & M2 metrics, time, peak VRAM, config)
│   ├── tables/              # M1 Tables 1.2–1.4, M2 Tables 2.1–2.4, ablations & equivalences
│   ├── vae/                 # M1 Bonus ConvVAE runs & selection JSON
│   ├── checkpoints.csv      # Clean 3-column SHA-256 registry for all Drive checkpoints
│   ├── git_contributions.csv
│   ├── predictions.md       # Signed pre-run predictions across M1 & M2
│   └── table_1_1_dataset.csv
├── scripts/                 # Step 3 generation & covariance ablation entrypoints
├── src/                     # Data, models, optim, generation, training, analysis, eval_checkpoint.py
└── tests/                   # 114 pytest unit tests across Milestones 1 & 2
```
