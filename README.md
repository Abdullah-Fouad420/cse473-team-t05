# CSE 474s — Team T05: Representation Learning, Classification & Generative Modeling (Milestones 1 & 2)

Reproducible PyTorch pipeline for **Milestone 1** and **Milestone 2** of **CSE 474s (Computational Intelligence)** at Ain Shams University — Faculty of Engineering, built on Team T05's deterministic 10-class `64×64` ImageNet-1k subset (`13,297` images: `11,517` TRAIN, `1,280` VAL, `500` untouched TEST, and a fixed `1,151`-image 10% stratified subset).

* **Milestone 1 Final Report (`m1-final`):** [`report/CSE474s_Team_T05_Milestone1_Report_Final.pdf`](report/CSE474s_Team_T05_Milestone1_Report_Final.pdf)
* **Milestone 2 Final Report (`m2-final`):** [`report/CSE474s_Team_T05_Milestone2_Report_Final.pdf`](report/CSE474s_Team_T05_Milestone2_Report_Final.pdf)
* **Large Artifacts (Google Drive):** https://drive.google.com/drive/folders/1YTGWv9HS26t4umpmYcdTEfyUMXgHFrtC?usp=sharing  
  Contains `ci_project/dataset/dataset_64x64.npz` and all `.pt` model checkpoints verified via SHA-256 in [`results/checkpoints.csv`](results/checkpoints.csv).

---

## Team T05 Members & Ownership

| Member | Student ID | Milestone 1 Ownership | Milestone 2 Ownership |
|---|---:|---|---|
| **Abdullah Mahmoud Fouad** | `2300171` | Repo Lead, Dataset Pipeline & Verification (Step 1: Table 1.1, Fig. 1) | Five Optimisers Study & From-Scratch `CustomAdamW` (Step 2: Table 2.2, Fig. 2), `eval_checkpoint.py` M2 support, final audit |
| **Youssef Michel Ibrahim Ghobrial** | `2300669` | Convolutional Autoencoder Design & Study (Step 2: Table 1.2, Figs. 2–3, [`README_step2.md`](README_step2.md)) | Frozen M1 VAE Latent-Gaussian Generation, FID-5000, Classifier Agreement & Copy Check (Step 3: Figs. 3 & 6) |
| **Abdulrhman Mohammed Abdulkhalek** | `2301132` | Latent Space Analysis & Bonus ConvVAE (Step 3: Fig. 4, [`docs/step3_latent_space_analysis.md`](docs/step3_latent_space_analysis.md), [`README_vae.md`](README_vae.md)) | From-Scratch Stabilized Convolutional VAE-GAN (Step 4: Figs. 4, 5, 7 & Table 2.3) |
| **Amr Hisham Nagy Mahmoud** | `2300355` | Frozen Probes & Fine-Tuned AE Encoder (Step 4A: 100% & 10% labels) | Three Classifiers from Scratch — `SmallResNet`, `SmallMobileNetV2`, `SmallViT` (Step 1: Table 2.1, Fig. 1) |
| **Ali Mahmoud Ali El-Desouky** | `2300989` | Supervised Baseline, Pretrained ResNet-18 & Error Analysis (Step 4B: Tables 1.3–1.4, Fig. 5) | 10%-Label Synthetic Data Usefulness Study & M2 Tables Aggregator (Step 5: Table 2.4, Fig. 8, unified Table 2.3) |

---

## Headline Results Snapshot

### Milestone 2 Summary (Tables 2.1–2.4 & Figures 1–8)

1. **Step 1 — Three From-Scratch Classifiers ([`table_2_1_classifiers.md`](results/tables/table_2_1_classifiers.md), [`Fig. 1`](results/figures/fig1_classifiers.png)):**
   * **Winner — `SmallResNet`** (`2,797,610` params): **90.23% VAL Acc / 90.14% VAL Macro-F1** · **90.00% TEST Acc / 89.97% TEST Macro-F1** (`+12.66` pts over M1 3-conv Supervised Baseline `77.31%`).
   * **`SmallMobileNetV2`** (`900,298` params, `3.1×` smaller): **89.45% VAL Acc / 89.32% VAL Macro-F1** · **88.80% TEST Acc / 88.73% TEST Macro-F1**.
   * **`SmallViT`** (`2,721,226` params, `8×8` patches): **77.27% VAL Acc / 77.09% VAL Macro-F1** · **78.80% TEST Acc / 78.30% TEST Macro-F1**.
   * *M1 Upper Reference — Pretrained ResNet-18 (`224×224`, TEST only due to ILSVRC-2012 VAL overlap):* **96.60% TEST Acc / 96.61% TEST Macro-F1**.

2. **Step 2 — Five Optimisers Sweep & From-Scratch `CustomAdamW` ([`table_2_2_optimisers.md`](results/tables/table_2_2_optimisers.md), [`Fig. 2`](results/figures/fig2_m2_optimisers.png)):**
   * **Winner (15-run sweep, strict PyTorch defaults):** **`NAdam @ lr=3e-3`** (`m2_s2_nadam_lr3e-3_s42`) — **90.62% VAL Acc / 90.59% VAL Macro-F1** · **89.60% TEST Acc / 89.56% TEST Macro-F1** (3-seed VAL Macro-F1: **88.11 ± 2.16%**).
   * **From-scratch `CustomAdamW`** (`src/optim/custom_adamw.py`): **0.000e+00** max absolute weight difference vs. `torch.optim.AdamW` across 10 steps ([`adamw_scratch_equivalence.csv`](results/tables/adamw_scratch_equivalence.csv)).

3. **Steps 3 & 4 — Carried-Over M1 ConvVAE vs. Stabilized VAE-GAN ([`table_2_3_generation.md`](results/tables/table_2_3_generation.md), [`Figs. 3–7`](results/figures/)):**

| Generator (`d=128`, `β=4.0`) | VAL MSE `[0,1]` | VAL PSNR (dB) | FID-5000 (Class-Cond) | FID-5000 (Uncond) | Cls. Agreement (%) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **M1 ConvVAE (`vae_run5_beta4`)** | 0.021871 | 16.60 | 318.78 | 324.77 | 13.78% | Carried-over M1 winner (`0bdbc2bd...`) |
| **Step 4 VAE-GAN (`vaegan_stable_sn_ttur`)** | **0.021748** | **16.63** | **280.21** | **282.14** | 11.68% | From-scratch SN + LS + TTUR + λ warmup (`2b695128...`); **lower FID (−38.57), selected for Step 5** |

* **Documented Failed Runs ([`Fig. 7`](results/figures/fig7_vaegan_discriminator_curves.png)):** `vaegan_fail_d_dominance` and `vaegan_fail_high_lambda` (both flagged `status: failed`).
* **Copy Check ([`Fig. 6`](results/figures/fig6_copy_check_vae.png)):** Strictly non-memorizing across all 11,517 TRAIN images (median RMS distance `0.1279` ConvVAE / `0.1258` VAE-GAN).

4. **Step 5 — Synthetic Data Usefulness at 10% Labels ([`table_2_4_usefulness.md`](results/tables/table_2_4_usefulness.md), [`Fig. 8`](results/figures/fig8_usefulness_10pct.png)):**

| Condition (3 Seeds: `42, 123, 456`, Zero Label Leakage) | Real + Gen | VAL Acc (%) | VAL Macro-F1 (%) | TEST Acc (%) | TEST Macro-F1 (%) | Verdict (`\|Δ\| > max SD`) |
|---|---:|---:|---:|---:|---:|---|
| **Ratio 0 (10% Real Only)** | 1,151 + 0 | 76.59 ± 0.97 | 76.27 ± 0.94 | 77.20 ± 0.40 | 76.71 ± 0.44 | Baseline |
| **Ratio 1 (10% Real + 1:1 VAE-GAN)** | 1,151 + 1,151 | 68.52 ± 2.81 | 68.39 ± 2.49 | 68.00 ± 2.20 | 67.50 ± 1.85 | **HARM (real drop)** |

### Milestone 1 Reference Summary
* **Dataset Breakdown:** [`results/table_1_1_dataset.csv`](results/table_1_1_dataset.csv) · [`results/figures/fig1_class_samples.png`](results/figures/fig1_class_samples.png)
* **Selected Autoencoder:** `run3_latent128` (`d=128`, VAL MSE `0.01172`, linear-probe VAL Macro-F1 `46.88%`) — [`table_1_2_ae_settings.md`](results/tables/table_1_2_ae_settings.md)
* **100% & 10% Classifier Baselines:** Fine-Tuned AE (`76.68%` TEST F1 @ 100%, `58.94 ± 0.29%` @ 10%) vs. Supervised Baseline (`77.31%` @ 100%, `59.90 ± 1.36%` @ 10%) vs. Pretrained ResNet-18 (`96.61%` TEST F1) — [`table_1_3.md`](results/tables/table_1_3.md) · [`table_1_4.md`](results/tables/table_1_4.md)
* **Signed Pre-Run Predictions (M1 & M2):** [`results/predictions.md`](results/predictions.md)

---

## Reproducibility & Setup Instructions

### 1. Environment Setup
```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux/macOS:          source .venv/bin/activate
pip install torch torchvision pyyaml numpy pandas scikit-learn matplotlib pillow pytest umap-learn torchmetrics torch-fidelity
```

### 2. Dataset Setup (`data/dataset_64x64.npz`)
* **Option A (Fast — Shared Drive):** Download `dataset_64x64.npz` (SHA-256 `00f59c6191e2a799df8da5a2955e9c25938e541a543d1578c6ee4967e003904a`) from the shared Drive link above and place it at:
  ```text
  data/dataset_64x64.npz
  ```
* **Option B (Rebuild Deterministically from Raw ImageNet-1k Files):**
  ```bash
  # 1) Extract & center-crop/Lanczos-resize the 10 Team T05 ImageNet-1k classes to 64x64 RGB
  python -m src.data.extract_imagenet --imagenet-root /path/to/imagenet-object-localization-challenge --output-dir data/extracted

  # 2) Build stratified TRAIN/VAL/TEST + 10% split CSVs, TRAIN-only configs/norm_stats.json, and data/dataset_64x64.npz
  python -m src.data.build_splits --raw-npz data/extracted/raw_10class_64x64.npz --output-npz data/dataset_64x64.npz
  ```

### 3. Run Full Unit Test Suite (114 Tests)
```bash
python -m pytest -v
```
Verified on `m2-final`: **114 passed, 0 failed, 0 warnings**.

### 4. Reproduce Milestone 2 Tables & Figures from Logged Runs
```bash
# Re-aggregate Milestone 2 Tables 2.1–2.4, Figure 8, and run the m2-final deliverables audit
python -m src.analysis.aggregate_m2_tables --include-fig8 --audit

# Regenerate Step 2 Table 2.2 (CSV + MD) and Figure 2 from results/runs/m2_s2_*.json
python -m src.analysis.m2_step2_report

# Regenerate Step 1 Table 2.1 and Figure 1
python -m src.analyze_m2_step1 --data data/dataset_64x64.npz --ckpt-dir checkpoints
```

### 5. Live SHA-256 Verified Checkpoint Evaluation (`src/eval_checkpoint.py`)
`src/eval_checkpoint.py` automatically verifies any checkpoint's SHA-256 against [`results/checkpoints.csv`](results/checkpoints.csv) (`84` registered checkpoints) and auto-detects every M1 and M2 model family (`autoencoder`, `vae`, `vaegan`, `encoder_classifier`, `resnet18`, `m2_classifier`, `m2_step5_classifier`):

```bash
# M2 Step 2 Winning Classifier (SmallResNet + NAdam @ 3e-3)
python -m src.eval_checkpoint --checkpoint checkpoints/m2_s2/m2_s2_nadam_lr3e-3_s42/best_ckpt.pt --split val
python -m src.eval_checkpoint --checkpoint checkpoints/m2_s2/m2_s2_nadam_lr3e-3_s42/best_ckpt.pt --split test

# Carried-Over M1 ConvVAE & Step 4 VAE-GAN Generator (reports [0, 1] VAL MSE & PSNR)
python -m src.eval_checkpoint --checkpoint checkpoints/vae_run5_beta4/last_ckpt.pt --split val
python -m src.eval_checkpoint --checkpoint checkpoints/vaegan/stable_sn_ttur/vaegan_generator.pt --split val

# M2 Step 5 10%-Label Usefulness Classifier (Ratio 0 or Ratio 1)
python -m src.eval_checkpoint --checkpoint checkpoints/m2_s5_r0_s42/best_ckpt.pt --split test

# M1 Autoencoder & Pretrained ResNet-18 Reference
python -m src.eval_checkpoint --checkpoint checkpoints/run3_latent128/last_ckpt.pt --split val --model-type autoencoder --latent-dim 128
python -m src.eval_checkpoint --checkpoint checkpoints/c4_resnet18_100_224_lr1e-4_wd1e-2/best_ckpt.pt --split test
```

### 6. Regenerate Git Contribution Report & Final PDF Report
```bash
# Regenerate results/git_contributions.csv and results/figures/git_weekly_commits.png
python -m src.utils.git_report

# Rebuild Milestone 2 architecture diagrams and final PDF report (requires reportlab & pymupdf)
python report/make_arch_diagrams.py
python report/build_m2_report.py
```

---

## Repository Structure

```text
├── configs/                 # Shared base.yaml, norm_stats.json, stratified split CSVs
├── docs/                    # M1 Step 2/3 & AE-vs-VAE analysis markdown docs
├── notebooks/               # Colab training/evaluation notebooks (M1 & M2)
├── report/                  # Final M1 & M2 PDF reports + reproducible PDF build scripts & assets
├── results/
│   ├── figures/             # M1 Figs. 1–5, M2 Figs. 1–8, and git_weekly_commits.png
│   ├── runs/                # Per-run JSON logs (metrics, time, peak VRAM, config)
│   ├── tables/              # M1 Tables 1.2–1.4, M2 Tables 2.1–2.4, ablations & AdamW equivalence
│   ├── vae/                 # Carried-over M1 Bonus ConvVAE runs & selection JSON
│   ├── checkpoints.csv      # Clean 3-column SHA-256 registry for all 84 checkpoints
│   ├── git_contributions.csv
│   ├── predictions.md       # Signed pre-run predictions across M1 & M2
│   └── table_1_1_dataset.csv
├── scripts/                 # Step 3 generation & covariance ablation scripts
├── src/                     # Data, models, optim, generation, training, analysis, eval_checkpoint.py
└── tests/                   # 114 pytest unit tests across Milestones 1 & 2
```
