# CSE473 — Team T05: Representation Learning & Classification (Milestone 1)

Reproducible PyTorch pipeline for **Milestone 1** of CSE473 (Computational Intelligence): building a deterministic 10-class `64×64` ImageNet-1k subset, training a from-scratch Convolutional Autoencoder, analyzing its latent space, and benchmarking frozen probes, fine-tuning, a random-init supervised baseline, and a pretrained ResNet-18 reference at **100%** and **10%** labels.

> **Large Artifacts (Google Drive):** (https://drive.google.com/drive/folders/1YTGWv9HS26t4umpmYcdTEfyUMXgHFrtC?usp=sharing)
> Contains `ci_project/dataset/dataset_64x64.npz` and all `.pt` model checkpoints verified via SHA-256 in [`results/checkpoints.csv`](results/checkpoints.csv).

---

## Team T05 Members & Ownership

| Member | Ownership | Key Deliverables |
|---|---|---|
| **Abdullah Fouad** | Repo Lead, Dataset Pipeline & Verification (Step 1) | Repo scaffold, deterministic `64×64` dataset + splits (`configs/splits/`), `src/utils/tracking.py`, `src/eval_checkpoint.py`, `src/utils/git_report.py`, **Table 1.1**, **Fig. 1** |
| **Youssef Michael** | Convolutional Autoencoder (Step 2) | From-scratch `ConvEncoder`/`ConvDecoder`, 4 controlled AE runs, VAL winner selection (`run3_latent128`), **Table 1.2**, **Figs. 2–3** ([`README_step2.md`](README_step2.md)) |
| **Abdulrhman Khalifa** | Latent Space Analysis (Step 3) | VAL latent extraction, 2D t-SNE/UMAP map, class-overlap analysis, variance-ranked traversals, LERP/SLERP interpolations, **Fig. 4** ([`docs/step3_latent_space_analysis.md`](docs/step3_latent_space_analysis.md)) |
| **Amr Sakr** | Frozen Probes & Fine-Tuned Encoder (Step 4A) | Shared fair-comparison trainer (`src/train_classifier.py`), Frozen Linear/MLP Probes & Fine-Tuned AE at 100% and 10% labels (3 seeds) |
| **Ali Habib** | Baselines, ResNet-18 & Error Analysis (Step 4B) | Random-init Supervised Baseline (100% & 10% 3 seeds), Pretrained ResNet-18 upper reference (TEST only), **Tables 1.3–1.4**, **Fig. 5** |

---

## Dataset Summary (Team T05 — 10 ImageNet-1k Classes)

`64×64` RGB images (EXIF-transposed, Grayscale/CMYK → RGB, center-cropped, Lanczos-resized) with zero split overlap and TRAIN-only normalization stats (`configs/norm_stats.json`):

* **Classes (0–9):** `box turtle`, `peacock`, `Leonberg`, `Newfoundland`, `howler monkey`, `fire engine`, `milk can`, `snowplow`, `toilet seat`, `geyser`
* **Splits:** `11,517` TRAIN · `1,151` TRAIN (10% stratified subset) · `1,280` VAL · `500` TEST (50/class, evaluated once at the end)
* **Full breakdown:** [`results/table_1_1_dataset.csv`](results/table_1_1_dataset.csv) and [`results/figures/fig1_class_samples.png`](results/figures/fig1_class_samples.png)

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
* **Pre-Run Predictions:** [`results/predictions.md`](results/predictions.md)
* **TEST Confusion Matrix & Most Confused Pair:** [`results/figures/fig5_confusion_matrix.png`](results/figures/fig5_confusion_matrix.png) & [`results/figures/fig5b_confused_pair.png`](results/figures/fig5b_confused_pair.png)

---

## Quickstart & Verification

### 1. Environment Setup
```bash
python -m venv .venv
# Windows (Git Bash): source .venv/Scripts/activate
# Linux/macOS:        source .venv/bin/activate
pip install torch torchvision pyyaml numpy pandas scikit-learn matplotlib pillow pytest umap-learn

Place `dataset_64x64.npz` (from the shared Drive) at `data/dataset_64x64.npz`.

### 2. Run Full Unit Test Suite (37 Tests)
```bash
python -m pytest -v
```

### 3. Reproduce Any Checkpoint Live (SHA-256 Verified)
`src/eval_checkpoint.py` verifies the checkpoint's SHA-256 against `results/checkpoints.csv` and evaluates it on `val` or `test`:

```bash
# Autoencoder (Step 2)
python -m src.eval_checkpoint --checkpoint /path/to/run3_latent128/last_ckpt.pt --split val --model-type autoencoder --latent-dim 128

# Frozen Probe / Fine-Tuned AE / Supervised Baseline (Step 4)
python -m src.eval_checkpoint --checkpoint /path/to/best_ckpt.pt --split val

# Pretrained ResNet-18 Reference (automatically applies 224x224 resize + ImageNet norm)
python -m src.eval_checkpoint --checkpoint /path/to/c4_resnet18_100_224_lr1e-4_wd1e-2/best_ckpt.pt --split test
```

### 4. Fair-Comparison Training Protocol (Step 4)
All from-scratch classifiers (1a, 1b, 2, 3) share the exact same contract:
* **Backbone & Head:** `EncoderClassifier(ConvEncoder(latent_dim=128), LinearProbe(128, 10))` (`1,215,818` params)
* **Input & Augmentations:** `[0, 1]` float RGB (`normalize=False`), `RandomCrop(64, padding=4, padding_mode="reflect")` + `RandomHorizontalFlip(p=0.5)`
* **Budget:** `batch_size=128`, `max_steps=3000`, `eval_every_steps=100`, `early_stop_patience=5` on VAL Macro-F1, `low_label_seeds=[42, 123, 456]`

```bash
# Step 4A (Probes & Fine-Tuning)
python -m src.train_classifier --run-id c2_finetune_100 --mode finetune --ae-ckpt /path/to/run3_latent128/last_ckpt.pt --label-fraction 1.0 --seed 42 --lr 1e-3

# Step 4B (Supervised Baseline & ResNet-18 Reference)
python -m src.train_supervised_baseline --run-id c3_sup_100 --label-fraction 1.0 --seed 42 --lr 3e-4 --weight-decay 1e-2
python -m src.train_resnet_ref --run-id c4_resnet18_100_224 --input-size 224 --seed 42 --lr 1e-4 --weight-decay 1e-2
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
├── docs/                    # Step 3 latent-space analysis report
├── notebooks/               # Colab training/evaluation notebooks
├── results/
│   ├── figures/             # Figs. 1–5 and git_weekly_commits.png
│   ├── runs/                # Per-run JSON logs (metrics, time, peak VRAM, config)
│   ├── tables/              # Tables 1.2, 1.3, 1.4 and trial summaries
│   ├── checkpoints.csv      # SHA-256 registry for all Drive checkpoints
│   ├── git_contributions.csv
│   ├── predictions.md       # Pre-run hypotheses (Steps 2, 4A, 4B)
│   └── table_1_1_dataset.csv
├── src/                     # Data, models, training, analysis, tracking, eval_checkpoint.py
└── tests/                   # 37 pytest unit tests across Steps 1–4
```
