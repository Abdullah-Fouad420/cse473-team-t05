# Step 2 predictions: convolutional autoencoder (committed before Run 1)

**Author:** Youssef Michel Ibrahim Ghabrial
**Dataset:** `dataset_64x64.npz` (SHA-256 `00f59c6191e2a799df8da5a2955e9c25938e541a543d1578c6ee4967e003904a`):
11,517 TRAIN and 1,280 VAL images, 64 × 64 RGB, 10 classes (Team T05 card). TEST is never used here.

## 1. Default settings and why

| Setting | Value | Why |
|---|---|---|
| Latent size `d` | 64 | 12,288 → 64 numbers (192:1, or 48:1 in bytes, uint8 vs float32). Tight enough to force a compact code, but wide enough to keep object contours. |
| Architecture | 3 stride-2 convs (32/64/128, k=4, p=1) → 8×8×128 → Linear → d, mirrored with transposed convs | Weight sharing gives 1,388,227 parameters at d = 64, against ~25.7M for a dense AE. k=4/s=2 halves the size exactly, and since k is divisible by s the transposed convs avoid checkerboard artifacts. |
| Normalisation and activation | BatchNorm + LeakyReLU(0.2) in the encoder, BatchNorm + ReLU in the decoder, no activation on z | Stable training at lr 1e-3. A signed z keeps the full code for the probes and traversals. |
| Reconstruction loss | MSE, mean per pixel | Negative log-likelihood of a fixed-variance Gaussian decoder. Taking the mean keeps the loss scale the same in every run. |
| Output | Sigmoid, pixels scaled to [0, 1] (uint8 / 255) | Matches the target range exactly. |
| Optimiser | Adam, lr = 1e-3, betas (0.9, 0.999), no weight decay | Converges reliably from scratch without learning-rate tuning, and we have no trial budget for that. |
| Batch size | 128 | ⌈11,517 / 128⌉ = 90 steps per epoch. Fits easily on a T4. |
| Epochs | 30, the same for every run | An identical budget means the differences come only from the one setting changed. Metrics are reported at the final epoch. |
| Seed | 42 | Separate generators for shuffling and for noise, so Run 4 sees exactly the same batches as Run 1. |
| Noise (Run 4 only) | Gaussian σ = 0.1, clamped to [0, 1], on the input only; the target stays clean | About 10% of the pixel range. It corrupts pixel-level detail but keeps the coarse shapes. |

## 2. Reconstruction MSE across latent sizes (Runs 1–3: d = 64, 32, 128)

* **Prediction:** clean VAL MSE falls as d grows (128 < 64 < 32), with **diminishing returns**. Going from d = 32 to 64 lowers VAL MSE by about **20–35%**. Going from 64 to 128 gives a smaller drop of about **10–18%**. d = 128 rebuilds look visibly sharper.
* **Why:** the first dimensions capture the dominant global shape and colour layout. Extra dimensions mostly refine high-frequency texture, which carries less of the total pixel variance.

## 3. Denoising (Run 4: d = 64, σ = 0.1) vs Run 1

* **Prediction:** on clean VAL images, Run 4's MSE is **within ~10% of Run 1** (likely 2–8% higher), and its fixed linear probe scores **+1.5 to +3.0 points higher VAL macro-F1**.
* **Why:** noisy inputs stop the encoder spending its bottleneck on pixel-level jitter, which pushes it to encode more stable object structure.

## 4. Training time and peak GPU memory

* **Prediction:** peak GPU memory differs by **less than 5%** across the four runs, even though the parameter count goes 863,907 (d=32) → 1,388,227 (d=64) → 2,436,867 (d=128). Training time also differs by **less than 5%** across d. Run 4's on-GPU noise and clamp add **under 3%**.
* **Why:** peak memory is dominated by the conv activations of a 128-image batch, not by the ~6 MB difference in bottleneck weights (plus Adam state). Element-wise noise is negligible next to the convolutions.

## 5. Selection criterion (VAL only)

Fit a `StandardScaler` on frozen TRAIN latents z and train a fixed logistic-regression probe (`C=1.0`, `solver="lbfgs"`, `max_iter=1000`, `random_state=42`) on TRAIN. Score **macro-F1 on VAL**. The run with the **highest VAL macro-F1** wins. If two runs are within **1.0 point**, the run with the **lower clean VAL MSE** wins.

**Why:** choosing by MSE alone automatically favours d = 128, because a wider bottleneck keeps more detail. The encoder is reused for latent analysis and classification, so the criterion should measure how useful the code is. Macro-F1 also weighs the smaller class 6 (milk can: 987 TRAIN / 110 VAL) equally with the others.
