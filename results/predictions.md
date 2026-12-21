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

---

# Step 4A predictions: 10% label-efficiency study (committed before 10% runs)

**Author:** Amr (Team T05 — Step 4A)  
**Pre-trained backbone:** Michelle's winning Step 2 Autoencoder (`run3_latent128`, `latent_dim=128`, SHA-256 `87421f17259b02d941f54bd0238685efd3a3bde0e340aae2e84e977f40705177`).  
**100%-label VAL winners (locked hyperparameters reused unchanged at 10%):**
- **Classifier 1a (`frozen_linear`):** `lr=3e-4`, `weight_decay=1e-4` (`VAL Macro-F1 = 44.74%`, `VAL Acc = 45.47%`)
- **Classifier 1b (`frozen_mlp`, 100% only):** `hidden_dim=256`, `lr=1e-3`, `dropout=0.4`, `weight_decay=1e-4` (`VAL Macro-F1 = 53.14%`, `VAL Acc = 53.36%`)
- **Classifier 2 (`finetune`):** `lr=1e-3`, `encoder_lr_mult=1.0`, `weight_decay=1e-4` (`VAL Macro-F1 = 75.77%`, `VAL Acc = 76.17%`)

## 1. Frozen Linear Probe at 10% labels (`frozen_linear`, seeds 42 / 123 / 456)
* **Prediction:** `VAL Macro-F1` drops only mildly relative to 100% labels — landing around **38–42%** (a drop of **~3–7 points**) with low variance across seeds (**SD ≤ 1.5 points**).
* **Why:** With only `1,290` trainable weights on fixed 128-D latents (which already absorbed all 11,517 unlabeled images during Step 2), a linear head has very low overfitting capacity even on 1,151 labeled images (~115/class).

## 2. End-to-End Fine-Tuned AE at 10% labels (`finetune`, seeds 42 / 123 / 456)
* **Prediction:** `VAL Macro-F1` drops noticeably from 75.77% down to roughly **50–58%** (a drop of **~18–25 points**), with moderate seed variance (**SD ~ 1.5–3.0 points**), yet still decisively outperforms the 10% frozen linear probe by **+10 to +16 points** — and should also outperform a same-architecture CNN trained from random scratch (Habib's Classifier 3) at 10% labels.
* **Why:** Fine-tuning updates all `1,215,818` parameters; with only 1,151 labeled images and the same 3,000-step budget, the encoder will overfit faster and trigger early stopping earlier than at 100% labels. However, starting from Michelle's pre-trained edge/texture filters plus shared `RandomCrop`/`RandomHorizontalFlip` augmentations prevents early collapse and gives a strong head start over random initialization.

## 3. Generalization from VAL to TEST
* **Prediction:** For all final winning models, `TEST Macro-F1` (500 images) will track within **±3–4 points** of `VAL Macro-F1` (1,280 images), with the ranking strictly preserved: `finetune (100%) > finetune (10%) ≈ frozen_mlp (100%) > frozen_linear (100%) > frozen_linear (10%)`.


---

# Step 4B predictions: Supervised Baseline, Pretrained ResNet-18 & Label Efficiency (committed before Step 4B runs)

**Author:** Habib (Team T05 — Step 4B)  
**Shared Parity Contract (with Amr's Classifier 2):** `ConvEncoder(latent_dim=128, channels=[32, 64, 128])` + `LinearProbe(128, 10)` (`1,215,818` trainable params), `[0, 1]` scale (`normalize=False`), `RandomCrop(64, padding=4, reflect) + RandomHorizontalFlip(0.5)`, `batch_size=128`, `max_steps=3000`, `eval_every_steps=100`, `early_stop_patience=5` on VAL Macro-F1.

## 1. Classifier 3: Supervised Baseline (random Kaiming init, 100% labels)
* **Prediction:** Best `VAL Macro-F1` will reach roughly **68–74%**, trailing or slightly below Amr's Fine-Tuned AE (`75.77%` VAL / `76.68%` TEST).
* **Why:** Classifier 3 starts from random Kaiming weights and must learn all edge/texture filters and semantic boundaries from scratch inside the same 3,000-step budget, whereas Classifier 2 begins with Michelle's already-structured AE features.

## 2. Classifier 3 at 10% labels (seeds 42 / 123 / 456, unchanged settings)
* **Prediction:** `VAL Macro-F1` will drop sharply to roughly **45–55%** with larger seed variance (**SD ~ 1.5–3.0 points**), falling behind Amr's 10% Fine-Tuned AE (`60.46 ± 0.59%` VAL / `58.94 ± 0.29%` TEST) by a statistically significant margin (`|mean_A - mean_B| > max(SD_A, SD_B)`).
* **Why:** With only ~1,151 labeled training images (~115/class) and `1,215,818` random parameters, a supervised-only CNN memorizes/overfits the small subset quickly and stops early before learning generalizable low-level filters, whereas the AE encoder already saw all 11,517 unlabeled images in Step 2.

## 3. Classifier 4: ImageNet-1k Pretrained ResNet-18 (100% labels, TEST-only comparison)
* **Prediction:** Leaked `VAL Macro-F1` will exceed **92%** (artificially inflated because ILSVRC-2012 pretraining included our TRAIN and VAL images), while honest `TEST Macro-F1` at `224×224` will sit around **86–93%** as our upper reference ceiling—outperforming native `64×64` ResNet-18 by roughly **+3–8 points** at the cost of significantly higher peak GPU VRAM and inference latency (`ms/img`).
* **Why:** Upsampling `64×64 → 224×224` matches ResNet-18's native receptive-field scale (`7×7` feature map before GAP instead of `2×2` at `64×64`), preserving fine-grained class cues.

## 4. Fig. 5: TEST Confusion Matrix & Most Confused Class Pair
* **Prediction:** Excluding ResNet-18, Amr's Fine-Tuned AE (`75.77%` VAL Macro-F1) is expected to remain the best non-pretrained model for Fig. 5, and the most confused class pair on TEST will be **`Leonberg` (class 2) vs. `Newfoundland` (class 3)** (with **`fire engine` (class 5) vs. `snowplow` (class 7)** as a secondary candidate).
* **Why:** At `64×64` resolution, `Leonberg` and `Newfoundland` share nearly identical giant, long-haired working-dog silhouettes, floppy ears, bushy tails, and outdoor grassy/snowy backgrounds.


---

# Milestone 2 — Step 4 predictions: Convolutional VAE-GAN (committed before training)

**Author:** Abdulrhman M. Abdulkhalek (Khalifa — Team T05, Step 4)  
**Branch:** `feat/m2-step4-vaegan`  
**Carried-Over M1 VAE Checkpoint:** `vae_run5_beta4` (`latent_dim=128`, `beta=4.0`, `checkpoints/vae/vae_run5_beta4/last_ckpt.pt`, SHA-256 `0bdbc2bddeed38c393acd05a369d880236d9c48e05c8775bed8fd0af4d22dce1`).  
**Justification:** `vae_run5_beta4` is Team T05's official M1 VAE selection winner (`results/vae/vae_selection.json`), achieving the highest linear-probe `VAL Macro-F1 = 51.69%`, `VAL MSE = 0.021871` (`PSNR = 16.601 dB`), `KL = 23.4367`, and `116 / 128` active latent units. Carrying this exact checkpoint forward guarantees consistency across Steps 3, 4, and 5.

## 1. Failure Modes Without Stabilization
* **Early Discriminator Dominance (`fail_d_dominance`):** With no spectral normalization, no label smoothing, and an aggressive discriminator learning rate (`lr_d = 1e-3 > lr_g = 2e-4`), the CNN discriminator will rapidly separate real `64x64` TRAIN images from slightly blurry VAE reconstructions. We predict `D_loss -> 0`, `P(real) -> 1.0`, and `P(fake) -> 0.0` within the first 2–3 epochs, starving the generator of useful gradients.
* **High-`lambda` Adversarial Instability (`fail_high_lambda`):** Setting `lambda_adv = 50.0` with no warmup and equal LRs (`5e-4`) will overwhelm the reconstruction + KL terms, causing oscillating `D_loss`/`G_loss` and degraded VAL reconstruction MSE.

## 2. Stabilized VAE-GAN (`stable_sn_ttur`)
* **Stabilization Path:** Spectral normalization on all `Conv2d`/`Linear` layers of `ConvDiscriminator`, one-sided label smoothing (`0.9` for real targets), Two Time-Scale Update Rule (TTUR: `lr_g = 2e-4`, `lr_d = 1e-4`), and a 5-epoch linear warmup of `lambda_adv` from `0 -> 5.0`. Strictly **zero** pretrained networks in any loss (no VGG perceptual loss, no LPIPS).
* **Prediction:** `D_loss` will stay healthy and non-zero throughout all 20 epochs (roughly `0.4–1.4`), with `P(real)` and `P(fake)` remaining well-separated without collapsing to `1.0`/`0.0`.
* **VAE vs. VAE-GAN Trade-off:** Because adversarial loss penalizes blurriness rather than strict per-pixel L2 error, we predict the stabilized VAE-GAN will have **slightly higher VAL per-pixel MSE** than the M1 VAE (`0.021871`), while producing **visibly sharper edges/textures** in side-by-side VAL reconstructions (Fig. 5) and class-conditional samples (Fig. 4).
# Milestone 2 — Step 1 predictions: Three Classifiers from Scratch (committed before Step 1 runs)

**Author:** Amr Hisham Nagy (2300355 — Team T05, Milestone 2 Step 1)  
**Branch:** `feat/m2-step1-classifiers`  
**Shared Setup (locked across all 3 architectures):** `dataset_64x64.npz` (`11,517` TRAIN / `1,280` VAL / `500` TEST, 10 classes), TRAIN-only z-score normalization (`configs/norm_stats.json`, `normalize=True`), M1 augmentations (`RandomCrop(64, padding=4, reflect)` + `RandomHorizontalFlip(p=0.5)`), `batch_size=128`, `max_steps=3000`, `eval_every_steps=100`, `early_stop_patience=5` on `VAL Macro-F1`, `AdamW` + linear warmup (`150` steps) + cosine decay, **zero pretrained weights**, strictly `<= 4` trials per architecture (`12` runs max).  
**M1 VAE Carry-Over Note (for Steps 3–5):** Step 1 does not train or modify any VAE checkpoints; Team T05's locked M1 `d=128` Convolutional VAE checkpoint (`vae_run5_beta4`, `beta=4.0`, SHA-256 `0bdbc2bddeed38c393acd05a369d880236d9c48e05c8775bed8fd0af4d22dce1`) remains untouched for Steps 3, 4, and 5.

## 1. Expected Ranking Across the 3 From-Scratch Architectures (100% Labels, VAL Macro-F1)
* **Predicted Ranking:** **`SmallResNet` (1st) > `SmallMobileNetV2` (2nd) > `SmallViT` (3rd)**
* **Predicted VAL / TEST Macro-F1 Ranges:**
  1. **`SmallResNet` (~2.80M params):** **`80–85%`** VAL Macro-F1 (`~80–86%` TEST), beating M1's plain 3-conv Supervised Baseline (`74.88%` VAL / `77.31%` TEST) and M1 Fine-Tuned AE (`75.77%` VAL / `76.68%` TEST) by **+5 to +9 points**, while remaining below ImageNet-pretrained ResNet-18 (`96.61%` TEST).
  2. **`SmallMobileNetV2` (~0.97M params):** **`75–81%`** VAL Macro-F1 (`~75–82%` TEST) — trailing `SmallResNet` by **~2–5 points**, while using **~3× fewer parameters** and lower peak VRAM.
  3. **`SmallViT` (~2.72M params, 8×8 patches = 64 tokens, 6 layers):** **`58–68%`** VAL Macro-F1 (`~58–68%` TEST) — clearly trailing both CNNs by **10–20 points** despite matching `SmallResNet`'s parameter budget.

## 2. Architectural Reasoning
* **Why `SmallResNet` wins on 11,517 `64×64` images:** Standard `3×3` convolutions bring strong spatial inductive biases (translation equivariance + local edge/texture hierarchies), and the `3×3` stride-1 stem preserves full `64×64` spatial detail (avoiding the `7×7` stride-2 + maxpool collapse that hurt native `64×64` ResNet-18 in M1). Skip connections across 4 residual stages (`32 -> 64 -> 128 -> 256`, ending at `8×8`) allow smooth gradient flow within 3,000 steps without overfitting.
* **Why `SmallMobileNetV2` places 2nd with the best efficiency:** Depthwise-separable inverted residual (`MBConv`) blocks keep the convolutional inductive bias at ~1/3 the parameter count, giving strong accuracy per parameter, though slightly lower representational capacity than dense `3×3` residual blocks on fine-grained classes like `Leonberg` vs. `Newfoundland`.
* **Why `SmallViT` lags from scratch at 11.5k images:** Vision Transformers lack built-in locality and translation equivariance; with only 11,517 training images, light M1 augmentation (crop + flip only, no Mixup/CutMix/RandAugment), and 3,000 optimizer steps, global self-attention over 64 `8×8` patches overfits faster and requires much more data/steps to match CNNs from scratch.

---

# Milestone 2 — Step 2 predictions: Five Optimisers Study + From-Scratch AdamW (committed before any Step 2 runs)

**Author:** Abdullah Fouad (Team T05 — Milestone 2 Step 2)  
**Branch:** `feat/m2-step2-optimisers`  
**Locked Architecture (Amr's Step 1 Winner):** `SmallResNet` (`build_m2_classifier("small_resnet", num_classes=10, dropout=0.2)`, `2,797,610` params, random Kaiming init from scratch, zero pretrained weights; Step 1 benchmark: `90.14%` VAL Macro-F1 / `90.23%` VAL Acc / `89.97%` TEST Macro-F1 / `90.00%` TEST Acc with `AdamW`, `lr=3e-3`, `wd=2e-2`).  
**Locked Training Contract (held identical across all 15 sweep runs + 2 extra seeds):** `dataset_64x64.npz` (`11,517` TRAIN / `1,280` VAL / `500` TEST, 100% labels; zero TEST access during training/selection), TRAIN-only z-score normalization (`configs/norm_stats.json`, `normalize=True`), `RandomCrop(64, padding=4, padding_mode="reflect")` + `RandomHorizontalFlip(p=0.5)`, `batch_size=128`, `max_steps=3000`, `eval_every_steps=100`, `early_stop_patience=5` on `VAL Macro-F1`, linear warmup (`150` steps) + cosine decay (`min_lr_ratio=1e-3`), `grad_clip_norm=1.0`, `seed=42` for the 15-run sweep and `seeds=[42, 123, 456]` for the single winning `(optimiser, lr)` setting.  
**Sweep Grid (5 PyTorch library optimisers × 3 evenly log-spaced LRs, strict library defaults logged):**
- `SGD + Nesterov` (`momentum=0.9, nesterov=True, dampening=0, weight_decay=0.0`): `lr ∈ {1e-2, 3e-2, 1e-1}`
- `RMSprop` (`alpha=0.99, eps=1e-8, momentum=0.0, weight_decay=0.0, centered=False`): `lr ∈ {3e-4, 1e-3, 3e-3}`
- `Adam` (`betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False`): `lr ∈ {1e-3, 3e-3, 1e-2}`
- `NAdam` (`betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, momentum_decay=0.004`): `lr ∈ {1e-3, 3e-3, 1e-2}`
- `AdamW` (`betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False`): `lr ∈ {1e-3, 3e-3, 1e-2}`

## 1. Predicted Best Optimiser by VAL Macro-F1
* **Predicted Winner:** **`AdamW`** (at `lr = 3e-3`, with PyTorch's default decoupled `weight_decay = 0.01`), achieving **`~89.5–90.8%` VAL Macro-F1** (3-seed mean `~89.8% ± 0.4–0.8%`, and single-run `TEST Macro-F1` tracking within `±1.5` points of VAL).
* **Predicted Overall Ranking (best setting of each optimiser by VAL Macro-F1):**
  `AdamW (1st, ~89.5–90.8%) > NAdam (2nd, ~88.5–89.8%) ≈ Adam (3rd, ~88.0–89.5%) > SGD+Nesterov (4th, ~87.0–89.0%) > RMSprop (5th, ~85.5–88.0%)`
* **Why:** Unlike `Adam`, `NAdam`, `RMSprop`, and `SGD` (whose PyTorch library defaults all have `weight_decay=0.0`), `AdamW` applies **decoupled weight decay (`0.01`)** directly to weights rather than mixing it into adaptive gradient moments. On a 2.8M-parameter `SmallResNet` trained on only 11,517 images for 33 epochs (~3,000 steps), decoupled weight decay regularizes the convolutional weights cleanly without distorting BatchNorm/adaptive step scaling, directly matching Amr's Step 1 observation where higher weight decay improved `SmallResNet` VAL F1 from `88.69%` (`wd=1e-4`) to `89.56%` (`wd=1e-2`) and `90.14%` (`wd=2e-2`). `NAdam` adds Nesterov look-ahead to Adam's first moment, giving a slight edge or tie over plain `Adam`. `SGD + Nesterov` (with `wd=0.0`) generalizes well once converged, but under a strict 3,000-step budget with `grad_clip_norm=1.0`, it may trail `AdamW` slightly. `RMSprop` (default `momentum=0.0`, no bias correction) lacks first-moment smoothing and tends to produce noisier late-stage validation accuracy.

## 2. Predicted Fastest to 90% of Own Best VAL Accuracy
* **Predicted Fastest:** **`NAdam`** or **`AdamW` / `Adam`** (specifically `NAdam` at `lr = 3e-3` or `AdamW` at `lr = 3e-3`), reaching 90% of their own best VAL accuracy in roughly **`900–1,300` steps** (vs. **`1,200–1,600` steps** for `RMSprop` and **`1,400–2,000` steps** for `SGD + Nesterov`).
* **Why:** Adaptive per-parameter step scaling ($\propto \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$) immediately equalizes update magnitudes across early `3×3` conv layers and the randomly initialized `fc` head (`std=0.01`), accelerating early feature formation. `NAdam`'s Nesterov look-ahead dampens oscillations along high-curvature directions slightly earlier than standard `Adam`. By contrast, `SGD + Nesterov` uses a single global scalar LR and has its large initial gradient norms capped by `grad_clip_norm=1.0`, resulting in slower early climb before catching up in the second half of the cosine schedule.

## 3. Predicted Learning-Rate Sensitivity Across the 3 Log-Spaced LRs
* **Most LR-Sensitive:** **`RMSprop`** and **`SGD + Nesterov`** (steepest drop-off away from their best LR, with a spread of `~4–12+` VAL accuracy points across their 3 LRs).
  * *Why:* `RMSprop` has no momentum averaging and no early-step bias correction, so `3e-3` can overshoot while `3e-4` under-converges within 3,000 steps. `SGD + Nesterov` lacks per-parameter variance normalization, so `1e-2` will noticeably under-train in 3,000 steps while `1e-1` operates near the stability boundary.
* **Least LR-Sensitive (Widest Productive Basin):** **`AdamW`** and **`Adam` / `NAdam`** between `1e-3` and `3e-3` (small spread of `~0.5–1.5` points between `1e-3` and `3e-3`), followed by a clear drop-off (or oscillation/degradation of `~3–10` points) at `1e-2`.
  * *Why:* Adaptive second-moment normalization (`1 / sqrt(v_hat)`) makes effective update step sizes scale-invariant to gradient magnitudes across `1e-3` and `3e-3`, aided by BatchNorm and 150-step warmup, until `1e-2` exceeds the curvature stability limit of the `64×64` ResNet.




# Milestone 2 — Step 3 prediction: New Images from the VAE Decoder (commit BEFORE running run_step3.py)

**Author:** Youssef Michel Ibrahim (2300669) · **Branch:** `feat/m2-step3-generation`
**Carried-over VAE:** `vae_run5_beta4` (beta=4.0, d=128, SHA-256 `0bdbc2bd…d22dce1`), frozen, no new training.
**Why beta=4.0:** M1 winner on VAL probe F1 (51.69%); aggregate posterior closest to N(0,I) (latent norm 4.6±1.2 vs sqrt(128)=11.3); best M1 prior-sampling result (nearest-VAL distance 10.9 vs 42.2 for the AE). Same checkpoint as Step 4's baseline, so Steps 3/4/5 stay consistent.

1. **N(0,I) vs fitted Gaussian (Fig. 3):** fitted-Gaussian samples will look more varied and natural (lower FID) than N(0,I) samples, because beta=4 leaves 12 collapsed dims and the aggregate posterior is not exactly N(0,I). Expect both to be blurry (PSNR 16.6 dB model).
2. **FID:** class-conditional Ledoit-Wolf FID will be close to unconditional full-covariance FID (within ~10%); both clearly better than the N(0,I) baseline. Absolute values will be high (blurry 64x64, Inception on upsampled images).
3. **Covariance:** Ledoit-Wolf per class beats diagonal on agreement (diagonal discards the strong inter-dimension correlations seen in M1, ||Corr-I||_F = 24.5).
4. **Classifier agreement:** well above chance (10%) but modest (~35–60%): beta=4 reconstructions keep global palette/layout and lose texture, so palette-defined classes (geyser, snowplow) agree most; milk can / toilet seat / Leonberg-Newfoundland least, echoing M1 confusions.
5. **Copy check:** no near-exact copies (median nearest-TRAIN RMS pixel distance well above 0.05); samples are smooth blends, not memorised images.

---

# Milestone 2 — Step 5 predictions: Usefulness of Generated Images at 10% Labels (committed before Step 5 runs)

**Author:** Ali Mahmoud El-Desouky (Habib, 2300989 — Team T05, Milestone 2 Step 5)  
**Branch:** `feat/m2-step5-usefulness`  
**Locked Experimental Setup:**
- **Classifier:** Step 1 winner **`SmallResNet`** (`2,797,610` trainable params, `dropout=0.2`, `3×3` stride-1 stem + 4 residual stages) trained from random initialization with **Abdullah's winning Step 2 optimiser setting** (plugged in verbatim once Step 2 completes).
- **Training Parity:** Identical `max_steps=3000`, `batch_size=128`, `eval_every_steps=100`, `early_stop_patience=5` on `VAL Macro-F1`, TRAIN-only z-score normalization (`configs/norm_stats.json`), and shared M1 augmentations (`RandomCrop(64, padding=4, reflect)` + `RandomHorizontalFlip(p=0.5)`).
- **Generators (Table 2.3):** Carried-over M1 `ConvVAE` (`vae_run5_beta4`, `d=128`, `β=4.0`) vs. Step 4 `VAE-GAN` (`vaegan_stable_sn_ttur`, discriminator discarded). **Lower-FID generator from Table 2.3** (pending Step 3 `eval_gen.py`) will be selected and stated explicitly before launching Ratio 1.
- **Zero Label Leakage (Slide 37):** While the generator was trained **unlabeled** on 100% TRAIN (`11,517` images, allowed), the 10 per-class latent Gaussians used to generate synthetic images for **Ratio 1** are fitted **strictly on the labelled 10% encoder posterior means `μ`** (`train_10pct_indices`, `1,151` images; `~115`/class, `98` for `milk can`) using **Ledoit-Wolf shrinkage covariance** (with diagonal covariance also supported). The remaining 90% labels are never accessed.
- **Conditions & Seeds:** **Ratio 0** (`1,151` real 10% images only) vs. **Ratio 1** (`1,151` real + `1,151` generated, exact 1:1 per class = `2,302` images) × 3 seeds (`42, 123, 456`) = **6 runs**.
- **Decision Rule (Slide 38):** Report `mean ± sample SD` (`ddof=1`) across the 3 seeds on VAL and TEST; a difference is judged real **only** if `|mean_1 - mean_0| > max(SD_0, SD_1)`.

## 1. Prediction: `TIE (within seed noise)` or Slight `HARM`
* **Expected Outcome:** **`TIE (within seed noise)`** with a slight downward tilt (**`−0.5` to `−3.0` Macro-F1 points** for Ratio 1 vs. Ratio 0), i.e. **`HARM`** if synthetic blur pushes the gap past `max(SD_0, SD_1)`.
* **Predicted Metric Ranges (10% Labels, 3 Seeds):**
  - **Ratio 0 (10% real only, `SmallResNet`):** `~62–72%` VAL / TEST Macro-F1 (stronger than M1's plain 3-conv CNN `52.53%` at 10% labels thanks to residual skip connections + z-score normalization, though well below 100%-label `90.14%`).
  - **Ratio 1 (10% real + 1:1 synthetic):** `~60–71%` VAL / TEST Macro-F1.

## 2. Technical Reasoning
1. **Per-pixel blur vs. discriminative detail (`64×64`, `d=128`):** Both `vae_run5_beta4` (`VAL PSNR = 16.60 dB`, `VAL MSE = 0.021871`) and `vaegan_stable_sn_ttur` (`VAL PSNR = 16.63 dB`, `VAL MSE = 0.021748`) smooth high-frequency texture. For fine-grained pairs that dominate Team T05's error budget (`Leonberg` vs. `Newfoundland`, `fire engine` vs. `snowplow`), slightly blurry samples can blur class-defining edges rather than add genuine visual diversity.
2. **Small-sample latent estimation (`n_c < d`):** Under strict zero label leakage, each class Gaussian must be fitted from only `n_c ≈ 98–115` codes in `d = 128` dimensions. Ledoit-Wolf shrinkage guarantees positive-definite covariance matrices, but sampling in `128-D` from `~115` points still produces noisy/interpolated modes that can mix near class boundaries or slightly shift the empirical distribution.
3. **Regularization vs. domain shift at fixed `max_steps=3000`:** Doubling the effective dataset size with synthetic images acts as mild manifold-smoothing regularization and slows memorization of the 1,151 real images (which helps prevent early overfitting). However, because 50% of every minibatch comes from the decoder's distribution rather than real photographs — and the classifier already receives `RandomCrop + RandomHorizontalFlip` on real images — this regularization benefit is likely to be offset by the real-to-synthetic domain gap, resulting in either a statistical tie or a modest drop.
4. **Why VAE-GAN vs. VAE choice matters:** If Step 3's 5,000-image FID selects the sharper VAE-GAN over the M1 VAE, we expect Ratio 1's penalty (if any) to be smaller than it would be with smoother pure-VAE samples.
