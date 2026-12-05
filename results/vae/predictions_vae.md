# Pre-Registered Predictions: ConvVAE vs. ConvAE (CSE473 Milestone 1)

**Author:** Abdulrhman Khalifa (Team T05 — `khalifa/vae-comparison` branch)  
**Written BEFORE running any VAE training experiments.**  
**Dataset:** `dataset_64x64.npz` (11,517 TRAIN, 1,280 VAL, 500 TEST, 64×64 RGB, 10 classes). TEST is locked until Step 4 final evaluation.

---

## 1. Step 2: 5-Run Controlled VAE Study Predictions

| Run | Change | `d` | `β` | Expected VAL MSE | Expected VAL KL (nats) | Expected Active Units |
|---|---|---|---|---|---|---|
| `vae_run1_default` | Default VAE (`d=64, β=1.0`) | 64 | 1.0 | ~0.019–0.023 (higher than AE `0.0153`) | ~40–65 | ~35–55 / 64 |
| `vae_run2_latent32` | Tighter bottleneck (`d=32`) | 32 | 1.0 | ~0.022–0.026 | ~30–50 | ~28–32 / 32 |
| `vae_run3_latent128` | Wider bottleneck (`d=128, β=1.0`) | 128 | 1.0 | ~0.017–0.021 | ~50–80 | ~45–80 / 128 |
| `vae_run4_beta025` | Low KL weight (`d=128, β=0.25`) | 128 | 0.25 | ~0.013–0.016 (approaches AE `0.0117`) | ~110–170 | ~90–125 / 128 |
| `vae_run5_beta4` | High KL weight (`d=128, β=4.0`) | 128 | 4.0 | ~0.025–0.032 (blurrier) | ~15–35 | ~15–35 / 128 |

**Selection Rule:** Choose the single winning VAE by **highest VAL linear-probe Macro-F1** (tie-break by lower clean VAL MSE) for Steps 3 and 4. We predict `vae_run4_beta025` or `vae_run3_latent128` will win.

---

## 2. Step 3: Latent Space & Generative Predictions (AE vs. VAE)
1. **Gaussianity & Correlation:** VAE `mu` will have near-zero mean, marginal std `< 1`, and much smaller off-diagonal correlation `||Corr(Z) - I||_F` than AE, because diagonal KL penalizes correlated/unbounded coordinates.
2. **Interpolations (Slide 23 & Slide 28):** Straight-line LERP in AE (`0.774×` norm collapse on `Newfoundland -> geyser`) cuts through empty interior holes; VAE LERP will stay closer to the high-density Gaussian ball with smoother, less washed-out midpoints.
3. **Prior Sampling:** Decoding `z ~ N(0, I_d)` will produce recognizable, coherent textures/colors from VAE, whereas AE will produce severe artifacts or saturated noise.

---

## 3. Step 4: Downstream Classification Predictions (AE vs. VAE)
- **Frozen Linear Probe (1a):** VAE (`β=0.25` or `1.0`) will match or slightly trail AE (`48.16%` TEST Macro-F1) if KL compression discards fine-grained class cues, or slightly beat it if Gaussian regularization reduces nuisance variance.
- **Fine-Tuned Encoder (2):** Both AE and VAE will converge to similar ~75–78% TEST Macro-F1 at 100% labels, with 10% label efficiency testing whether KL regularization helps low-label generalization.
