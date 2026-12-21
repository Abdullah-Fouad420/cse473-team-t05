# Table 2.3 — Generation Comparison: M1 VAE vs. Step 4 VAE-GAN

| Model | Latent `d` | VAL MSE `[0,1]` | VAL MAE `[0,1]` | VAL PSNR (dB) | Train Time (s) | FID (5k, class-cond) | Cls. Agreement (%) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| M1 ConvVAE (vae_run5_beta4, β=4.0) | 128 | 0.021764 | 0.110584 | 16.62 | M1 baseline | 325.23 | 14.1 | Carried-over M1 winner (no adversarial loss; uncond FID=329.50) |
| **Step 4 VAE-GAN (stable_sn_ttur)** | 128 | 0.021749 | 0.110944 | 16.63 | 198.79 | **280.21** | pending Step 2 Best Classifier ckpt | From-scratch SN Discriminator, LS=0.1, TTUR, λ=5.0 (**LOWER FID: −45.02**; uncond FID=282.14; **selected for Step 5**) |

- FID computed with `torchmetrics FrechetInceptionDistance(2048)` on 5,000 generated class-conditional images (Ledoit-Wolf covariance on TRAIN `μ`) vs. 11,517 TRAIN reals (`seed=42`).
- Documented failed discriminator runs: `vaegan_fail_d_dominance`, `vaegan_fail_high_lambda`.
