# Table 2.3 — Generation Comparison: M1 VAE vs. Step 4 VAE-GAN

| Model | Latent `d` | VAL MSE `[0,1]` | VAL MAE `[0,1]` | VAL PSNR (dB) | Train Time (s) | FID (5k, class-cond) | Cls. Agreement (%) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| M1 ConvVAE (vae_run5_beta4, β=4.0) | 128 | 0.021871 | 0.110782 | 16.60 | 57.24 | 318.78 | 13.78 | Carried-over M1 winner (SHA-256 0bdbc2bd...; no adv loss; uncond FID=324.77) |
| **Step 4 VAE-GAN (stable_sn_ttur)** | 128 | 0.021748 | 0.110942 | 16.63 | 198.79 | **280.21** | 11.68 | From-scratch SN Discriminator, LS=0.1, TTUR, λ=5.0 (LOWER FID: -38.57; uncond FID=282.14; selected for Step 5) |

- FID computed with `torchmetrics FrechetInceptionDistance(2048)` on 5,000 generated class-conditional images (Ledoit-Wolf covariance on TRAIN `μ`) vs. 11,517 TRAIN reals (`seed=42`).
- Classifier Agreement computed with Step 2 winning classifier (`m2_s2_nadam_lr3e-3_s42`, SHA-256 `52cb02d7...`) using TRAIN `configs/norm_stats.json` z-score normalization (`real_val_acc = 90.625%`).
- Documented failed discriminator runs (2): `vaegan_fail_d_dominance`, `vaegan_fail_high_lambda`.
