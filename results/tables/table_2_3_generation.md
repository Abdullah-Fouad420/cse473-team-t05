# Table 2.3: Generation Comparison (M1 ConvVAE vs. Step 4 VAE-GAN)

| model | latent_dim | val_mse_0_1 | val_mae_0_1 | train_time_sec | fid_5000 | classifier_agreement_pct | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 ConvVAE (vae_run5_beta4, beta=4.0) | 128 | 0.021764 | 0.110584 | M1 baseline | 325.23 | 14.10 | Carried-over M1 winner (no adversarial loss) |
| Step 4 VAE-GAN (vaegan_stable_sn_ttur) | 128 | 0.021748 | 0.110942 | 198.79 | 280.21 | pending Step 2/3 | From-scratch SN Discriminator, LS=0.1, TTUR, lambda=5.0 |

- Documented failed discriminator runs (0): none
- Lower-FID generator for Step 5: **`vaegan`**
