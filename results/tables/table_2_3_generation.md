# Table 2.3: Generation Comparison (M1 ConvVAE vs. Step 4 VAE-GAN)

| model | latent_dim | val_mse_0_1 | val_mae_0_1 | train_time_sec | fid_5000 | classifier_agreement_pct | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 ConvVAE (vae_run5_beta4, beta=4.0) | 128 | 0.021871 | 0.110782 | 57.24 | 318.78 | 13.78 | Carried-over M1 winner (no adversarial loss) |
| Step 4 VAE-GAN (vaegan_stable_sn_ttur) | 128 | 0.021748 | 0.110942 | 198.79 | 280.21 | 11.68 | From-scratch SN Discriminator, LS=0.1, TTUR, lambda=5.0 |

- Documented failed discriminator runs (2): `vaegan_fail_d_dominance`, `vaegan_fail_high_lambda`
- Lower-FID generator for Step 5: **`vaegan`**
