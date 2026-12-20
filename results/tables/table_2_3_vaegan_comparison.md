# Table 2.3 — Generation Comparison: M1 VAE vs. Step 4 VAE-GAN

| Model | Latent `d` | VAL MSE `[0,1]` | VAL MAE `[0,1]` | VAL PSNR (dB) | Train Time (s) | FID (5k) | Cls. Agreement | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| M1 ConvVAE (vae_run5_beta4, β=4.0) | 128 | 0.021871 | 0.110782 | 16.60 | M1 baseline | pending Step 3 eval_gen.py | pending Step 2 Best Classifier | Carried-over M1 winner (no adversarial loss) |
| Step 4 VAE-GAN (stable_sn_ttur) | 128 | 0.021748 | 0.110942 | 16.63 | 198.79 | pending Step 3 eval_gen.py | pending Step 2 Best Classifier | From-scratch SN Discriminator, LS=0.1, TTUR, λ=5.0 |
