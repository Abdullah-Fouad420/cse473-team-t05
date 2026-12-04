| Run | Change | d | σ | Params | Epochs | VAL MSE | VAL PSNR (dB) | Probe VAL macro-F1 (%) | Probe VAL acc (%) | Train time (min) | Peak GPU (MB) | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run1_default | default (d=64) | 64 | 0.0 | 1,388,227 | 30 | 0.015295 | 18.15 | 45.35 | 46.72 | 0.86 | 563.6 |  |
| run2_latent32 | latent size 32 | 32 | 0.0 | 863,907 | 30 | 0.019304 | 17.14 | 44.56 | 45.7 | 0.89 | 555.2 |  |
| run3_latent128 | latent size 128 | 128 | 0.0 | 2,436,867 | 30 | 0.011718 | 19.31 | 46.88 | 48.05 | 0.93 | 580.2 | yes |
| run4_denoise | denoising (sigma=0.1) | 64 | 0.1 | 1,388,227 | 30 | 0.015328 | 18.15 | 45.69 | 47.03 | 0.92 | 569.3 |  |
