# Table 1.4A: Step 4A Classifier Summary (Pre-Trained AE `run3_latent128`)

| Model | Labels | Seeds | Trainable Params | VAL Macro-F1 (%) | VAL Acc (%) | TEST Macro-F1 (%) | TEST Acc (%) | Avg Time (s) | Peak VRAM (MB) | Inf (ms/img) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Classifier 1a: Frozen Linear (100%) | 100% | 1 (42) | 1,290 | 44.74 | 45.47 | 48.16 | 49.20 | 11.3 | 22.1 | 0.7446 |
| Classifier 1b: Frozen MLP (100%) | 100% | 1 (42) | 35,594 | 53.14 | 53.36 | 54.20 | 54.80 | 6.4 | 22.8 | 0.2135 |
| Classifier 2: Fine-Tuned AE (100%) | 100% | 1 (42) | 1,215,818 | 75.77 | 76.17 | 76.68 | 77.40 | 201.9 | 208.2 | 0.1636 |
| Classifier 1a: Frozen Linear (10%) | 10% | 3 (42, 123, 456) | 1,290 | 34.97 ± 0.80 | 35.76 ± 0.72 | 38.50 ± 1.35 | 39.27 ± 1.33 | 6.3 | 22.1 | 0.1585 |
| Classifier 2: Fine-Tuned AE (10%) | 10% | 3 (42, 123, 456) | 1,215,818 | 60.46 ± 0.59 | 61.09 ± 0.56 | 58.94 ± 0.29 | 59.93 ± 0.31 | 118.2 | 208.2 | 0.1590 |
