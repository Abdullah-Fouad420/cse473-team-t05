# Table 2.4: Generated Images as Training Data at 10% Labels (Ratio 0 vs. Ratio 1)

| condition | ratio | num_seeds | n_real | n_generated | generator | val_acc_pct | val_macro_f1_pct | test_acc_pct | test_macro_f1_pct | run_ids |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10% Real Only | 0 | 3 | 1151 | 0 | none | 76.59 ± 0.97 | 76.27 ± 0.94 | 77.20 ± 0.40 | 76.71 ± 0.44 | m2_s5_r0_s42, m2_s5_r0_s123, m2_s5_r0_s456 |
| 10% Real + 1:1 Generated | 1 | 3 | 1151 | 1151 | vaegan_stable_sn_ttur | 68.52 ± 2.81 | 68.39 ± 2.49 | 68.00 ± 2.20 | 67.50 ± 1.85 | m2_s5_r1_s42, m2_s5_r1_s123, m2_s5_r1_s456 |

## Slide 38 3-Seed Significance Rule (`|mean_1 - mean_0| > max(SD_0, SD_1)`)

- Zero label leakage enforced: Ratio 1 per-class Gaussians fitted strictly on `train_10pct_indices`.
- **val_acc**: Ratio 0 = 76.59±0.97% vs. Ratio 1 = 68.52±2.81% | gap = 8.07 vs. max(SD) = 2.81 -> **HARM (real drop)**
- **val_macro_f1**: Ratio 0 = 76.27±0.94% vs. Ratio 1 = 68.39±2.49% | gap = 7.88 vs. max(SD) = 2.49 -> **HARM (real drop)**
- **test_acc**: Ratio 0 = 77.20±0.40% vs. Ratio 1 = 68.00±2.20% | gap = 9.20 vs. max(SD) = 2.20 -> **HARM (real drop)**
- **test_macro_f1**: Ratio 0 = 76.71±0.44% vs. Ratio 1 = 67.50±1.85% | gap = 9.21 vs. max(SD) = 1.85 -> **HARM (real drop)**
