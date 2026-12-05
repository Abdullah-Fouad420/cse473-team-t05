# Table 1.4: Label Efficiency (10% Labels Across 3 Seeds vs. 100% Labels)

| classifier | val_acc_100_pct | val_macro_f1_100_pct | test_acc_100_pct | test_macro_f1_100_pct | val_acc_10_pct | val_macro_f1_10_pct | test_acc_10_pct | test_macro_f1_10_pct | num_seeds_10pct | run_ids_10pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Classifier 1a: Frozen Linear | 45.47 | 44.74 | 49.20 | 48.16 | 35.76 ± 0.72 | 34.97 ± 0.80 | 39.27 ± 1.33 | 38.50 ± 1.35 | 3 | c1a_lin_10pct_s42, c1a_lin_10pct_s123, c1a_lin_10pct_s456 |
| Classifier 2: Fine-Tuned AE | 76.17 | 75.77 | 77.40 | 76.68 | 61.09 ± 0.56 | 60.46 ± 0.59 | 59.93 ± 0.31 | 58.94 ± 0.29 | 3 | c2_ft_10pct_s42, c2_ft_10pct_s123, c2_ft_10pct_s456 |
| Classifier 3: Supervised Baseline | 75.08 | 74.88 | 77.80 | 77.31 | 59.74 ± 1.38 | 59.33 ± 1.25 | 60.73 ± 1.03 | 59.90 ± 1.36 | 3 | c3_sup_10pct_s42, c3_sup_10pct_s123, c3_sup_10pct_s456 |

## Pairwise 3-Seed Significance Checks (`|mean_A - mean_B| > max(SD_A, SD_B)`)

- **Fine-Tuned AE vs Supervised Baseline (VAL Macro-F1)**: 60.46±0.59 vs 59.33±1.25 | gap=1.13 vs max_SD=1.25 -> **TIE (within seed noise)**
- **Fine-Tuned AE vs Supervised Baseline (TEST Macro-F1)**: 58.94±0.29 vs 59.90±1.36 | gap=0.96 vs max_SD=1.36 -> **TIE (within seed noise)**
- **Fine-Tuned AE vs Frozen Linear (VAL Macro-F1)**: 60.46±0.59 vs 34.97±0.80 | gap=25.49 vs max_SD=0.80 -> **REAL DIFFERENCE**
- **Fine-Tuned AE vs Frozen Linear (TEST Macro-F1)**: 58.94±0.29 vs 38.50±1.35 | gap=20.44 vs max_SD=1.35 -> **REAL DIFFERENCE**
- **Frozen Linear vs Supervised Baseline (VAL Macro-F1)**: 34.97±0.80 vs 59.33±1.25 | gap=24.36 vs max_SD=1.25 -> **REAL DIFFERENCE**
- **Frozen Linear vs Supervised Baseline (TEST Macro-F1)**: 38.50±1.35 vs 59.90±1.36 | gap=21.40 vs max_SD=1.36 -> **REAL DIFFERENCE**
