# Table 1.3: Milestone 1 Classifiers (100% Labels)

| classifier | winning_run_id | val_top1_acc_pct | val_macro_f1_pct | test_top1_acc_pct | test_macro_f1_pct | trainable_params | total_params | train_time_sec | peak_gpu_mb | inference_ms_per_img | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Classifier 1a: Frozen Linear | c1a_lin_100_lr3e-4_wd1e-4 | 45.47 | 44.74 | 49.20 | 48.16 | 1290 | 1215818 | 11.3 | 22.1 | 0.7446 | clean VAL selection |
| Classifier 1b: Frozen MLP | c1b_mlp_100_h256_lr1e-3_d0.4 | 53.36 | 53.14 | 54.80 | 54.20 | 35594 | 1250122 | 6.4 | 22.8 | 0.2135 | clean VAL selection |
| Classifier 2: Fine-Tuned AE | c2_ft_100_lr1e-3_m1.0_wd1e-4 | 76.17 | 75.77 | 77.40 | 76.68 | 1215818 | 1215818 | 201.9 | 208.2 | 0.1636 | clean VAL selection |
| Classifier 3: Supervised Baseline | c3_sup_100_lr3e-4_wd1e-2 | 75.08 | 74.88 | 77.80 | 77.31 | 1215818 | 1215818 | 235.7 | 129.7 | 0.0132 | clean VAL selection |
| Classifier 4: Pretrained ResNet-18 (Ref) | c4_resnet18_100_224_lr1e-4_wd1e-2 | 97.73 (leaked) | 97.73 (leaked) | 96.60 | 96.61 | 11181642 | 11181642 | 267.1 | 1716.0 | 0.4441 | VAL leaked (ImageNet pretrain, input=224x224) — compare on TEST only |

- Winning 100% hyperparameter trial per model selected strictly by highest VAL Macro-F1.
- Classifier 4 (Pretrained ResNet-18) was pretrained on ILSVRC-2012 training images (including our TRAIN and VAL); compare on TEST ONLY.
