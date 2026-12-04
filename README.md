# cse473-team-t05
our team for the ci course

## Step 4A (Classifiers)

Shared classification engine (`src/train_classifier.py`) built on the winning Step 2 Autoencoder (`run3_latent128`, `latent_dim=128`).

### Locked Interface Contract (Classifier 2 vs. Classifier 3 Parity with Habib)
- **Architecture:** `EncoderClassifier(ConvEncoder(latent_dim=128), LinearProbe(128, 10))` (`head_type="linear"`, `1,215,818` trainable params)
- **Input scale:** `normalize=False` (strictly `[0, 1]` float RGB matching Michelle's pre-trained AE BatchNorm statistics)
- **End-to-end train augmentations:** `RandomCrop(64, padding=4, padding_mode="reflect")` + `RandomHorizontalFlip(p=0.5)`
- **Step-based budget:** `batch_size=128`, `max_steps=3000`, `eval_every_steps=100`, `early_stop_patience=5` on `VAL Macro-F1`, `low_label_seeds=[42, 123, 456]`

### CLI Usage

```bash
# Run Step 4A unit tests (and full test suite)
python -m pytest tests/test_classifiers.py -q

# Classifier 1a — Frozen AE Encoder + Linear Probe (100% or 10% labels)
python -m src.train_classifier \
  --run-id c1_frozen_lin_100 \
  --mode frozen_linear \
  --ae-ckpt /path/to/run3_latent128/last_ckpt.pt \
  --label-fraction 1.0 --seed 42 --lr 1e-3

# Classifier 1b — Frozen AE Encoder + 1-Hidden-Layer MLP Probe (100% labels)
python -m src.train_classifier \
  --run-id c1_frozen_mlp_100 \
  --mode frozen_mlp \
  --ae-ckpt /path/to/run3_latent128/last_ckpt.pt \
  --label-fraction 1.0 --seed 42 --lr 1e-3 --hidden-dim 128 --dropout 0.2

# Classifier 2 — End-to-End Fine-Tuned AE Encoder (100% or 10% labels)
python -m src.train_classifier \
  --run-id c2_finetune_100 \
  --mode finetune \
  --ae-ckpt /path/to/run3_latent128/last_ckpt.pt \
  --label-fraction 1.0 --seed 42 --lr 1e-3 --encoder-lr-mult 0.1
```
