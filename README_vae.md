# VAE Track & AE vs. VAE Comparison (`khalifa/vae-comparison`)

Reproduces the complete CSE473 Milestone 1 VAE pipeline and AE-vs-VAE comparison:

```bash
# 1. Train all 5 controlled Step 2 ConvVAE runs (RTX 3050 / CUDA)
python -m src.train_vae --run all --data data/dataset_64x64.npz --ckpt-dir checkpoints/vae

# 2. Run Step 3 VAE latent space analysis (VAL only, zero TEST touch)
python -m src.analysis.vae_latent_space --data data/dataset_64x64.npz

# 3. Run Step 4 VAE parity classifiers (100% trials + 10% 3-seed + ONE TEST eval)
python -m src.train_vae_classifier --data data/dataset_64x64.npz

# 4. Generate all 14 standalone VAE & AE-vs-VAE figures
python -m src.analysis.vae_ae_compare --data data/dataset_64x64.npz

# 5. Run full test suite (all 6 test modules)
python -m pytest tests/ -v
```

See [docs/vae_vs_ae_report.md](docs/vae_vs_ae_report.md) for the full mathematical derivations, tables, and embedded visuals.
