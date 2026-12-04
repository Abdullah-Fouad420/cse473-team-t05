# Step 2: convolutional autoencoder (Michelle)

Copy these folders into the team repo root, keeping the paths:

```
src/models/autoencoder.py      ConvEncoder, ConvDecoder, ConvAutoencoder (teammates import these)
src/train_ae.py                one resumable run -> results/runs/<run>.json + checkpoints on Drive
src/analyze_ae.py              probe + selection, Table 1.2, Fig. 2, Fig. 3, checkpoints.csv, bundle zip
configs/ae_runs.yaml           the 4 controlled runs (one change each, 30 epochs)
tests/test_autoencoder.py      13 tests: shapes, exact parameter counts, resume, denoising, JSON fields
results/predictions.md         COMMIT THIS BEFORE RUN 1
notebooks/step2_autoencoder_colab.ipynb   runs everything on a Colab T4
docs/step2_methods_autoencoder.md         report text: Methods (final) + Results (fill in)
```

(Create empty `src/__init__.py` and `src/models/__init__.py` if the repo doesn't have them yet. They're included here.)

## Run it

Open `notebooks/step2_autoencoder_colab.ipynb` in Colab with a T4 and run the cells in order. The notebook expects:
* the repo cloned at `/content/drive/MyDrive/cse473/repo`, so the run JSONs survive a disconnect;
* `dataset_64x64.npz` at `/content/drive/MyDrive/cse473/`.

Edit the two paths in cell 1 if yours differ.

Command-line equivalent:
```
python -m pytest tests/test_autoencoder.py -q
python -m src.train_ae --run run1_default --data /content/dataset_64x64.npz --ckpt-dir /content/drive/MyDrive/cse473/checkpoints
# ... run2_latent32, run3_latent128, run4_denoise
python -m src.analyze_ae --data /content/dataset_64x64.npz --ckpt-dir /content/drive/MyDrive/cse473/checkpoints
```

## For teammates (Khalifa, Amr, Habib)

```python
import json, torch
from src.models.autoencoder import ConvAutoencoder
winner = json.load(open("results/ae_selection.json"))["winner"]
cfg = json.load(open(f"results/runs/{winner}.json"))["config"]
ae = ConvAutoencoder(cfg["latent_dim"], tuple(cfg["channels"]))
ae.load_state_dict(torch.load(f"<ckpt-dir>/{winner}/last_ckpt.pt", map_location="cpu", weights_only=False)["model"])
encoder = ae.encoder.eval()        # or ae.eval(); ae(x) returns {"recon": x_hat, "z": z}
# input: float (B,3,64,64) in [0,1] = uint8 / 255;  output: (B, d)
```
Always call `.eval()` before extracting latents. In train mode, BatchNorm keeps updating its running statistics even when the weights are frozen.
