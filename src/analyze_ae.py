"""Step 2 analysis: score every finished AE run on VAL, pick the winner, and build Table 1.2, Fig. 2, Fig. 3.

    python -m src.analyze_ae --data /content/dataset_64x64.npz \
        --ckpt-dir /content/drive/MyDrive/cse473/checkpoints

Class names (labels 0..9) come from the Team T05 assignment card.

Selection criterion (committed in results/predictions.md before Run 1):
    Fit a StandardScaler on frozen TRAIN latents, train a fixed logistic-regression probe
    (C=1.0, lbfgs, max_iter=1000, random_state=42) on TRAIN, score macro-F1 on VAL.
    Highest VAL macro-F1 wins; if two runs are within 1.0 point, the lower clean VAL MSE wins.

Outputs:
    results/tables/table_1_2_ae_settings.csv and .md
    results/figures/fig2_ae_training_curves.png
    results/figures/fig3_ae_val_reconstructions.png
    results/ae_selection.json
    results/checkpoints.csv  (rows for these runs are added or replaced)
    results/step5_bundle.zip (everything above plus the run JSONs and predictions.md)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import zipfile

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from src.models.autoencoder import ConvAutoencoder, count_trainable_params
from src.train_ae import DEFAULT_KEYS, load_split, sha256_file, to_float

RUNS = ["run1_default", "run2_latent32", "run3_latent128", "run4_denoise"]
CHANGE = {"run1_default": "default (d=64)", "run2_latent32": "latent size 32",
          "run3_latent128": "latent size 128", "run4_denoise": "denoising (sigma=0.1)"}
TIE_MARGIN_PTS = 1.0
# Team T05 assignment card: label number -> class (WordNet ID).
CLASS_NAMES = ["box turtle", "peacock", "Leonberg", "Newfoundland", "howler monkey",
               "fire engine", "milk can", "snowplow", "toilet seat", "geyser"]


@torch.no_grad()
def encode_all(model, x_uint8, device, bs=512):
    model.eval()
    zs, se, n = [], 0.0, 0
    for i in range(0, len(x_uint8), bs):
        x = to_float(x_uint8[i:i + bs], device)
        z = model.encoder(x)
        se += torch.nn.functional.mse_loss(model.decoder(z), x, reduction="sum").item()
        n += x.numel()
        zs.append(z.cpu())
    return torch.cat(zs).numpy(), se / n


@torch.no_grad()
def reconstruct(model, x_uint8, device):
    model.eval()
    return model(to_float(x_uint8, device))["recon"].clamp(0, 1).cpu().numpy()


def linear_probe(z_tr, y_tr, z_va, y_va):
    scaler = StandardScaler().fit(z_tr)
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)
    clf.fit(scaler.transform(z_tr), y_tr)
    pred = clf.predict(scaler.transform(z_va))
    return 100 * f1_score(y_va, pred, average="macro"), 100 * accuracy_score(y_va, pred)


def select_winner(rows):
    """Highest probe macro-F1; within TIE_MARGIN_PTS of the best, the lowest VAL MSE wins."""
    best_f1 = max(r["probe_val_macro_f1"] for r in rows)
    contenders = [r for r in rows if best_f1 - r["probe_val_macro_f1"] <= TIE_MARGIN_PTS]
    return min(contenders, key=lambda r: r["val_mse"])["run_id"], [r["run_id"] for r in contenders]


def fixed_val_indices(y_va, per_class=1):
    return np.concatenate([np.flatnonzero(y_va == c)[:per_class] for c in np.unique(y_va)])


def plot_fig2(logs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run_id, log in logs.items():
        ep = [h["epoch"] for h in log["history"]]
        label = f"{run_id} ({CHANGE.get(run_id, '')})"
        axes[0].plot(ep, [h["train_loss"] for h in log["history"]], marker="o", ms=2, label=label)
        axes[1].plot(ep, [h["val_mse"] for h in log["history"]], marker="o", ms=2, label=label)
    axes[0].set_title("TRAIN loss (MSE vs clean target)\nrun4 sees noisy inputs, so not directly comparable")
    axes[1].set_title("VAL reconstruction MSE (clean input)")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.set_ylabel("MSE per pixel ([0,1] scale)"); ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_fig3(originals, recons, labels, class_names, winner, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [("VAL original", originals)] + [
        (f"{r}{' (chosen)' if r == winner else ''}", recons[r]) for r in recons]
    n = originals.shape[0]
    fig, axes = plt.subplots(len(rows), n, figsize=(1.3 * n, 1.45 * len(rows)))
    for i, (name, imgs) in enumerate(rows):
        for j in range(n):
            ax = axes[i, j]
            ax.imshow(np.transpose(imgs[j], (1, 2, 0)))
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(name, fontsize=7, rotation=0, ha="right", va="center")
            if i == 0:
                ax.set_title(class_names[labels[j]], fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def update_checkpoints_csv(path, rows):
    existing = []
    if os.path.exists(path):
        with open(path) as f:
            existing = [r for r in csv.DictReader(f) if r["run_id"] not in {x["run_id"] for x in rows}]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "checkpoint", "sha256"])
        w.writeheader(); w.writerows(existing + rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--runs", nargs="+", default=RUNS)
    p.add_argument("--runs-dir", default="results/runs")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--class-names", default=None, help="comma-separated names for labels 0..9")
    p.add_argument("--allow-unfinished", action="store_true", help="smoke tests only")
    p.add_argument("--device", default=None)
    a = p.parse_args()

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tables, figs = (os.path.join(a.results_dir, s) for s in ("tables", "figures"))
    os.makedirs(tables, exist_ok=True); os.makedirs(figs, exist_ok=True)
    x_tr, y_tr, x_va, y_va = load_split(a.data, DEFAULT_KEYS)
    y_tr, y_va = y_tr.numpy(), y_va.numpy()
    n_cls = int(y_va.max()) + 1
    class_names = a.class_names.split(",") if a.class_names else CLASS_NAMES
    assert len(class_names) == n_cls, "need one class name per label"
    fig3_idx = fixed_val_indices(y_va)

    logs, rows, recons, ckpt_rows = {}, [], {}, []
    budgets = set()
    for run_id in a.runs:
        with open(os.path.join(a.runs_dir, f"{run_id}.json")) as f:
            log = json.load(f)
        if log.get("status") != "finished" and not a.allow_unfinished:
            raise SystemExit(f"{run_id} is not finished (status={log.get('status')}); finish it first.")
        cfg = log["config"]
        budgets.add(cfg["epochs"])
        ckpt_path = os.path.join(a.ckpt_dir, run_id, "last_ckpt.pt")
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = ConvAutoencoder(cfg["latent_dim"], tuple(cfg["channels"])).to(device)
        model.load_state_dict(state["model"])
        model.eval()

        z_tr, _ = encode_all(model, x_tr, device)
        z_va, val_mse = encode_all(model, x_va, device)
        if abs(val_mse - log["final_val_mse"]) > 1e-5:
            print(f"WARNING {run_id}: recomputed VAL MSE {val_mse:.6f} != logged {log['final_val_mse']:.6f}")
        f1, acc = linear_probe(z_tr, y_tr, z_va, y_va)
        sha = sha256_file(ckpt_path)
        rows.append({
            "run_id": run_id, "change": CHANGE.get(run_id, ""),
            "latent_dim": cfg["latent_dim"], "noise_sigma": cfg["noise_sigma"],
            "trainable_params": count_trainable_params(model), "epochs": log["epochs_done"],
            "val_mse": round(val_mse, 6), "val_psnr_db": round(10 * math.log10(1 / val_mse), 2),
            "probe_val_macro_f1": round(f1, 2), "probe_val_acc": round(acc, 2),
            "train_time_min": round(log["train_time_s"] / 60, 2),
            "peak_gpu_mb": log.get("peak_gpu_mb"), "sessions": log["sessions"],
            "device": log.get("device"),
        })
        ckpt_rows.append({"run_id": run_id, "checkpoint": ckpt_path, "sha256": sha})
        logs[run_id] = log
        recons[run_id] = reconstruct(model, x_va[fig3_idx], device)
        print(rows[-1])

    if len(budgets) != 1:
        print(f"WARNING: runs have different epoch budgets {budgets}; the study is not controlled.")
    winner, contenders = select_winner(rows)
    for r in rows:
        r["chosen"] = "yes" if r["run_id"] == winner else ""

    with open(os.path.join(tables, "table_1_2_ae_settings.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    md_cols = [("Run", "run_id"), ("Change", "change"), ("d", "latent_dim"), ("σ", "noise_sigma"),
               ("Params", "trainable_params"), ("Epochs", "epochs"), ("VAL MSE", "val_mse"),
               ("VAL PSNR (dB)", "val_psnr_db"), ("Probe VAL macro-F1 (%)", "probe_val_macro_f1"),
               ("Probe VAL acc (%)", "probe_val_acc"), ("Train time (min)", "train_time_min"),
               ("Peak GPU (MB)", "peak_gpu_mb"), ("Chosen", "chosen")]
    with open(os.path.join(tables, "table_1_2_ae_settings.md"), "w") as f:
        f.write("| " + " | ".join(h for h, _ in md_cols) + " |\n")
        f.write("|" + "---|" * len(md_cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(f"{r[k]:,}" if isinstance(r[k], int) and k == "trainable_params"
                                      else str(r[k]) for _, k in md_cols) + " |\n")

    plot_fig2(logs, os.path.join(figs, "fig2_ae_training_curves.png"))
    plot_fig3((x_va[fig3_idx].numpy() / 255.0), recons, y_va[fig3_idx], class_names, winner,
              os.path.join(figs, "fig3_ae_val_reconstructions.png"))
    selection = {"winner": winner, "criterion": "highest VAL macro-F1 of fixed logistic-regression probe "
                 f"on frozen latents; ties within {TIE_MARGIN_PTS} pt broken by lower clean VAL MSE",
                 "runs_within_tie_margin": contenders, "rows": rows}
    with open(os.path.join(a.results_dir, "ae_selection.json"), "w") as f:
        json.dump(selection, f, indent=2)
    update_checkpoints_csv(os.path.join(a.results_dir, "checkpoints.csv"), ckpt_rows)

    bundle = os.path.join(a.results_dir, "step5_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for run_id in a.runs:
            z.write(os.path.join(a.runs_dir, f"{run_id}.json"), f"runs/{run_id}.json")
        for rel in ("tables/table_1_2_ae_settings.csv", "tables/table_1_2_ae_settings.md",
                    "figures/fig2_ae_training_curves.png", "figures/fig3_ae_val_reconstructions.png",
                    "ae_selection.json", "checkpoints.csv", "predictions.md"):
            path = os.path.join(a.results_dir, rel)
            if os.path.exists(path):
                z.write(path, rel)
    print(f"\nWinner: {winner}  (within tie margin: {contenders})\nBundle: {bundle}")


if __name__ == "__main__":
    main()
