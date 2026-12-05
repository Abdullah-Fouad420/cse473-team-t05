"""Train Step 2 Convolutional Variational Autoencoder (ConvVAE) runs.

Mirrors src/train_ae.py strictly for AE vs. VAE parity:
  * Loads ONLY TRAIN and VAL splits from dataset_64x64.npz (never touches TEST).
  * Inputs scaled to [0, 1] float32.
  * Linear KL warmup over kl_warmup_epochs.
  * Evaluates deterministic (mu) and stochastic (sampled z) VAL MSE, PSNR, KL,
    active units (Var_x(mu_j) > 0.01), and a quick VAL linear probe (Macro-F1 & Acc).
  * Saves checkpoints/vae/<run_id>/{last_ckpt.pt, best_ckpt.pt},
    results/vae/runs/<run_id>.json, results/vae/checkpoints_vae.csv,
    results/vae/vae_selection.json, and results/vae/table_vae_settings.{csv,md}.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from src.models.autoencoder import count_trainable_params
from src.models.vae import ConvVAE, expected_vae_trainable_params, vae_elbo_loss

DEFAULT_KEYS = ("train_images", "train_labels", "val_images", "val_labels")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def save_atomic(obj: Any, path: str | Path) -> None:
    path = str(path)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json_atomic(obj: dict, path: str | Path) -> None:
    path = str(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def load_vae_run_config(config_path: str | Path, run_id: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    if run_id not in spec["runs"]:
        raise KeyError(f"Unknown VAE run {run_id!r}; choose from {list(spec['runs'])}")
    cfg = {**spec["defaults"], **(spec["runs"][run_id] or {})}
    cfg["channels"] = list(cfg["channels"])
    return cfg


def load_split(npz_path: str | Path, keys=DEFAULT_KEYS):
    """Load ONLY TRAIN and VAL splits (never accesses TEST)."""
    d = np.load(npz_path, allow_pickle=False)
    x_tr = torch.from_numpy(np.ascontiguousarray(d[keys[0]].transpose(0, 3, 1, 2)))
    y_tr = torch.from_numpy(d[keys[1]].astype(np.int64))
    x_va = torch.from_numpy(np.ascontiguousarray(d[keys[2]].transpose(0, 3, 1, 2)))
    y_va = torch.from_numpy(d[keys[3]].astype(np.int64))
    return x_tr, y_tr, x_va, y_va


def to_float(x_uint8: torch.Tensor, device: str) -> torch.Tensor:
    return x_uint8.to(device, non_blocking=True).float().div_(255.0)


@torch.no_grad()
def evaluate_vae_val(
    model: ConvVAE,
    x_va: torch.Tensor,
    device: str,
    beta: float,
    bs: int = 256,
) -> Dict[str, Any]:
    """Evaluate deterministic (mu) and stochastic (sampled z) VAL metrics."""
    model.eval()
    n = len(x_va)
    se_det = 0.0
    se_stoch = 0.0
    kl_sum = 0.0
    mu_list = []

    gen = torch.Generator(device=device).manual_seed(1234)
    for i in range(0, n, bs):
        x = to_float(x_va[i : i + bs], device)
        mu, logvar = model.encode_params(x)
        recon_det = model.decode(mu)
        z_stoch = model.reparameterize(mu, logvar, generator=gen)
        recon_stoch = model.decode(z_stoch)

        se_det += torch.nn.functional.mse_loss(recon_det, x, reduction="sum").item()
        se_stoch += torch.nn.functional.mse_loss(recon_stoch, x, reduction="sum").item()
        kl_batch = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1).sum().item()
        kl_sum += kl_batch
        mu_list.append(mu.cpu())

    mus = torch.cat(mu_list, dim=0)
    mu_var = mus.var(dim=0, unbiased=False)
    active_units = int((mu_var > 0.01).sum().item())

    num_vals = n * 3 * 64 * 64
    val_mse = se_det / num_vals
    val_mse_stoch = se_stoch / num_vals
    val_kl = kl_sum / n
    val_psnr_db = 10.0 * math.log10(1.0 / max(val_mse, 1e-12))
    val_elbo = (se_det / n) + beta * val_kl

    return {
        "val_mse": val_mse,
        "val_mse_stoch": val_mse_stoch,
        "val_psnr_db": val_psnr_db,
        "val_kl": val_kl,
        "val_elbo_loss": val_elbo,
        "active_units": active_units,
    }


@torch.no_grad()
def evaluate_linear_probe(
    model: ConvVAE,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    device: str,
    bs: int = 256,
) -> Dict[str, float]:
    """Quick sklearn logistic-regression VAL linear probe on deterministic mu."""
    model.eval()
    z_tr_list, z_va_list = [], []
    for i in range(0, len(x_tr), bs):
        z_tr_list.append(model.encode(to_float(x_tr[i : i + bs], device), sample=False).cpu().numpy())
    for i in range(0, len(x_va), bs):
        z_va_list.append(model.encode(to_float(x_va[i : i + bs], device), sample=False).cpu().numpy())

    z_tr = np.concatenate(z_tr_list, axis=0)
    z_va = np.concatenate(z_va_list, axis=0)
    scaler = StandardScaler().fit(z_tr)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(scaler.transform(z_tr), y_tr.numpy())
    preds = clf.predict(scaler.transform(z_va))
    return {
        "probe_val_macro_f1_pct": round(100.0 * float(f1_score(y_va.numpy(), preds, average="macro")), 2),
        "probe_val_acc_pct": round(100.0 * float(accuracy_score(y_va.numpy(), preds)), 2),
    }


def _update_checkpoints_csv(csv_path: Path, run_id: str, ckpt_path: Path, sha: str) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, str]] = []
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("run_id") != run_id]
    rows.append({"run_id": run_id, "checkpoint": str(ckpt_path), "sha256": sha})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run_id", "checkpoint", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


def train_vae_run(
    run_id: str,
    cfg: dict,
    data_path: str | Path,
    ckpt_dir: str | Path = "checkpoints/vae",
    runs_dir: str | Path = "results/vae/runs",
    checkpoints_csv: str | Path = "results/vae/checkpoints_vae.csv",
    device: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(runs_dir, exist_ok=True)
    run_ckpt_dir = Path(ckpt_dir) / run_id
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_ckpt_dir / "last_ckpt.pt"
    best_path = run_ckpt_dir / "best_ckpt.pt"
    log_path = Path(runs_dir) / f"{run_id}.json"

    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("status") == "finished":
            if verbose:
                print(f"[{run_id}] already finished; skipping.")
            return existing

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    x_tr, y_tr, x_va, y_va = load_split(data_path)
    if device.startswith("cuda"):
        x_tr = x_tr.pin_memory()

    model = ConvVAE(latent_dim=cfg["latent_dim"], channels=tuple(cfg["channels"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
    data_gen = torch.Generator().manual_seed(cfg["seed"])
    sample_gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)

    n_params = count_trainable_params(model)
    log: Dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "config": cfg,
        "dataset_path": os.path.basename(str(data_path)),
        "dataset_sha256": sha256_file(data_path),
        "git_commit_at_start": git_commit(),
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else platform.processor() or "cpu",
        "torch_version": torch.__version__,
        "trainable_params": n_params,
        "expected_trainable_params": expected_vae_trainable_params(cfg["latent_dim"])
        if tuple(cfg["channels"]) == (32, 64, 128)
        else None,
        "n_train": len(x_tr),
        "n_val": len(x_va),
        "steps_per_epoch": math.ceil(len(x_tr) / cfg["batch_size"]),
        "started_at": now_iso(),
    }

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    history: List[Dict[str, Any]] = []
    train_time = 0.0
    peak_mb = 0.0
    best_val_mse = math.inf
    warmup = max(1, int(cfg.get("kl_warmup_epochs", 5)))
    beta_target = float(cfg.get("beta", 1.0))

    for epoch in range(cfg["epochs"]):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.train()
        beta_eff = beta_target * min(1.0, (epoch + 1) / warmup)
        perm = torch.randperm(len(x_tr), generator=data_gen)

        loss_sum, recon_mse_sum, kl_sum, seen = 0.0, 0.0, 0.0, 0
        for i in range(0, len(perm), cfg["batch_size"]):
            x = to_float(x_tr[perm[i : i + cfg["batch_size"]]], device)
            out = model(x, sample=True, generator=sample_gen)
            losses = vae_elbo_loss(out["recon"], x, out["mu"], out["logvar"], beta=beta_eff)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            opt.step()

            b = len(x)
            loss_sum += float(losses["loss"].item()) * b
            recon_mse_sum += float(losses["recon_mse"].item()) * b
            kl_sum += float(losses["kl"].item()) * b
            seen += b

        val_stats = evaluate_vae_val(model, x_va, device=device, beta=beta_target)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        epoch_time = time.perf_counter() - t0
        train_time += epoch_time
        if device.startswith("cuda"):
            peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / (2**20))

        row = {
            "epoch": epoch + 1,
            "beta_eff": round(beta_eff, 4),
            "train_loss": round(loss_sum / seen, 4),
            "train_recon_mse": round(recon_mse_sum / seen, 6),
            "train_kl": round(kl_sum / seen, 4),
            "val_mse": round(val_stats["val_mse"], 6),
            "val_mse_stoch": round(val_stats["val_mse_stoch"], 6),
            "val_psnr_db": round(val_stats["val_psnr_db"], 3),
            "val_kl": round(val_stats["val_kl"], 4),
            "val_elbo_loss": round(val_stats["val_elbo_loss"], 4),
            "active_units": val_stats["active_units"],
            "epoch_time_s": round(epoch_time, 3),
        }
        history.append(row)

        if val_stats["val_mse"] < best_val_mse:
            best_val_mse = val_stats["val_mse"]
            save_atomic(
                {"model": model.state_dict(), "epoch": epoch, "val_mse": best_val_mse, "config": cfg},
                best_path,
            )

        save_atomic(
            {"model": model.state_dict(), "epoch": epoch, "history": history, "config": cfg},
            last_path,
        )

        if verbose and ((epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == cfg["epochs"]):
            print(
                f"[{run_id}] ep {epoch + 1:2d}/{cfg['epochs']} (beta={beta_eff:.2f}) | "
                f"val_mse={val_stats['val_mse']:.5f} psnr={val_stats['val_psnr_db']:.2f}dB "
                f"kl={val_stats['val_kl']:.1f} active={val_stats['active_units']}/{cfg['latent_dim']} "
                f"({epoch_time:.1f}s)"
            )

    probe_stats = evaluate_linear_probe(model, x_tr, y_tr, x_va, y_va, device=device)
    ckpt_sha = sha256_file(last_path)
    _update_checkpoints_csv(Path(checkpoints_csv), run_id, last_path, ckpt_sha)

    final_row = history[-1]
    log.update(
        {
            "status": "finished",
            "epochs_done": cfg["epochs"],
            "history": history,
            "final_val_mse": final_row["val_mse"],
            "final_val_mse_stoch": final_row["val_mse_stoch"],
            "final_val_psnr_db": final_row["val_psnr_db"],
            "final_val_kl": final_row["val_kl"],
            "final_val_elbo_loss": final_row["val_elbo_loss"],
            "final_active_units": final_row["active_units"],
            "best_val_mse": round(best_val_mse, 6),
            **probe_stats,
            "train_time_s": round(train_time, 2),
            "peak_gpu_mb": round(peak_mb, 1) if device.startswith("cuda") else None,
            "checkpoint": {"path": str(last_path), "sha256": ckpt_sha},
            "git_commit_at_finish": git_commit(),
            "updated_at": now_iso(),
        }
    )
    write_json_atomic(log, log_path)
    return log


def write_vae_summary_tables(runs: List[dict], out_dir: Path) -> dict:
    """Write table_vae_settings.{csv,md} and vae_selection.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    winner = max(runs, key=lambda r: (r["probe_val_macro_f1_pct"], -r["final_val_mse"]))

    csv_path = out_dir / "table_vae_settings.csv"
    md_path = out_dir / "table_vae_settings.md"
    sel_path = out_dir / "vae_selection.json"

    fieldnames = [
        "run_id", "latent_dim", "beta", "params", "epochs",
        "val_mse", "val_psnr_db", "val_kl", "active_units",
        "probe_val_macro_f1_pct", "probe_val_acc_pct",
        "train_time_min", "peak_gpu_mb", "chosen",
    ]
    table_rows = []
    for r in runs:
        c = r["config"]
        table_rows.append(
            {
                "run_id": r["run_id"],
                "latent_dim": c["latent_dim"],
                "beta": c["beta"],
                "params": r["trainable_params"],
                "epochs": r["epochs_done"],
                "val_mse": r["final_val_mse"],
                "val_psnr_db": r["final_val_psnr_db"],
                "val_kl": r["final_val_kl"],
                "active_units": f"{r['final_active_units']}/{c['latent_dim']}",
                "probe_val_macro_f1_pct": r["probe_val_macro_f1_pct"],
                "probe_val_acc_pct": r["probe_val_acc_pct"],
                "train_time_min": round(r["train_time_s"] / 60.0, 2),
                "peak_gpu_mb": r["peak_gpu_mb"],
                "chosen": "yes" if r["run_id"] == winner["run_id"] else "",
            }
        )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    lines = [
        "| Run | d | beta | Params | Epochs | VAL MSE | VAL PSNR (dB) | VAL KL | Active Units | Probe VAL Macro-F1 (%) | Probe VAL Acc (%) | Time (min) | Peak GPU (MB) | Chosen |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in table_rows:
        lines.append(
            f"| {row['run_id']} | {row['latent_dim']} | {row['beta']} | {row['params']:,} | "
            f"{row['epochs']} | {row['val_mse']:.6f} | {row['val_psnr_db']:.2f} | {row['val_kl']:.1f} | "
            f"{row['active_units']} | {row['probe_val_macro_f1_pct']:.2f} | {row['probe_val_acc_pct']:.2f} | "
            f"{row['train_time_min']:.2f} | {row['peak_gpu_mb']} | {row['chosen']} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    selection = {
        "criterion": "highest VAL linear-probe Macro-F1 (tie-break: lowest clean VAL MSE)",
        "winner_run_id": winner["run_id"],
        "latent_dim": winner["config"]["latent_dim"],
        "beta": winner["config"]["beta"],
        "checkpoint_path": winner["checkpoint"]["path"],
        "checkpoint_sha256": winner["checkpoint"]["sha256"],
        "probe_val_macro_f1_pct": winner["probe_val_macro_f1_pct"],
        "final_val_mse": winner["final_val_mse"],
        "final_val_psnr_db": winner["final_val_psnr_db"],
        "final_val_kl": winner["final_val_kl"],
        "final_active_units": winner["final_active_units"],
    }
    write_json_atomic(selection, sel_path)
    return selection


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="VAE run id from configs/vae_runs.yaml, or 'all'")
    p.add_argument("--config", default="configs/vae_runs.yaml")
    p.add_argument("--data", default="data/dataset_64x64.npz")
    p.add_argument("--ckpt-dir", default="checkpoints/vae")
    p.add_argument("--runs-dir", default="results/vae/runs")
    p.add_argument("--checkpoints-csv", default="results/vae/checkpoints_vae.csv")
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)

    run_ids = list(spec["runs"].keys()) if args.run == "all" else [args.run]
    results = []
    for rid in run_ids:
        cfg = load_vae_run_config(args.config, rid)
        res = train_vae_run(
            run_id=rid,
            cfg=cfg,
            data_path=args.data,
            ckpt_dir=args.ckpt_dir,
            runs_dir=args.runs_dir,
            checkpoints_csv=args.checkpoints_csv,
        )
        results.append(res)

    if args.run == "all":
        sel = write_vae_summary_tables(results, Path("results/vae"))
        print(f"\n=== Winning VAE: {sel['winner_run_id']} (Probe F1={sel['probe_val_macro_f1_pct']}%, MSE={sel['final_val_mse']}) ===")


if __name__ == "__main__":
    main()
