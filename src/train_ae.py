"""Train one run of the Step 2 autoencoder study, resumable across Colab sessions.

    python -m src.train_ae --run run1_default \
        --data /content/dataset_64x64.npz \
        --ckpt-dir /content/drive/MyDrive/cse473/checkpoints

Re-running the same command after a Colab disconnect resumes from <ckpt-dir>/<run>/last_ckpt.pt
and updates the same results/runs/<run>.json (time is added up, peak memory is the max).

Design notes (see results/predictions.md for the justification of each default):
  * Inputs are uint8 in the .npz and are divided by 255 on the device, so x is in [0,1] (Sigmoid output).
  * Two generators: `data_gen` only shuffles, `noise_gen` only draws denoising noise. With one shared
    RNG, Run 4's noise draws would change the shuffle order and the runs would differ in two things.
  * Denoising: the model sees clamp(x + sigma * N(0, I), 0, 1) but the loss target is always the clean x.
  * VAL reconstruction error is always per-pixel MSE on CLEAN VAL input, the same metric for every run.
  * Results are reported at the final epoch (same budget for all runs). best_ckpt.pt is only a safety net.
  * Time is train + VAL evaluation per epoch, summed over sessions. Time from an epoch that was cut off
    by a crash is lost, because time is only banked at the end of each epoch.
  * The TEST arrays are never loaded.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.models.autoencoder import (ConvAutoencoder, count_trainable_params,
                                    expected_trainable_params)

DEFAULT_KEYS = ("train_images", "train_labels", "val_images", "val_labels")


# ----------------------------------------------------------------------------- helpers
def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def save_atomic(obj: Any, path: str) -> None:
    """Write to a temp file, then rename, so a crash mid-write never corrupts the last good checkpoint."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json_atomic(obj: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return None


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def load_run_config(config_path: str, run_id: str, overrides: dict | None = None) -> dict:
    with open(config_path) as f:
        spec = yaml.safe_load(f)
    if run_id not in spec["runs"]:
        raise KeyError(f"unknown run {run_id!r}; choose from {list(spec['runs'])}")
    cfg = {**spec["defaults"], **(spec["runs"][run_id] or {})}
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    cfg["channels"] = list(cfg["channels"])
    return cfg


def load_split(npz_path: str, keys=DEFAULT_KEYS):
    """Returns uint8 NCHW tensors and int64 labels for TRAIN and VAL only."""
    d = np.load(npz_path)
    x_tr = torch.from_numpy(np.ascontiguousarray(d[keys[0]].transpose(0, 3, 1, 2)))
    y_tr = torch.from_numpy(d[keys[1]].astype(np.int64))
    x_va = torch.from_numpy(np.ascontiguousarray(d[keys[2]].transpose(0, 3, 1, 2)))
    y_va = torch.from_numpy(d[keys[3]].astype(np.int64))
    return x_tr, y_tr, x_va, y_va


def to_float(x_uint8: torch.Tensor, device: str) -> torch.Tensor:
    return x_uint8.to(device, non_blocking=True).float().div_(255.0)


def corrupt(x: torch.Tensor, sigma: float, gen: torch.Generator | None) -> torch.Tensor:
    """Gaussian input corruption for the denoising run, clamped back to the valid [0,1] range."""
    if sigma <= 0:
        return x
    noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
    return (x + sigma * noise).clamp_(0.0, 1.0)


@torch.no_grad()
def evaluate_mse(model: torch.nn.Module, x_uint8: torch.Tensor, device: str, bs: int = 512) -> float:
    """Per-pixel MSE on CLEAN input, on the [0,1] scale (sum of squared errors / number of values)."""
    model.eval()
    se, n = 0.0, 0
    for i in range(0, len(x_uint8), bs):
        x = to_float(x_uint8[i:i + bs], device)
        se += F.mse_loss(model(x)["recon"], x, reduction="sum").item()
        n += x.numel()
    return se / n


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------- training
def train(run_id: str, cfg: dict, data_path: str, ckpt_dir: str, runs_dir: str = "results/runs",
          device: str | None = None, max_epochs_this_session: int | None = None,
          keys=DEFAULT_KEYS, verbose: bool = True) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(runs_dir, exist_ok=True)
    run_ckpt_dir = os.path.join(ckpt_dir, run_id)
    os.makedirs(run_ckpt_dir, exist_ok=True)
    last_path = os.path.join(run_ckpt_dir, "last_ckpt.pt")
    best_path = os.path.join(run_ckpt_dir, "best_ckpt.pt")
    log_path = os.path.join(runs_dir, f"{run_id}.json")

    log: dict = {}
    if os.path.exists(log_path):
        with open(log_path) as f:
            log = json.load(f)
        if log.get("status") == "finished":
            if verbose:
                print(f"[{run_id}] already finished; nothing to do.")
            return log

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    x_tr, _, x_va, _ = load_split(data_path, keys)
    if device.startswith("cuda"):
        x_tr = x_tr.pin_memory()

    model = ConvAutoencoder(cfg["latent_dim"], tuple(cfg["channels"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
    data_gen = torch.Generator().manual_seed(cfg["seed"])                 # shuffling only
    noise_gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)  # denoising noise only

    start_epoch, history, train_time, peak_mb, sessions = 0, [], 0.0, 0.0, 0
    best_val = math.inf
    if os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state["config"] != cfg:
            raise ValueError(f"[{run_id}] checkpoint config {state['config']} != current config {cfg}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        data_gen.set_state(state["data_gen"])
        noise_gen.set_state(state["noise_gen"])
        start_epoch = state["epoch"] + 1
        history, train_time = state["history"], state["train_time"]
        peak_mb, sessions, best_val = state["peak_mb"], state["sessions"], state["best_val"]
        if verbose:
            print(f"[{run_id}] resuming at epoch {start_epoch} (session {sessions + 1})")
    sessions += 1

    n_params = count_trainable_params(model)
    log.update({
        "run_id": run_id,
        "status": "running",
        "config": cfg,
        "dataset_path": os.path.basename(data_path),
        "dataset_sha256": log.get("dataset_sha256") or sha256_file(data_path),
        "git_commit_at_start": log.get("git_commit_at_start") or git_commit(),
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else platform.processor() or "cpu",
        "torch_version": torch.__version__,
        "trainable_params": n_params,
        "expected_trainable_params": expected_trainable_params(cfg["latent_dim"])
        if tuple(cfg["channels"]) == (32, 64, 128) else None,
        "n_train": len(x_tr),
        "n_val": len(x_va),
        "steps_per_epoch": math.ceil(len(x_tr) / cfg["batch_size"]),
        "started_at": log.get("started_at") or now(),
    })
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    epochs_run_now = 0
    try:
        for epoch in range(start_epoch, cfg["epochs"]):
            if max_epochs_this_session is not None and epochs_run_now >= max_epochs_this_session:
                break
            sync(device)
            t0 = time.perf_counter()
            model.train()
            perm = torch.randperm(len(x_tr), generator=data_gen)
            loss_sum, seen = 0.0, 0
            for i in range(0, len(perm), cfg["batch_size"]):
                x = to_float(x_tr[perm[i:i + cfg["batch_size"]]], device)
                x_in = corrupt(x, cfg["noise_sigma"], noise_gen)
                loss = F.mse_loss(model(x_in)["recon"], x)  # target is ALWAYS the clean image
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(x)
                seen += len(x)
            val_mse = evaluate_mse(model, x_va, device)
            sync(device)
            epoch_time = time.perf_counter() - t0
            train_time += epoch_time
            if device.startswith("cuda"):
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 2 ** 20)
            history.append({"epoch": epoch + 1, "train_loss": loss_sum / seen, "val_mse": val_mse,
                            "epoch_time_s": round(epoch_time, 3)})
            if val_mse < best_val:
                best_val = val_mse
                save_atomic({"model": model.state_dict(), "epoch": epoch, "val_mse": val_mse,
                             "config": cfg}, best_path)
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(),
                         "data_gen": data_gen.get_state(), "noise_gen": noise_gen.get_state(),
                         "epoch": epoch, "history": history, "train_time": train_time,
                         "peak_mb": peak_mb, "sessions": sessions, "best_val": best_val,
                         "config": cfg}, last_path)
            epochs_run_now += 1
            finished = epoch + 1 == cfg["epochs"]
            log.update({
                "status": "finished" if finished else "running",
                "epochs_done": epoch + 1,
                "history": history,
                "final_val_mse": val_mse,
                "final_val_psnr_db": 10 * math.log10(1.0 / val_mse),
                "best_val_mse": best_val,
                "train_time_s": round(train_time, 2),
                "peak_gpu_mb": round(peak_mb, 1) if device.startswith("cuda") else None,
                "sessions": sessions,
                "updated_at": now(),
            })
            if finished:
                log["checkpoint"] = {"path": last_path, "sha256": sha256_file(last_path)}
                log["git_commit_at_finish"] = git_commit()
            write_json_atomic(log, log_path)
            if verbose:
                print(f"[{run_id}] epoch {epoch + 1}/{cfg['epochs']}  train_loss {loss_sum / seen:.5f}  "
                      f"val_mse {val_mse:.5f}  ({epoch_time:.1f}s)")
    except Exception as exc:
        log.update({"status": "failed", "error": repr(exc), "updated_at": now()})
        write_json_atomic(log, log_path)
        raise
    return log


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run id from the config, e.g. run1_default")
    p.add_argument("--config", default="configs/ae_runs.yaml")
    p.add_argument("--data", required=True, help="path to dataset_64x64.npz")
    p.add_argument("--ckpt-dir", required=True, help="checkpoint root, ideally on Google Drive")
    p.add_argument("--runs-dir", default="results/runs")
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=None, help="override (smoke tests only)")
    p.add_argument("--max-epochs-this-session", type=int, default=None,
                   help="stop early to simulate a Colab disconnect (smoke tests only)")
    a = p.parse_args()
    cfg = load_run_config(a.config, a.run, {"epochs": a.epochs})
    train(a.run, cfg, a.data, a.ckpt_dir, a.runs_dir, a.device, a.max_epochs_this_session)


if __name__ == "__main__":
    main()
