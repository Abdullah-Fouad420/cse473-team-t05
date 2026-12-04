import csv
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    """Return the current short git commit hash, or 'unknown' if unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def get_gpu_name() -> str:
    """Return active CUDA GPU name or 'CPU'."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"


def get_peak_vram_mb() -> float:
    """Return peak CUDA memory allocated in this session (MB), or 0.0 on CPU."""
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    return 0.0


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


class RunLogger:
    """
    Writes/updates results/runs/<run_id>.json.
    If a Colab session disconnects and resumes the same run_id, this class
    accumulates total training time across sessions and preserves peak VRAM.
    """

    def __init__(
        self,
        run_id: str,
        member: str,
        config: Dict[str, Any],
        seed: int = 42,
        runs_dir: str = "results/runs",
    ):
        self.run_id = run_id
        self.path = Path(runs_dir) / f"{run_id}.json"
        self._session_start = time.perf_counter()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        if self.path.is_file():
            with open(self.path, "r", encoding="utf-8") as f:
                self.record = json.load(f)
            self._prev_time_sec = float(self.record.get("training_time_sec", 0.0))
            self._prev_peak_vram_mb = float(self.record.get("peak_vram_mb", 0.0))
            self.record["sessions"] = int(self.record.get("sessions", 1)) + 1
            self.record["commit_hash"] = get_git_commit()
            self.record["gpu"] = get_gpu_name()
        else:
            self._prev_time_sec = 0.0
            self._prev_peak_vram_mb = 0.0
            self.record = {
                "run_id": run_id,
                "member": member,
                "commit_hash": get_git_commit(),
                "seed": seed,
                "gpu": get_gpu_name(),
                "config": config,
                "status": "running",
                "sessions": 1,
                "training_time_sec": 0.0,
                "peak_vram_mb": 0.0,
                "history": [],
                "final_metrics": {},
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        _atomic_write_json(self.path, self.record)

    def log_step(self, step_metrics: Dict[str, Any]) -> None:
        """Append one epoch/step summary and persist cumulative time + peak VRAM."""
        elapsed = time.perf_counter() - self._session_start
        self.record["training_time_sec"] = round(self._prev_time_sec + elapsed, 2)
        self.record["peak_vram_mb"] = max(self._prev_peak_vram_mb, get_peak_vram_mb())
        self.record["history"].append(step_metrics)
        self.record["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(self.path, self.record)

    def finish(self, final_metrics: Dict[str, Any], status: str = "completed") -> None:
        """Mark run as completed (or failed/abandoned) and save final metrics."""
        elapsed = time.perf_counter() - self._session_start
        self.record["training_time_sec"] = round(self._prev_time_sec + elapsed, 2)
        self.record["peak_vram_mb"] = max(self._prev_peak_vram_mb, get_peak_vram_mb())
        self.record["final_metrics"] = final_metrics
        self.record["status"] = status
        self.record["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(self.path, self.record)


class CheckpointManager:
    """
    Handles atomic checkpoint save/resume (weights + optimizer + scheduler + epoch/step)
    and logs SHA-256 hashes to results/checkpoints.csv.
    """

    CSV_HEADERS = ["run_id", "model_type", "filename", "sha256", "drive_link", "notes"]

    def __init__(self, checkpoints_csv: str = "results/checkpoints.csv"):
        self.checkpoints_csv = Path(checkpoints_csv)

    def save(
        self,
        path: Path,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        epoch: int = 0,
        global_step: int = 0,
        best_val_metric: Optional[float] = None,
        model_type: str = "unknown",
        model_kwargs: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Atomically save a full training checkpoint and return its SHA-256 hash."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model_type": model_type,
            "model_kwargs": model_kwargs or {},
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "global_step": global_step,
            "best_val_metric": best_val_metric,
            "extra": extra or {},
        }

        tmp_path = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
        return compute_sha256(path)

    def load(
        self,
        path: Path,
        model: Optional[torch.nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """Load a checkpoint and optionally restore model, optimizer, and scheduler."""
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        if model is not None:
            model.load_state_dict(ckpt["model_state_dict"])
        if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        return ckpt

    def register(
        self,
        run_id: str,
        model_type: str,
        ckpt_path: Path,
        drive_link: str = "TBD_DRIVE_LINK",
        notes: str = "",
    ) -> str:
        """Compute SHA-256 of ckpt_path and upsert its row in results/checkpoints.csv."""
        ckpt_path = Path(ckpt_path)
        sha256 = compute_sha256(ckpt_path)
        filename = ckpt_path.name

        rows = []
        if self.checkpoints_csv.is_file() and self.checkpoints_csv.stat().st_size > 0:
            with open(self.checkpoints_csv, "r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

        # Replace existing row for same (run_id, filename) if present
        rows = [r for r in rows if not (r["run_id"] == run_id and r["filename"] == filename)]
        rows.append(
            {
                "run_id": run_id,
                "model_type": model_type,
                "filename": filename,
                "sha256": sha256,
                "drive_link": drive_link,
                "notes": notes,
            }
        )

        self.checkpoints_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(self.checkpoints_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_HEADERS)
            writer.writeheader()
            writer.writerows(rows)

        return sha256