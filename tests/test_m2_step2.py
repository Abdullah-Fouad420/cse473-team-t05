"""Unit tests for Milestone 2 Step 2 training harness, CSV upserter, eval_checkpoint, and report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis.m2_step2_report import generate_step2_report
from src.eval_checkpoint import build_model_from_checkpoint, verify_checkpoint_hash
from src.models.m2_classifiers import build_m2_classifier
from src.train_m2_optimisers import (
    OPTIMISER_ORDER,
    SWEEP_LR_GRID,
    build_optimizer,
    compute_steps_to_90pct_best_val_acc,
    make_run_id,
    train_single_optimiser_run,
    upsert_checkpoint_csv,
)
from src.utils.tracking import CheckpointManager


def test_build_optimizer_all_five_defaults() -> None:
    """All 5 library optimisers build cleanly with exact logged PyTorch defaults."""
    p = [torch.nn.Parameter(torch.zeros(4, 4))]

    opt_sgd, kw_sgd = build_optimizer("sgd_nesterov", p, lr=1e-2)
    assert isinstance(opt_sgd, torch.optim.SGD)
    assert kw_sgd["momentum"] == 0.9 and kw_sgd["nesterov"] is True and kw_sgd["weight_decay"] == 0.0

    opt_rms, kw_rms = build_optimizer("rmsprop", p, lr=1e-3)
    assert isinstance(opt_rms, torch.optim.RMSprop)
    assert kw_rms["alpha"] == 0.99 and kw_rms["momentum"] == 0.0 and kw_rms["weight_decay"] == 0.0

    opt_adam, kw_adam = build_optimizer("adam", p, lr=3e-3)
    assert isinstance(opt_adam, torch.optim.Adam)
    assert kw_adam["betas"] == (0.9, 0.999) and kw_adam["weight_decay"] == 0.0

    opt_nadam, kw_nadam = build_optimizer("nadam", p, lr=3e-3)
    assert isinstance(opt_nadam, torch.optim.NAdam)
    assert kw_nadam["momentum_decay"] == 4e-3 and kw_nadam["weight_decay"] == 0.0

    opt_adamw, kw_adamw = build_optimizer("adamw", p, lr=3e-3)
    assert isinstance(opt_adamw, torch.optim.AdamW)
    assert kw_adamw["weight_decay"] == 1e-2

    for opt_name in OPTIMISER_ORDER:
        assert len(SWEEP_LR_GRID[opt_name]) == 3


def test_compute_steps_to_90pct_best_val_acc() -> None:
    history = [
        {"step": 100, "val_acc": 0.40},
        {"step": 200, "val_acc": 0.72},
        {"step": 300, "val_acc": 0.81},  # >= 0.90 * 0.90 = 0.81
        {"step": 400, "val_acc": 0.90},
    ]
    assert compute_steps_to_90pct_best_val_acc(history) == 300
    assert compute_steps_to_90pct_best_val_acc([]) is None


def test_upsert_checkpoint_csv_preserves_teammates_verbatim(tmp_path: Path) -> None:
    """Verbatim 3-col upserter must keep irregular teammate rows untouched and avoid duplicates."""
    csv_path = tmp_path / "checkpoints.csv"
    irregular_line = "vaegan_stable_sn_ttur,vaegan_gen,checkpoints\\vaegan\\g.pt,deadbeef,2026-12-18"
    csv_path.write_text(
        "run_id,checkpoint,sha256\n"
        "m2_s1_resnet_lr3e-3_wd2e-2_d0.2,checkpoints/s1/best_ckpt.pt,abc123\n"
        f"{irregular_line}\n",
        encoding="utf-8",
    )

    dummy_ckpt = tmp_path / "m2_s2_adamw_lr3e-3_s42" / "best_ckpt.pt"
    dummy_ckpt.parent.mkdir(parents=True, exist_ok=True)
    dummy_ckpt.write_bytes(b"checkpoint-v1")

    sha1 = upsert_checkpoint_csv(csv_path, "m2_s2_adamw_lr3e-3_s42", dummy_ckpt)
    dummy_ckpt.write_bytes(b"checkpoint-v2")
    sha2 = upsert_checkpoint_csv(csv_path, "m2_s2_adamw_lr3e-3_s42", dummy_ckpt)
    assert sha1 != sha2

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "run_id,checkpoint,sha256"
    assert irregular_line in lines
    assert any(l.startswith("m2_s1_resnet_lr3e-3_wd2e-2_d0.2,") for l in lines)
    s2_rows = [l for l in lines if l.startswith("m2_s2_adamw_lr3e-3_s42,")]
    assert len(s2_rows) == 1
    assert len(s2_rows[0].split(",")) == 3
    assert s2_rows[0].endswith(sha2)


def test_eval_checkpoint_supports_m2_classifier_and_3col_csv(tmp_path: Path) -> None:
    """eval_checkpoint.py must load m2_classifier checkpoints and verify 3-column CSV SHA-256."""
    model = build_m2_classifier("small_resnet", num_classes=10, dropout=0.2)
    ckpt_path = tmp_path / "m2_s2_adamw_lr3e-3_s42" / "best_ckpt.pt"
    csv_path = tmp_path / "checkpoints.csv"

    mgr = CheckpointManager(checkpoints_csv=str(csv_path))
    sha = mgr.save(
        path=ckpt_path,
        model=model,
        model_type="m2_classifier",
        model_kwargs={"arch": "small_resnet", "num_classes": 10, "dropout": 0.2},
        extra={"arch": "small_resnet", "normalize": True},
    )
    upsert_checkpoint_csv(csv_path, "m2_s2_adamw_lr3e-3_s42", ckpt_path, sha256=sha)

    # Should verify without raising
    verify_checkpoint_hash(ckpt_path, csv_path)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rebuilt, mtype = build_model_from_checkpoint(ckpt)
    assert mtype == "m2_classifier"
    out = rebuilt(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 10)

    # Tampered hash must raise ValueError
    csv_path.write_text(
        f"run_id,checkpoint,sha256\nm2_s2_adamw_lr3e-3_s42,{ckpt_path.as_posix()},0000badhash\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 MISMATCH"):
        verify_checkpoint_hash(ckpt_path, csv_path)


def test_train_single_run_resume_and_report_pipeline(tmp_path: Path) -> None:
    """End-to-end synthetic 2-step run, auto-resume skip, and Table 2.2 + Fig 2 generation."""
    rng = np.random.default_rng(0)
    npz_path = tmp_path / "tiny.npz"
    np.savez(
        npz_path,
        train_images=rng.integers(0, 256, size=(16, 64, 64, 3), dtype=np.uint8),
        train_labels=rng.integers(0, 10, size=(16,), dtype=np.int64),
        val_images=rng.integers(0, 256, size=(10, 64, 64, 3), dtype=np.uint8),
        val_labels=np.arange(10, dtype=np.int64),
    )
    stats_path = tmp_path / "norm_stats.json"
    stats_path.write_text(
        json.dumps({"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}),
        encoding="utf-8",
    )
    cfg = {
        "data": {
            "image_size": 64,
            "dataset_npz_path": str(npz_path),
            "stats_path": str(stats_path),
        }
    }
    runs_dir = tmp_path / "runs"
    ckpt_dir = tmp_path / "checkpoints"
    csv_path = tmp_path / "checkpoints.csv"

    rid = make_run_id("adamw", "3e-3", seed=42)
    res1 = train_single_optimiser_run(
        run_id=rid,
        opt_name="adamw",
        lr=3e-3,
        lr_tag="3e-3",
        seed=42,
        config_path=cfg,
        max_steps=2,
        eval_every_steps=1,
        patience=5,
        batch_size=8,
        warmup_steps=1,
        ckpt_dir=ckpt_dir,
        runs_dir=runs_dir,
        checkpoints_csv=csv_path,
        device="cpu",
        verbose=False,
    )
    assert res1["skipped"] is False
    assert res1["record"]["status"] == "completed"
    assert res1["best_ckpt_path"].is_file()

    # Auto-resume must skip the completed run
    res2 = train_single_optimiser_run(
        run_id=rid,
        opt_name="adamw",
        lr=3e-3,
        lr_tag="3e-3",
        seed=42,
        config_path=cfg,
        max_steps=2,
        eval_every_steps=1,
        batch_size=8,
        ckpt_dir=ckpt_dir,
        runs_dir=runs_dir,
        checkpoints_csv=csv_path,
        device="cpu",
        verbose=False,
    )
    assert res2["skipped"] is True

    # Report script must generate Table 2.2 (CSV + MD) and Figure 2 (PNG)
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    rep = generate_step2_report(runs_dir=runs_dir, tables_dir=tables_dir, figures_dir=figures_dir)
    assert Path(rep["csv_path"]).is_file()
    assert Path(rep["md_path"]).is_file()
    assert Path(rep["fig_path"]).is_file()
