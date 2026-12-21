"""Unit tests for Milestone 2 tables aggregator, Figure 8 plotter, and m2-final audit."""
from __future__ import annotations

import json
from pathlib import Path

from src.analysis.aggregate_m2_tables import (
    aggregate_m2_all,
    aggregate_table_2_2,
    aggregate_table_2_3,
    aggregate_table_2_4,
    audit_m2_deliverables,
    compute_steps_to_90pct,
    plot_fig8_usefulness,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_compute_steps_to_90pct() -> None:
    hist = [
        {"step": 100, "val_acc": 0.40},
        {"step": 200, "val_acc": 0.72},
        {"step": 300, "val_acc": 0.80},
    ]
    assert compute_steps_to_90pct(hist, best_val_acc=0.80) == 200


def test_aggregate_table_2_2_and_steps_to_90(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    tables_dir = tmp_path / "tables"
    _write_json(
        runs_dir / "m2_s2_adamw_lr3e-3_s42.json",
        {
            "run_id": "m2_s2_adamw_lr3e-3_s42",
            "status": "completed",
            "seed": 42,
            "training_time_sec": 120.5,
            "config": {"step": "step2_optimisers", "optimizer": "AdamW", "lr": 3e-3, "weight_decay": 0.02},
            "history": [
                {"step": 100, "val_acc": 0.50},
                {"step": 200, "val_acc": 0.82},
                {"step": 300, "val_acc": 0.90},
            ],
            "final_metrics": {"best_val_acc": 0.90, "best_val_macro_f1": 0.895, "test_acc": 0.89, "test_macro_f1": 0.888},
        },
    )
    out = aggregate_table_2_2(runs_dir, tables_dir)
    assert out["status"] == "completed"
    assert out["num_runs"] == 1
    assert out["rows"][0]["steps_to_90pct"] == 200
    assert (tables_dir / "table_2_2_optimisers.md").is_file()


def test_aggregate_table_2_3_selects_lower_fid_generator(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    tables_dir = tmp_path / "tables"
    _write_json(
        runs_dir / "vaegan_stable_sn_ttur.json",
        {
            "run_id": "vaegan_stable_sn_ttur",
            "status": "stable",
            "training_time_sec": 198.79,
            "config": {"latent_dim": 128},
            "init_val_metrics": {"val_mse": 0.021871, "val_mae": 0.110782},
            "final_val_metrics": {"val_mse": 0.021748, "val_mae": 0.110942},
        },
    )
    _write_json(
        runs_dir / "vaegan_fail_d_dominance.json",
        {"run_id": "vaegan_fail_d_dominance", "status": "failed"},
    )
    _write_json(
        runs_dir / "step3_eval_gen_summary.json",
        {
            "run_id": "step3_eval_gen_summary",
            "task": "step3_eval_gen",
            "vae": {"fid_5000": 142.5, "classifier_agreement_pct": 48.2},
            "vaegan": {"fid_5000": 118.3, "classifier_agreement_pct": 55.7},
        },
    )
    out = aggregate_table_2_3(runs_dir, tables_dir, vae_runs_dir=None)
    assert out["lower_fid_generator"] == "vaegan"
    assert out["failed_gan_runs"] == ["vaegan_fail_d_dominance"]
    assert (tables_dir / "table_2_3_generation.csv").is_file()


def test_aggregate_table_2_4_slide38_verdicts_and_fig8(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    tables_dir = tmp_path / "tables"
    # Ratio 0: ~65.0 +/- 1.0%, Ratio 1: ~69.0 +/- 1.0% -> gap 4.0 > max(SD) 1.0 => HELP
    for seed, acc0, f10, acc1, f11 in [
        (42, 0.64, 0.63, 0.68, 0.67),
        (123, 0.65, 0.64, 0.69, 0.68),
        (456, 0.66, 0.65, 0.70, 0.69),
    ]:
        _write_json(
            runs_dir / f"m2_s5_r0_s{seed}.json",
            {
                "run_id": f"m2_s5_r0_s{seed}",
                "status": "completed",
                "seed": seed,
                "config": {"step": "step5_usefulness", "ratio": 0, "n_real": 1151, "n_generated": 0},
                "final_metrics": {
                    "best_val_acc": acc0,
                    "best_val_macro_f1": f10,
                    "test_acc": acc0,
                    "test_macro_f1": f10,
                },
            },
        )
        _write_json(
            runs_dir / f"m2_s5_r1_s{seed}.json",
            {
                "run_id": f"m2_s5_r1_s{seed}",
                "status": "completed",
                "seed": seed,
                "config": {
                    "step": "step5_usefulness",
                    "ratio": 1,
                    "n_real": 1151,
                    "n_generated": 1151,
                    "generator_name": "vaegan_stable_sn_ttur",
                },
                "final_metrics": {
                    "best_val_acc": acc1,
                    "best_val_macro_f1": f11,
                    "test_acc": acc1,
                    "test_macro_f1": f11,
                },
            },
        )

    t24 = aggregate_table_2_4(runs_dir, tables_dir)
    assert t24["status"] == "completed"
    assert t24["num_runs"] == 6
    assert t24["verdicts"]["val_macro_f1"]["verdict"] == "HELP (real gain)"
    assert t24["verdicts"]["test_acc"]["significant"] is True

    fig8_path = tmp_path / "fig8_usefulness_10pct.png"
    written = plot_fig8_usefulness(t24, out_path=fig8_path)
    assert written == fig8_path
    assert fig8_path.is_file() and fig8_path.stat().st_size > 10_000


def test_audit_detects_malformed_checkpoints_csv(tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "checkpoints.csv").write_text(
        "run_id,checkpoint,sha256\n"
        "ok_run,ckpt.pt,abc123\n"
        "bad_run,role,ckpt2.pt,def456,2026-12-18\n",
        encoding="utf-8",
    )
    report = audit_m2_deliverables(tmp_path)
    assert report["ready_for_m2_final"] is False
    assert len(report["checkpoints_csv_malformed_rows"]) == 1
    assert report["checkpoints_csv_malformed_rows"][0]["run_id"] == "bad_run"
    assert report["checkpoints_csv_malformed_rows"][0]["num_cols"] == 5


def test_aggregate_m2_all_smoke_on_real_repo_to_tmp(tmp_path: Path) -> None:
    runs_dir = Path("results/runs")
    if not runs_dir.is_dir():
        return
    out_dir = tmp_path / "tables"
    summary = aggregate_m2_all(
        runs_dir=runs_dir,
        out_dir=out_dir,
        vae_runs_dir=Path("results/vae/runs"),
        include_fig8=False,
    )
    assert summary["table_2_1"]["overall_winner_arch"] == "small_resnet"
    assert summary["table_2_1"]["trial_limit_violations"] == {}
    assert (out_dir / "table_2_1_classifiers.csv").is_file()
    assert (out_dir / "table_2_2_optimisers.csv").is_file()
    assert (out_dir / "table_2_3_generation.csv").is_file()
    assert (out_dir / "table_2_4_usefulness.csv").is_file()
