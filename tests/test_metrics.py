"""Unit tests for Step 4B metrics, table aggregation, confusion matrix, and models (Habib)."""
from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from src.analysis.aggregate_tables import (
    aggregate_all,
    compute_macro_f1,
    compute_top1_accuracy,
    is_significant_3seed,
    mean_and_sample_sd,
)
from src.analysis.confusion_matrix import (
    DEFAULT_T05_CLASSES,
    build_confusion_matrix,
    find_most_confused_pair,
    select_best_non_pretrained,
)

try:
    import torch
    import torchvision  # noqa: F401
    from src.train_resnet_ref import build_pretrained_resnet18, make_resnet_preprocess
    from src.train_supervised_baseline import build_supervised_classifier

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _write_run_json(
    runs_dir: Path,
    run_id: str,
    mode: str,
    val_acc: float,
    val_f1: float,
    test_acc: float | None = None,
    test_f1: float | None = None,
    label_fraction: float = 1.0,
    seed: int = 42,
    status: str = "completed",
    trainable_params: int = 1215818,
    input_size: int = 64,
) -> None:
    fm = {
        "best_step": 1000,
        "steps_executed": 1500,
        "best_val_acc": val_acc,
        "best_val_macro_f1": val_f1,
        "trainable_params": trainable_params,
        "total_params": trainable_params,
        "inference_ms_per_img": 0.25,
        "best_checkpoint": f"checkpoints/{run_id}/best_ckpt.pt",
    }
    if test_acc is not None:
        fm["test_acc"] = test_acc
    if test_f1 is not None:
        fm["test_macro_f1"] = test_f1

    payload = {
        "run_id": run_id,
        "member": "Habib" if mode in ("supervised_baseline", "pretrained_resnet18") else "Amr",
        "seed": seed,
        "status": status,
        "training_time_sec": 120.5,
        "peak_vram_mb": 208.2,
        "config": {
            "mode": mode,
            "label_fraction": label_fraction,
            "input_size": input_size,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "seed": seed,
            "trainable_params": trainable_params,
            "total_params": trainable_params,
            "val_leaked": mode == "pretrained_resnet18",
        },
        "final_metrics": fm,
    }
    (runs_dir / f"{run_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


class TestMetricsAndSignificance(unittest.TestCase):
    def test_top1_and_macro_f1_leonberg_newfoundland_collapse(self) -> None:
        # 500 TEST samples (50/class): class 3 (Newfoundland) all predicted as class 2 (Leonberg)
        y_true = [c for c in range(10) for _ in range(50)]
        y_pred = [2 if c == 3 else c for c in y_true]

        acc = compute_top1_accuracy(y_true, y_pred)
        macro_f1, per_class = compute_macro_f1(y_true, y_pred, num_classes=10)

        self.assertAlmostEqual(acc, 0.90, places=6)
        self.assertAlmostEqual(per_class[2], 2.0 / 3.0, places=6)  # TP=50, FP=50, FN=0 -> 2/3
        self.assertAlmostEqual(per_class[3], 0.0, places=6)        # TP=0 -> 0.0
        self.assertAlmostEqual(macro_f1, 13.0 / 15.0, places=6)

    def test_3seed_sample_sd_and_significance_rule(self) -> None:
        # Sample SD uses ddof=1
        mean, sd = mean_and_sample_sd([0.50, 0.52, 0.54])
        self.assertAlmostEqual(mean, 0.52, places=6)
        self.assertAlmostEqual(sd, 0.02, places=6)

        # Tie: 0.540 +/- 0.025 vs 0.518 +/- 0.019 -> gap=0.022 < max_sd=0.025
        sig_tie, gap, threshold = is_significant_3seed(0.540, 0.025, 0.518, 0.019)
        self.assertFalse(sig_tie)
        self.assertAlmostEqual(gap, 0.022, places=6)
        self.assertAlmostEqual(threshold, 0.025, places=6)

        # Real difference: 0.580 +/- 0.011 vs 0.520 +/- 0.011 -> gap=0.060 > 0.011
        sig_win, gap2, threshold2 = is_significant_3seed(0.580, 0.011, 0.520, 0.011)
        self.assertTrue(sig_win)
        self.assertAlmostEqual(gap2, 0.060, places=6)
        self.assertAlmostEqual(threshold2, 0.011, places=6)


class TestAggregateTables(unittest.TestCase):
    def test_aggregate_val_selection_and_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_dir = tmp_path / "runs"
            out_dir = tmp_path / "tables"
            runs_dir.mkdir(parents=True)

            # Non-classifier AE run should be ignored cleanly
            (runs_dir / "run1_default.json").write_text(
                json.dumps({"run_id": "run1_default", "status": "completed", "config": {"latent_dim": 64}}),
                encoding="utf-8",
            )

            # Classifier 1a/1b/2 (100% + 10%)
            _write_run_json(runs_dir, "c1a_lin_100_win", "frozen_linear", 0.45, 0.44, 0.49, 0.48, trainable_params=1290)
            _write_run_json(runs_dir, "c1b_mlp_100_win", "frozen_mlp", 0.53, 0.53, 0.55, 0.54, trainable_params=35594)
            _write_run_json(runs_dir, "c2_ft_100_win", "finetune", 0.76, 0.758, 0.77, 0.765)

            # Classifier 3: Trial A has higher VAL F1 (0.71) than Trial B (0.69), even though B has higher TEST F1 (0.80)
            # Aggregator MUST pick Trial A by VAL Macro-F1 (no TEST leakage)!
            _write_run_json(runs_dir, "c3_sup_100_A", "supervised_baseline", 0.72, 0.71, 0.70, 0.70)
            _write_run_json(runs_dir, "c3_sup_100_B", "supervised_baseline", 0.70, 0.69, 0.80, 0.80)
            _write_run_json(runs_dir, "c3_sup_100_fail", "supervised_baseline", 0.99, 0.99, status="failed")

            # Classifier 4: Pretrained ResNet-18 (VAL leaked)
            _write_run_json(
                runs_dir, "c4_resnet18_100_224", "pretrained_resnet18", 0.98, 0.98, 0.91, 0.909,
                trainable_params=11181642, input_size=224,
            )

            # 10% 3-seed runs for C1a, C2, C3
            for s, v in [(42, 0.35), (123, 0.36), (456, 0.34)]:
                _write_run_json(runs_dir, f"c1a_lin_10pct_s{s}", "frozen_linear", v + 0.01, v, v + 0.03, v + 0.02, 0.1, s, trainable_params=1290)
            for s, v in [(42, 0.60), (123, 0.61), (456, 0.605)]:
                _write_run_json(runs_dir, f"c2_ft_10pct_s{s}", "finetune", v + 0.01, v, v - 0.01, v - 0.015, 0.1, s)
            for s, v in [(42, 0.50), (123, 0.52), (456, 0.51)]:
                _write_run_json(runs_dir, f"c3_sup_10pct_s{s}", "supervised_baseline", v + 0.01, v, v, v - 0.01, 0.1, s)

            summary = aggregate_all(runs_dir=runs_dir, out_dir=out_dir)

            self.assertEqual(summary["winners_100"]["supervised_baseline"], "c3_sup_100_A")
            self.assertTrue((out_dir / "table_1_3.csv").is_file())
            self.assertTrue((out_dir / "table_1_4.csv").is_file())
            self.assertTrue((out_dir / "all_classifier_trials.csv").is_file())

            with open(out_dir / "table_1_3.csv", "r", encoding="utf-8") as f:
                t13 = list(csv.DictReader(f))
            self.assertEqual(len(t13), 5)
            resnet_row = [r for r in t13 if "ResNet-18" in r["classifier"]][0]
            self.assertIn("leaked", resnet_row["val_macro_f1_pct"])
            self.assertIn("TEST only", resnet_row["notes"])

            with open(out_dir / "table_1_4.csv", "r", encoding="utf-8") as f:
                t14 = list(csv.DictReader(f))
            self.assertEqual(len(t14), 3)
            for row in t14:
                self.assertEqual(int(row["num_seeds_10pct"]), 3)
                self.assertIn("±", row["val_macro_f1_10_pct"])


class TestConfusionMatrix(unittest.TestCase):
    def test_select_best_non_pretrained_excludes_resnet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp)
            _write_run_json(runs_dir, "c2_ft_100_win", "finetune", 0.76, 0.758, 0.77, 0.765)
            _write_run_json(runs_dir, "c3_sup_100_win", "supervised_baseline", 0.71, 0.70, 0.72, 0.71)
            _write_run_json(runs_dir, "c4_resnet18_100_224", "pretrained_resnet18", 0.99, 0.99, 0.92, 0.92)

            winner = select_best_non_pretrained(runs_dir)
            self.assertEqual(winner["run_id"], "c2_ft_100_win")

    def test_confusion_matrix_orientation_and_most_confused_pair(self) -> None:
        # True=2 (Leonberg) predicted as 3 (Newfoundland) 9 times; True=3 predicted as 2 7 times
        y_true = [2] * 50 + [3] * 50 + [0] * 50
        y_pred = [2] * 41 + [3] * 9 + [3] * 43 + [2] * 7 + [0] * 50

        cm = build_confusion_matrix(y_true, y_pred, num_classes=10)
        self.assertEqual(cm[2][2], 41)
        self.assertEqual(cm[2][3], 9)
        self.assertEqual(cm[3][2], 7)
        self.assertEqual(cm[0][0], 50)

        pair = find_most_confused_pair(cm, DEFAULT_T05_CLASSES)
        sym = pair["symmetric_pair"]
        self.assertEqual((sym["class_a"], sym["class_b"]), (2, 3))
        self.assertEqual(sym["total_mutual_errors"], 16)
        self.assertEqual(pair["directed_top_error"]["true_class"], 2)
        self.assertEqual(pair["directed_top_error"]["pred_class"], 3)
        self.assertEqual(pair["directed_top_error"]["count"], 9)


class TestTorchModelContracts(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch/torchvision not installed in this environment")
    def test_classifier3_exact_params_and_shape(self) -> None:
        model = build_supervised_classifier(latent_dim=128, channels=(32, 64, 128), head_type="linear", num_classes=10)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(params, 1_215_818)
        x = torch.rand(2, 3, 64, 64)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 10))
        # Verify weights are non-zero (symmetry broken)
        first_conv = next(m for m in model.modules() if isinstance(m, torch.nn.Conv2d))
        self.assertGreater(float(first_conv.weight.std().item()), 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch/torchvision not installed in this environment")
    def test_resnet18_exact_params_and_resolutions(self) -> None:
        model = build_pretrained_resnet18(num_classes=10, pretrained=False)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(params, 11_181_642)

        for res in (64, 224):
            prep = make_resnet_preprocess(input_size=res, device=torch.device("cpu"))
            x = torch.rand(2, 3, 64, 64)
            x_prep = prep(x)
            self.assertEqual(tuple(x_prep.shape), (2, 3, res, res))
            logits = model(x_prep)
            self.assertEqual(tuple(logits.shape), (2, 10))


if __name__ == "__main__":
    unittest.main()
