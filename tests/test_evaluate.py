"""Unit and integration tests for earthvision.evaluate."""

from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path
import pickle
from typing import Any, Sequence

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
import torch

from earthvision import evaluate as evaluate_mod
from earthvision.evaluate import (
    aggregate_evaluation_summary,
    benchmark_baseline_inference,
    benchmark_cnn_inference,
    compute_classification_metrics,
    evaluate_checkpoint,
    extract_top_confusions,
    load_checkpoint,
    load_misclassified_samples,
    load_predictions_csv,
    main,
    save_confusion_matrix_plot,
    save_error_gallery_plot,
    save_predictions_csv,
    save_training_curves_plot,
    to_posix_path_str,
)
from earthvision.models import EuroSATCNN, baseline_feature_names, build_baseline_pipeline
from earthvision.preprocessing import BandStandardizer
from earthvision.splits import (
    ALL_BANDS,
    CLASS_NAMES,
    CLASS_TO_IDX,
    RGB_BANDS,
    SampleRecord,
    save_split_csv,
)
from earthvision.train import train_baseline, train_cnn
from tests.conftest import write_synthetic_geotiff


class TestComputeClassificationMetrics:
    def test_matches_hand_calculation_and_sklearn(self) -> None:
        # Hand-worked 3-class example with unequal class supports (3, 2, 1):
        #   class_names = ["Alpha", "Beta", "Gamma"]  (indices 0, 1, 2)
        #   y_true = [0, 0, 0, 1, 1, 2]
        #   y_pred = [0, 0, 1, 1, 0, 2]
        #
        # Confusion matrix (rows = true, cols = pred):
        #   Alpha (0): [2, 1, 0]  (TP=2, FN=1, FP=1 from sample idx 4)
        #   Beta  (1): [1, 1, 0]  (TP=1, FN=1, FP=1 from sample idx 2)
        #   Gamma (2): [0, 0, 1]  (TP=1, FN=0, FP=0)
        #
        # Overall:
        #   num_samples = 6
        #   accuracy = (2 + 1 + 1) / 6 = 4 / 6 = 2 / 3
        #
        # Per-class:
        #   Alpha: P = 2/3, R = 2/3, F1 = 2*(2/3)*(2/3) / (4/3) = 2/3, support = 3
        #   Beta:  P = 1/2, R = 1/2, F1 = 2*(1/2)*(1/2) / 1     = 1/2, support = 2
        #   Gamma: P = 1/1, R = 1/1, F1 = 1.0,                       support = 1
        #
        # Aggregates:
        #   macro_f1    = (2/3 + 1/2 + 1) / 3 = (13 / 6) / 3 = 13 / 18
        #   weighted_f1 = (3*(2/3) + 2*(1/2) + 1*1) / 6 = (2 + 1 + 1) / 6 = 4 / 6 = 2 / 3
        class_names = ("Alpha", "Beta", "Gamma")
        y_true = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
        y_pred = np.array([0, 0, 1, 1, 0, 2], dtype=np.int64)

        metrics = compute_classification_metrics(y_true, y_pred, class_names=class_names)

        assert metrics["num_samples"] == 6
        assert metrics["class_names"] == list(class_names)
        assert metrics["confusion_matrix"] == [
            [2, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
        ]
        np.testing.assert_allclose(metrics["accuracy"], 2.0 / 3.0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(metrics["macro_f1"], 13.0 / 18.0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(metrics["weighted_f1"], 2.0 / 3.0, rtol=1e-12, atol=1e-12)

        expected_per_class = {
            "Alpha": (2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 3),
            "Beta": (0.5, 0.5, 0.5, 2),
            "Gamma": (1.0, 1.0, 1.0, 1),
        }
        for name, (exp_p, exp_r, exp_f1, exp_sup) in expected_per_class.items():
            got = metrics["per_class"][name]
            np.testing.assert_allclose(got["precision"], exp_p, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got["recall"], exp_r, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got["f1"], exp_f1, rtol=1e-12, atol=1e-12)
            assert got["support"] == exp_sup

        # Cross-check against scikit-learn directly.
        labels = [0, 1, 2]
        np.testing.assert_allclose(metrics["accuracy"], accuracy_score(y_true, y_pred), rtol=1e-12)
        np.testing.assert_allclose(
            metrics["macro_f1"],
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            metrics["weighted_f1"],
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
            rtol=1e-12,
        )
        p, r, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        for idx, name in enumerate(class_names):
            np.testing.assert_allclose(metrics["per_class"][name]["precision"], p[idx], rtol=1e-12)
            np.testing.assert_allclose(metrics["per_class"][name]["recall"], r[idx], rtol=1e-12)
            np.testing.assert_allclose(metrics["per_class"][name]["f1"], f1[idx], rtol=1e-12)
            assert metrics["per_class"][name]["support"] == int(sup[idx])
        assert metrics["confusion_matrix"] == confusion_matrix(y_true, y_pred, labels=labels).tolist()

    def test_zero_support_class_handled_without_crash(self) -> None:
        # Class "Gamma" (index 2) has support=0 and zero predictions:
        #   y_true = [0, 0, 1], y_pred = [0, 1, 1]
        #   Alpha: P=1.0, R=0.5, F1=2/3, support=2
        #   Beta:  P=0.5, R=1.0, F1=2/3, support=1
        #   Gamma: P=0.0, R=0.0, F1=0.0, support=0
        #   macro_f1 = (2/3 + 2/3 + 0) / 3 = 4 / 9
        class_names = ("Alpha", "Beta", "Gamma")
        metrics = compute_classification_metrics([0, 0, 1], [0, 1, 1], class_names=class_names)

        assert metrics["num_samples"] == 3
        np.testing.assert_allclose(metrics["accuracy"], 2.0 / 3.0, rtol=1e-12)
        np.testing.assert_allclose(metrics["macro_f1"], 4.0 / 9.0, rtol=1e-12)
        assert metrics["per_class"]["Gamma"] == {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "support": 0,
        }
        assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 0]]

    def test_rejects_invalid_inputs(self) -> None:
        class_names = ("Alpha", "Beta", "Gamma")
        with pytest.raises(ValueError, match="lengths must match"):
            compute_classification_metrics([0, 1], [0], class_names=class_names)
        with pytest.raises(ValueError, match="empty"):
            compute_classification_metrics([], [], class_names=class_names)
        with pytest.raises(ValueError, match="1D"):
            compute_classification_metrics([[0, 1]], [[0, 1]], class_names=class_names)  # type: ignore[arg-type]
        for bad_idx in (-1, 3):
            with pytest.raises(ValueError, match="indices must be in 0..2"):
                compute_classification_metrics([0, bad_idx], [0, 1], class_names=class_names)
            with pytest.raises(ValueError, match="indices must be in 0..2"):
                compute_classification_metrics([0, 1], [0, bad_idx], class_names=class_names)
        for bad_arr in (
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([True, False], dtype=bool),
            np.array(["0", "1"]),
        ):
            with pytest.raises(ValueError, match="integer class indices"):
                compute_classification_metrics(bad_arr, [0, 1], class_names=class_names)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_classification_metrics([0, 1], [0, 1], class_names="AB")
        with pytest.raises(ValueError, match="at least 2"):
            compute_classification_metrics([0, 0], [0, 0], class_names=("OnlyOne",))
        with pytest.raises(ValueError, match="duplicates"):
            compute_classification_metrics([0, 1], [0, 1], class_names=("Dup", "Dup"))


class TestSavePredictionsCsv:
    def test_writes_exact_header_formatting_and_utf8_lf(
        self,
        tmp_path: Path,
        record_factory,
    ) -> None:
        records = [
            record_factory(1, CLASS_NAMES[0], split="val"),
            record_factory(2, CLASS_NAMES[3], split="val"),
        ]
        y_pred = np.array([0, 5], dtype=np.int64)
        probs = np.zeros((2, len(CLASS_NAMES)), dtype=np.float64)
        probs[0, 0] = 0.875
        probs[0, 1] = 0.125
        probs[1, 5] = 0.6543219
        probs[1, 3] = 0.3456781

        out_csv = tmp_path / "nested" / "val_predictions.csv"
        save_predictions_csv(out_csv, records, y_pred, probs, class_names=CLASS_NAMES)

        raw = out_csv.read_bytes()
        assert b"\r\n" not in raw

        with out_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))

        expected_header = [
            "sample_id",
            "rel_path",
            "true_label",
            "true_idx",
            "pred_label",
            "pred_idx",
            *[f"prob_{name}" for name in CLASS_NAMES],
        ]
        assert rows[0] == expected_header
        assert len(rows) == 3

        assert rows[1][:6] == [
            records[0].sample_id,
            records[0].rel_path,
            CLASS_NAMES[0],
            "0",
            CLASS_NAMES[0],
            "0",
        ]
        assert rows[1][6] == "0.875000"
        assert rows[1][7] == "0.125000"

        assert rows[2][:6] == [
            records[1].sample_id,
            records[1].rel_path,
            CLASS_NAMES[3],
            "3",
            CLASS_NAMES[5],
            "5",
        ]
        assert rows[2][6 + 5] == "0.654322"
        assert rows[2][6 + 3] == "0.345678"

    def test_rejects_mismatches_non_finite_probs_and_bad_records(
        self,
        tmp_path: Path,
        record_factory,
    ) -> None:
        rec = record_factory(1, CLASS_NAMES[0], split="val")
        valid_probs = np.full((1, len(CLASS_NAMES)), 0.1, dtype=np.float64)

        with pytest.raises(ValueError, match="empty"):
            save_predictions_csv(tmp_path / "a.csv", [], [], valid_probs)
        with pytest.raises(ValueError, match="does not match records length"):
            save_predictions_csv(tmp_path / "b.csv", [rec], [0, 1], valid_probs)
        with pytest.raises(ValueError, match="probs must have shape"):
            save_predictions_csv(
                tmp_path / "c.csv",
                [rec],
                [0],
                np.ones((1, 3), dtype=np.float64),
            )
        for bad_val in (np.nan, np.inf):
            bad_probs = valid_probs.copy()
            bad_probs[0, 2] = bad_val
            with pytest.raises(ValueError, match="non-finite"):
                save_predictions_csv(tmp_path / "d.csv", [rec], [0], bad_probs)

        # Record label mismatches custom class_names at label_idx=0.
        with pytest.raises(ValueError, match="mismatches class_names"):
            save_predictions_csv(
                tmp_path / "e.csv",
                [rec],
                [0],
                np.array([[0.9, 0.1]], dtype=np.float64),
                class_names=("NotAnnualCrop", "Forest"),
            )


class TestSaveConfusionMatrixPlot:
    def test_creates_valid_headless_png(self, tmp_path: Path) -> None:
        class_names = ("Alpha", "Beta", "Gamma")
        cm = np.array([[5, 1, 0], [0, 3, 2], [0, 0, 0]], dtype=np.int64)
        out_png = tmp_path / "figs" / "cm.png"

        save_confusion_matrix_plot(cm, class_names, out_png, title="Test CM")

        assert out_png.is_file()
        raw = out_png.read_bytes()
        assert len(raw) > 100
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    def test_rejects_invalid_matrix(self, tmp_path: Path) -> None:
        class_names = ("Alpha", "Beta", "Gamma")
        with pytest.raises(ValueError, match="shape"):
            save_confusion_matrix_plot(np.ones((2, 2)), class_names, tmp_path / "a.png", title="x")
        with pytest.raises(ValueError, match="shape"):
            save_confusion_matrix_plot([1, 2, 3], class_names, tmp_path / "b.png", title="x")  # type: ignore[arg-type]

        neg = np.eye(3, dtype=np.int64)
        neg[0, 1] = -1
        with pytest.raises(ValueError, match="non-negative"):
            save_confusion_matrix_plot(neg, class_names, tmp_path / "c.png", title="x")

        non_finite = np.eye(3, dtype=np.float64)
        non_finite[1, 1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            save_confusion_matrix_plot(non_finite, class_names, tmp_path / "d.png", title="x")


class TestSaveTrainingCurvesPlot:
    @staticmethod
    def _sample_history() -> list[dict[str, float | int]]:
        return [
            {
                "epoch": 1,
                "train_loss": 1.8,
                "train_accuracy": 0.35,
                "val_loss": 1.6,
                "val_accuracy": 0.40,
                "val_macro_f1": 0.38,
            },
            {
                "epoch": 2,
                "train_loss": 1.2,
                "train_accuracy": 0.60,
                "val_loss": 1.1,
                "val_accuracy": 0.65,
                "val_macro_f1": 0.63,
            },
            {
                "epoch": 3,
                "train_loss": 0.9,
                "train_accuracy": 0.72,
                "val_loss": 1.15,
                "val_accuracy": 0.62,
                "val_macro_f1": 0.60,
            },
        ]

    @pytest.mark.parametrize("best_epoch", [2, None])
    def test_creates_valid_headless_png(self, tmp_path: Path, best_epoch: int | None) -> None:
        out_png = tmp_path / "figs" / f"curves_{best_epoch}.png"
        save_training_curves_plot(
            self._sample_history(),
            out_png,
            title="Training Curves",
            best_epoch=best_epoch,
        )
        assert out_png.is_file()
        raw = out_png.read_bytes()
        assert len(raw) > 100
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    def test_rejects_invalid_history_and_best_epoch(self, tmp_path: Path) -> None:
        valid_entry = self._sample_history()[0]

        for empty_history in ([], "not_a_list"):
            with pytest.raises(ValueError, match="non-empty sequence"):
                save_training_curves_plot(
                    empty_history,  # type: ignore[arg-type]
                    tmp_path / "empty.png",
                    title="x",
                )

        with pytest.raises(ValueError, match="must be a mapping"):
            save_training_curves_plot(
                ["bad_entry"],  # type: ignore[list-item]
                tmp_path / "nonmap.png",
                title="x",
            )

        for req_key in (
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "val_macro_f1",
        ):
            missing_entry = dict(valid_entry)
            missing_entry.pop(req_key)
            with pytest.raises(ValueError, match="missing required keys"):
                save_training_curves_plot([missing_entry], tmp_path / "missing.png", title="x")

        bool_epoch_entry = {**valid_entry, "epoch": True}
        with pytest.raises(ValueError, match="must be an integer"):
            save_training_curves_plot([bool_epoch_entry], tmp_path / "bool_epoch.png", title="x")

        for metric_key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1"):
            bool_metric = {**valid_entry, metric_key: True}
            with pytest.raises(ValueError, match="must be numeric"):
                save_training_curves_plot([bool_metric], tmp_path / "bool_metric.png", title="x")

            for non_finite in (float("nan"), float("inf"), float("-inf")):
                bad_metric = {**valid_entry, metric_key: non_finite}
                with pytest.raises(ValueError, match="must be finite"):
                    save_training_curves_plot([bad_metric], tmp_path / "nonfinite.png", title="x")

        for bad_best_epoch in (True, False, 0, -1, "2", 1.5):
            with pytest.raises(ValueError, match="best_epoch"):
                save_training_curves_plot(
                    [valid_entry],
                    tmp_path / "bad_best.png",
                    title="x",
                    best_epoch=bad_best_epoch,  # type: ignore[arg-type]
                )


def _create_synthetic_eval_dataset(
    base_dir: Path,
    *,
    inject_test_error: bool = False,
) -> tuple[Path, Path]:
    """Create a tiny 10-class 13-band synthetic dataset with train/val/test rows."""
    data_root = base_dir / "raw"
    split_csv = base_dir / "splits" / "synthetic_split.csv"
    records: list[SampleRecord] = []

    sample_counter = 1
    split_plan = (("train", 2), ("val", 1), ("test", 1))
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        for split_name, count in split_plan:
            for k in range(count):
                stem = f"{cls_name}/{cls_name}_{sample_counter}"
                rel_path = f"{stem}.tif"
                effective_cls = cls_idx
                if inject_test_error and split_name == "test" and cls_idx in (0, 1):
                    # Swap signal levels on two test classes so models misclassify deterministically.
                    effective_cls = 9 if cls_idx == 0 else 8
                base_val = 500 + effective_cls * 400 + k * 25
                patch = np.zeros((len(ALL_BANDS), 8, 8), dtype=np.uint16)
                gradient = np.arange(64, dtype=np.uint16).reshape(8, 8) * np.uint16(3)
                for b_idx in range(len(ALL_BANDS)):
                    patch[b_idx] = np.uint16(base_val + b_idx * 50) + gradient

                write_synthetic_geotiff(data_root / rel_path, patch)
                records.append(
                    SampleRecord(
                        sample_id=stem,
                        rel_path=rel_path,
                        label=cls_name,
                        label_idx=CLASS_TO_IDX[cls_name],
                        split=split_name,
                        crs="EPSG:32632",
                        centroid_x=500_000.0 + sample_counter * 100.0,
                        centroid_y=5_000_000.0 + sample_counter * 100.0,
                        spatial_group=f"grp_{split_name}_{cls_idx}_{k}",
                    )
                )
                sample_counter += 1

    save_split_csv(records, split_csv)
    return data_root, split_csv


def _make_baseline_cfg(
    data_root: Path,
    split_csv: Path,
    output_root: Path,
    checkpoint_root: Path,
    *,
    bands: tuple[str, ...] = RGB_BANDS,
    seed: int = 17,
) -> dict[str, Any]:
    return {
        "model_family": "baseline",
        "data_root": str(data_root),
        "split_csv": str(split_csv),
        "require_disjoint_groups": True,
        "bands": list(bands),
        "seed": seed,
        "output_root": str(output_root),
        "checkpoint_root": str(checkpoint_root),
        "model": {
            "type": "rf",
            "params": {"n_estimators": 6, "n_jobs": 1},
        },
        "io": {"max_workers": 1},
    }


def _make_cnn_cfg(
    data_root: Path,
    split_csv: Path,
    output_root: Path,
    checkpoint_root: Path,
    *,
    bands: tuple[str, ...] = ALL_BANDS,
    seed: int = 17,
    epochs: int = 2,
) -> dict[str, Any]:
    return {
        "model_family": "cnn",
        "data_root": str(data_root),
        "split_csv": str(split_csv),
        "require_disjoint_groups": True,
        "bands": list(bands),
        "seed": seed,
        "output_root": str(output_root),
        "checkpoint_root": str(checkpoint_root),
        "model": {
            "type": "eurosat_cnn",
            "params": {"channels": [8, 16], "convs_per_stage": 1, "dropout": 0.0},
        },
        "training": {
            "epochs": epochs,
            "batch_size": 4,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "min_lr": 1e-5,
            "early_stopping_patience": None,
            "augment": False,
            "device": "cpu",
            "deterministic": True,
        },
        "io": {"max_workers": 1, "preload": True, "num_workers": 0},
    }


class TestLoadCheckpoint:
    def test_reconstructs_cnn_pt_checkpoint_with_weights_only_and_matching_logits(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        data_root, split_csv = _create_synthetic_eval_dataset(tmp_path / "dataset")
        cnn_res = train_cnn(
            _make_cnn_cfg(data_root, split_csv, tmp_path / "runs", tmp_path / "ckpts"),
            run_id="cnn_load_test",
        )
        ckpt_path = Path(cnn_res["checkpoint_path"])

        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ref_model = EuroSATCNN(**raw_ckpt["model_kwargs"])
        ref_model.load_state_dict(raw_ckpt["model_state_dict"])
        ref_model.eval()

        weights_only_flags: list[Any] = []
        real_torch_load = torch.load

        def _spy_torch_load(*args: Any, **kwargs: Any) -> Any:
            weights_only_flags.append(kwargs.get("weights_only"))
            return real_torch_load(*args, **kwargs)

        monkeypatch.setattr(evaluate_mod.torch, "load", _spy_torch_load)
        loaded = load_checkpoint(ckpt_path, device="cpu")

        assert weights_only_flags == [True]
        assert loaded["model"].training is False
        assert isinstance(loaded["standardizer"], BandStandardizer)
        assert loaded["standardizer"].bands == ALL_BANDS
        assert loaded["bands"] == ALL_BANDS
        assert loaded["class_names"] == CLASS_NAMES
        assert loaded["device"] == torch.device("cpu")

        gen = torch.Generator(device="cpu").manual_seed(99)
        x = torch.randn((2, len(ALL_BANDS), 8, 8), generator=gen, dtype=torch.float32)
        with torch.inference_mode():
            ref_logits = ref_model(x)
            loaded_logits = loaded["model"](x)
        torch.testing.assert_close(loaded_logits, ref_logits, rtol=0.0, atol=0.0)

    def test_reconstructs_baseline_pkl_checkpoint(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_synthetic_eval_dataset(tmp_path / "dataset")
        rf_res = train_baseline(
            _make_baseline_cfg(data_root, split_csv, tmp_path / "runs", tmp_path / "ckpts"),
            run_id="rf_load_test",
        )
        ckpt_path = Path(rf_res["checkpoint_path"])

        with ckpt_path.open("rb") as f:
            raw_ckpt = pickle.load(f)
        loaded = load_checkpoint(ckpt_path)

        assert loaded["bands"] == RGB_BANDS
        assert loaded["feature_names"] == baseline_feature_names(RGB_BANDS)
        assert loaded["class_names"] == CLASS_NAMES

        rng = np.random.default_rng(123)
        x_feat = rng.normal(size=(3, len(loaded["feature_names"]))).astype(np.float32)
        np.testing.assert_allclose(
            loaded["pipeline"].predict_proba(x_feat),
            raw_ckpt["pipeline"].predict_proba(x_feat),
            rtol=0.0,
            atol=0.0,
        )

    def test_rejects_missing_unsupported_and_corrupted_checkpoints(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            load_checkpoint(tmp_path / "does_not_exist.pt")

        bad_suffix = tmp_path / "model.onnx"
        bad_suffix.write_bytes(b"dummy")
        with pytest.raises(ValueError, match="Unsupported checkpoint suffix"):
            load_checkpoint(bad_suffix)

        data_root, split_csv = _create_synthetic_eval_dataset(tmp_path / "dataset")
        cnn_res = train_cnn(
            _make_cnn_cfg(data_root, split_csv, tmp_path / "runs", tmp_path / "ckpts", epochs=1),
            run_id="cnn_corrupt_src",
        )
        rf_res = train_baseline(
            _make_baseline_cfg(data_root, split_csv, tmp_path / "runs", tmp_path / "ckpts"),
            run_id="rf_corrupt_src",
        )

        valid_pt = torch.load(cnn_res["checkpoint_path"], map_location="cpu", weights_only=True)
        valid_pkl = pickle.loads(Path(rf_res["checkpoint_path"]).read_bytes())

        # Corrupted .pt variants
        non_map_pt = tmp_path / "non_map.pt"
        torch.save(["not", "a", "dict"], non_map_pt)
        with pytest.raises(ValueError, match="Expected mapping"):
            load_checkpoint(non_map_pt)

        rgb_std_dict = {
            **valid_pt["standardizer"],
            "bands": list(RGB_BANDS),
            "mean": valid_pt["standardizer"]["mean"][:3],
            "std": valid_pt["standardizer"]["std"][:3],
        }
        pt_cases: list[tuple[str, dict[str, Any], str]] = [
            ("wrong_family", {**valid_pt, "model_family": "baseline"}, "model_family"),
            ("missing_key", {k: v for k, v in valid_pt.items() if k != "split_csv"}, "missing required keys"),
            ("bad_classes", {**valid_pt, "class_names": list(reversed(CLASS_NAMES))}, "class_names"),
            ("bad_bands", {**valid_pt, "bands": list(RGB_BANDS)}, "standardizer bands"),
            (
                "bad_std_bands",
                {**valid_pt, "standardizer": {**valid_pt["standardizer"], "bands": list(reversed(ALL_BANDS))}},
                "standardizer bands",
            ),
            (
                "bad_std_shape",
                {**valid_pt, "standardizer": {**valid_pt["standardizer"], "bands": list(RGB_BANDS)}},
                "shape mismatch",
            ),
            (
                "bad_in_channels",
                {**valid_pt, "bands": list(RGB_BANDS), "standardizer": rgb_std_dict},
                "in_channels",
            ),
            ("unknown_band", {**valid_pt, "bands": ["B04", "B99"]}, "Unknown"),
        ]
        for tag, payload, match_pat in pt_cases:
            bad_pt = tmp_path / f"{tag}.pt"
            torch.save(payload, bad_pt)
            with pytest.raises(ValueError, match=match_pat):
                load_checkpoint(bad_pt)

        # Corrupted .pkl variants
        non_map_pkl = tmp_path / "non_map.pkl"
        non_map_pkl.write_bytes(pickle.dumps([1, 2, 3]))
        with pytest.raises(ValueError, match="Expected mapping"):
            load_checkpoint(non_map_pkl)

        bad_pipeline = pickle.loads(pickle.dumps(valid_pkl["pipeline"]))
        bad_pipeline.named_steps["clf"].classes_ = np.arange(len(CLASS_NAMES) - 1, dtype=np.int64)

        pkl_cases: list[tuple[str, dict[str, Any], str]] = [
            ("pkl_wrong_family", {**valid_pkl, "model_family": "cnn"}, "model_family"),
            ("pkl_missing_key", {k: v for k, v in valid_pkl.items() if k != "feature_names"}, "missing required keys"),
            ("pkl_bad_classes", {**valid_pkl, "class_names": list(reversed(CLASS_NAMES))}, "class_names"),
            ("pkl_bad_bands", {**valid_pkl, "bands": list(ALL_BANDS)}, "feature_names"),
            (
                "pkl_bad_feat_names",
                {**valid_pkl, "feature_names": list(reversed(valid_pkl["feature_names"]))},
                "feature_names",
            ),
            ("pkl_bad_pipe_classes", {**valid_pkl, "pipeline": bad_pipeline}, "classes_"),
        ]
        for tag, payload, match_pat in pkl_cases:
            bad_pkl = tmp_path / f"{tag}.pkl"
            bad_pkl.write_bytes(pickle.dumps(payload))
            with pytest.raises(ValueError, match=match_pat):
                load_checkpoint(bad_pkl)


class TestErrorAnalysisHelpers:
    def test_extract_top_confusions_exact_counts_pct_sorting_and_validation(self) -> None:
        class_names = ("Alpha", "Beta", "Gamma", "Delta")
        cm = np.array(
            [
                [5, 2, 0, 2],  # row_total=9: (Alpha->Beta: 2, Alpha->Delta: 2) -> 22.2222%
                [3, 4, 1, 0],  # row_total=8: (Beta->Alpha: 3 -> 37.5%, Beta->Gamma: 1 -> 12.5%)
                [2, 0, 6, 0],  # row_total=8: (Gamma->Alpha: 2 -> 25.0%)
                [0, 0, 0, 0],  # row_total=0: all zero
            ],
            dtype=np.int64,
        )

        all_pairs = extract_top_confusions(cm, class_names, top_k=10)
        assert all_pairs == [
            {"true_label": "Beta", "pred_label": "Alpha", "count": 3, "row_pct": 37.5},
            {"true_label": "Alpha", "pred_label": "Beta", "count": 2, "row_pct": 22.2222},
            {"true_label": "Alpha", "pred_label": "Delta", "count": 2, "row_pct": 22.2222},
            {"true_label": "Gamma", "pred_label": "Alpha", "count": 2, "row_pct": 25.0},
            {"true_label": "Beta", "pred_label": "Gamma", "count": 1, "row_pct": 12.5},
        ]
        assert extract_top_confusions(cm, class_names, top_k=3) == all_pairs[:3]

        with pytest.raises(ValueError, match="top_k"):
            extract_top_confusions(cm, class_names, top_k=0)
        with pytest.raises(ValueError, match="top_k"):
            extract_top_confusions(cm, class_names, top_k=-2)
        with pytest.raises(ValueError, match="top_k"):
            extract_top_confusions(cm, class_names, top_k=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="shape"):
            extract_top_confusions(np.ones((2, 2)), class_names)
        with pytest.raises(ValueError, match="non-negative"):
            extract_top_confusions(np.array([[1, -1], [0, 1]]), ("A", "B"))
        with pytest.raises(ValueError, match="finite"):
            extract_top_confusions(np.array([[1.0, np.nan], [0.0, 1.0]]), ("A", "B"))

    def test_load_misclassified_samples_filters_sorts_tiebreaks_and_validates(
        self,
        tmp_path: Path,
        record_factory,
    ) -> None:
        records = [
            record_factory(1, CLASS_NAMES[0], split="test"),  # AnnualCrop -> correct
            record_factory(2, CLASS_NAMES[0], split="test"),  # AnnualCrop -> pred Forest (0.80)
            record_factory(1, CLASS_NAMES[2], split="test"),  # HerbaceousVegetation -> pred Forest (0.80)
            record_factory(3, CLASS_NAMES[1], split="test"),  # Forest -> pred AnnualCrop (0.92)
            record_factory(4, CLASS_NAMES[1], split="test"),  # Forest -> correct
        ]
        y_pred = np.array([0, 1, 1, 0, 1], dtype=np.int64)
        probs = np.full((5, len(CLASS_NAMES)), 0.01, dtype=np.float64)
        # Row 0 (correct)
        probs[0, 0] = 0.91
        # Row 1 (AnnualCrop/AnnualCrop_2 -> Forest, conf=0.80, true_prob=0.12)
        probs[1, 1] = 0.80
        probs[1, 0] = 0.12
        # Row 2 (HerbaceousVegetation/HerbaceousVegetation_1 -> Forest, conf=0.80, true_prob=0.11)
        probs[2, 1] = 0.80
        probs[2, 2] = 0.11
        # Row 3 (Forest/Forest_3 -> AnnualCrop, conf=0.92, true_prob=0.05)
        probs[3, 0] = 0.92
        probs[3, 1] = 0.05
        # Row 4 (correct)
        probs[4, 1] = 0.91

        preds_csv = tmp_path / "test_predictions.csv"
        save_predictions_csv(preds_csv, records, y_pred, probs, class_names=CLASS_NAMES)

        errors = load_misclassified_samples(preds_csv)
        assert [e["sample_id"] for e in errors] == [
            records[3].sample_id,
            records[1].sample_id,  # AnnualCrop/AnnualCrop_2 < HerbaceousVegetation/... on tie
            records[2].sample_id,
        ]
        np.testing.assert_allclose(errors[0]["pred_confidence"], 0.92, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(errors[0]["true_prob"], 0.05, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(errors[1]["pred_confidence"], 0.80, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(errors[1]["true_prob"], 0.12, rtol=1e-6, atol=1e-6)
        assert all(e["true_idx"] != e["pred_idx"] for e in errors)

        top2 = load_misclassified_samples(preds_csv, top_k=2)
        assert [e["sample_id"] for e in top2] == [records[3].sample_id, records[1].sample_id]

        with pytest.raises(FileNotFoundError, match="not found"):
            load_misclassified_samples(tmp_path / "missing.csv")
        with pytest.raises(ValueError, match="top_k"):
            load_misclassified_samples(preds_csv, top_k=0)

        missing_col_csv = tmp_path / "missing_col.csv"
        missing_col_csv.write_text("sample_id,rel_path,true_label,true_idx,pred_idx\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing columns"):
            load_misclassified_samples(missing_col_csv)

        missing_prob_csv = tmp_path / "missing_prob.csv"
        missing_prob_csv.write_text(
            "sample_id,rel_path,true_label,true_idx,pred_label,pred_idx,prob_AnnualCrop\n"
            "a,a.tif,AnnualCrop,0,Forest,1,0.1\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="missing probability columns"):
            load_misclassified_samples(missing_prob_csv)

        nonfinite_csv = tmp_path / "nonfinite.csv"
        nonfinite_csv.write_text(
            "sample_id,rel_path,true_label,true_idx,pred_label,pred_idx,prob_AnnualCrop,prob_Forest\n"
            "a,a.tif,AnnualCrop,0,Forest,1,0.1,nan\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Non-finite"):
            load_misclassified_samples(nonfinite_csv)

    def test_save_error_gallery_plot_renders_and_validates(
        self,
        tmp_path: Path,
        make_banded_patch_array,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        data_root = tmp_path / "raw"
        errors: list[dict[str, Any]] = []
        for idx in range(13):
            rel_path = f"AnnualCrop/sample_{idx}.tif"
            write_synthetic_geotiff(
                data_root / rel_path,
                make_banded_patch_array(len(ALL_BANDS), 8, 8, offset=idx * 50),
            )
            errors.append(
                {
                    "sample_id": f"AnnualCrop/sample_{idx}",
                    "rel_path": rel_path,
                    "true_label": "AnnualCrop",
                    "pred_label": "Forest",
                    "pred_confidence": 0.9 - idx * 0.02,
                }
            )

        # 0 errors -> returns False without writing file.
        empty_out = tmp_path / "empty_gallery.png"
        assert save_error_gallery_plot([], data_root, empty_out, title="Empty") is False
        assert not empty_out.exists()

        created_figs: list[Any] = []
        real_figure = evaluate_mod.Figure

        def _spy_figure(*args: Any, **kwargs: Any) -> Any:
            fig = real_figure(*args, **kwargs)
            created_figs.append(fig)
            return fig

        monkeypatch.setattr(evaluate_mod, "Figure", _spy_figure)

        # 5 errors -> 2x4 grid, 5 visible axes + 3 hidden axes.
        out_5 = tmp_path / "gallery_5.png"
        assert save_error_gallery_plot(errors[:5], data_root, out_5, title="5 Errors") is True
        raw_5 = out_5.read_bytes()
        assert len(raw_5) > 100
        assert raw_5[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(created_figs[-1].axes) == 8
        assert [ax.axison for ax in created_figs[-1].axes] == [True] * 5 + [False] * 3

        # 13 errors with default max_samples=12 -> 3x4 grid, 12 visible axes.
        out_12 = tmp_path / "gallery_12.png"
        assert save_error_gallery_plot(errors, data_root, out_12, title="12 Errors") is True
        raw_12 = out_12.read_bytes()
        assert len(raw_12) > 100
        assert raw_12[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(created_figs[-1].axes) == 12
        assert [ax.axison for ax in created_figs[-1].axes] == [True] * 12

        # Validation guards
        for bad_max in (0, -1, True):
            with pytest.raises(ValueError, match="max_samples"):
                save_error_gallery_plot(errors[:1], data_root, tmp_path / "x.png", title="x", max_samples=bad_max)  # type: ignore[arg-type]
        for bad_scale in (0.0, -10.0, float("nan"), float("inf"), True, "2750"):
            with pytest.raises(ValueError, match="display_scale_dn"):
                save_error_gallery_plot(
                    errors[:1],
                    data_root,
                    tmp_path / "y.png",
                    title="x",
                    display_scale_dn=bad_scale,  # type: ignore[arg-type]
                )
        with pytest.raises(FileNotFoundError, match="does not exist"):
            save_error_gallery_plot(errors[:1], tmp_path / "missing_root", tmp_path / "z.png", title="x")


class TestInferenceBenchmarking:
    def test_benchmark_cnn_inference_schema_and_validation(self) -> None:
        model = EuroSATCNN(
            in_channels=13,
            num_classes=10,
            channels=(8,),
            convs_per_stage=1,
            dropout=0.0,
        )
        res = benchmark_cnn_inference(
            model,
            in_channels=13,
            patch_size=8,
            batch_sizes=(1, 4),
            device="cpu",
            warmup_iters=1,
            timed_iters=4,
            seed=11,
        )
        # Must be JSON-serializable.
        json.dumps(res)

        assert res["scope"] == "model_forward_only"
        assert res["excludes"] == ["geotiff_io", "band_standardization"]

        hw = res["hardware"]
        for key in ("platform", "machine", "processor", "cpu_count", "device", "torch_num_threads"):
            assert key in hw
        assert hw["device"] == "cpu"
        assert isinstance(hw["torch_num_threads"], int) and hw["torch_num_threads"] >= 1

        assert set(res["batches"].keys()) == {"batch_1", "batch_4"}
        for bs, key in ((1, "batch_1"), (4, "batch_4")):
            b = res["batches"][key]
            assert b["batch_size"] == bs
            assert b["input_shape"] == [bs, 13, 8, 8]
            for metric_key in (
                "mean_ms_per_batch",
                "median_ms_per_batch",
                "mean_ms_per_patch",
                "median_ms_per_patch",
                "patches_per_sec",
            ):
                val = b[metric_key]
                assert math.isfinite(val) and val > 0.0
            assert math.isfinite(b["std_ms_per_batch"]) and b["std_ms_per_batch"] >= 0.0

        for bad_batches in ((), [], [0], [-1], "1"):
            with pytest.raises(ValueError):
                benchmark_cnn_inference(model, 13, batch_sizes=bad_batches)  # type: ignore[arg-type]
        for bad_warmup in (-1, True):
            with pytest.raises(ValueError, match="warmup_iters"):
                benchmark_cnn_inference(model, 13, warmup_iters=bad_warmup)  # type: ignore[arg-type]
        for bad_timed in (0, -1, True):
            with pytest.raises(ValueError, match="timed_iters"):
                benchmark_cnn_inference(model, 13, timed_iters=bad_timed)  # type: ignore[arg-type]

    def test_benchmark_baseline_inference_synthetic_and_real_patches(self) -> None:
        rng = np.random.default_rng(7)
        x_train = rng.normal(loc=1000.0, scale=200.0, size=(20, 15)).astype(np.float32)
        y_train = np.arange(20, dtype=np.int64) % 10
        pipeline = build_baseline_pipeline("rf", {"n_estimators": 5, "n_jobs": 1}, seed=7)
        pipeline.fit(x_train, y_train)

        res_syn = benchmark_baseline_inference(
            pipeline,
            num_bands=3,
            patch_size=8,
            batch_sizes=(1, 4),
            warmup_iters=1,
            timed_iters=4,
            seed=7,
        )
        json.dumps(res_syn)
        assert res_syn["scope"] == "feature_extract_plus_predict_proba"
        assert res_syn["excludes"] == ["geotiff_io"]
        assert res_syn["input_source"] == "synthetic_uint16_dn"
        assert res_syn["hardware"]["rf_n_jobs"] == 1
        assert set(res_syn["batches"].keys()) == {"batch_1", "batch_4"}

        for b in res_syn["batches"].values():
            ext_ms = b["feature_extract_mean_ms"]
            pred_ms = b["predict_proba_mean_ms"]
            tot_ms = b["total_mean_ms_per_batch"]
            assert math.isfinite(ext_ms) and ext_ms >= 0.0
            assert math.isfinite(pred_ms) and pred_ms >= 0.0
            assert math.isfinite(tot_ms) and tot_ms > 0.0
            assert math.isfinite(b["patches_per_sec"]) and b["patches_per_sec"] > 0.0
            assert abs((ext_ms + pred_ms) - tot_ms) <= 1e-3

        sample_patches = rng.integers(300, 3000, size=(2, 3, 8, 8), dtype=np.uint16)
        res_real = benchmark_baseline_inference(
            pipeline,
            num_bands=3,
            batch_sizes=(1, 4),
            warmup_iters=1,
            timed_iters=3,
            sample_patches=sample_patches,
        )
        json.dumps(res_real)
        assert res_real["input_source"] == "real_split_patches"
        assert res_real["batches"]["batch_4"]["input_shape"] == [4, 3, 8, 8]
        for b in res_real["batches"].values():
            assert abs((b["feature_extract_mean_ms"] + b["predict_proba_mean_ms"]) - b["total_mean_ms_per_batch"]) <= 1e-3

        with pytest.raises(ValueError, match="sample_patches must have shape"):
            benchmark_baseline_inference(
                pipeline,
                num_bands=3,
                sample_patches=np.zeros((2, 5, 8, 8), dtype=np.uint16),
            )


class TestEvaluateCheckpointAndCli:
    def test_guards_val_parity_heldout_test_cli_and_no_train_import(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_synthetic_eval_dataset(
            tmp_path / "dataset",
            inject_test_error=True,
        )
        output_root = tmp_path / "runs"
        ckpt_root = tmp_path / "ckpts"

        cnn_res = train_cnn(
            _make_cnn_cfg(data_root, split_csv, output_root, ckpt_root, epochs=2, seed=17),
            run_id="cnn_eval_run",
        )
        rf_res = train_baseline(
            _make_baseline_cfg(data_root, split_csv, output_root, ckpt_root, seed=17),
            run_id="rf_eval_run",
        )
        cnn_ckpt = Path(cnn_res["checkpoint_path"])
        rf_ckpt = Path(rf_res["checkpoint_path"])
        cnn_train_dir = Path(cnn_res["run_dir"])

        # 1. Test-split guard (API and CLI) must raise ValueError and write nothing.
        guard_api_dir = tmp_path / "guard_api"
        with pytest.raises(ValueError, match="allow_test"):
            evaluate_checkpoint(cnn_ckpt, split="test", output_dir=guard_api_dir)
        assert not guard_api_dir.exists()

        guard_cli_dir = tmp_path / "guard_cli"
        with pytest.raises(ValueError, match="allow_test"):
            main(["--checkpoint", str(cnn_ckpt), "--split", "test", "--output-dir", str(guard_cli_dir)])
        assert not guard_cli_dir.exists()

        # 2. Pre-write overwrite guard (partial artifact exists, val_metrics.json does not).
        pre_dir = tmp_path / "prewrite_guard"
        pre_dir.mkdir(parents=True, exist_ok=True)
        existing_cm = pre_dir / "confusion_matrix_val.png"
        existing_cm.write_bytes(b"sentinel_cm_bytes")

        with pytest.raises(FileExistsError, match="already exist"):
            evaluate_checkpoint(cnn_ckpt, split="val", output_dir=pre_dir, overwrite=False)
        assert existing_cm.read_bytes() == b"sentinel_cm_bytes"
        assert not (pre_dir / "val_metrics.json").exists()
        assert not (pre_dir / "val_predictions.csv").exists()

        evaluate_checkpoint(cnn_ckpt, split="val", output_dir=pre_dir, overwrite=True)
        assert (pre_dir / "val_metrics.json").is_file()
        assert existing_cm.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # 3. CNN val parity vs training metrics.json.
        cnn_val_dir = tmp_path / "cnn_val_eval"
        evaluate_checkpoint(cnn_ckpt, split="val", output_dir=cnn_val_dir, device="cpu")
        for fname in ("val_metrics.json", "val_predictions.csv", "confusion_matrix_val.png"):
            assert (cnn_val_dir / fname).is_file()

        train_metrics = json.loads((cnn_train_dir / "metrics.json").read_text(encoding="utf-8"))
        eval_val_metrics = json.loads((cnn_val_dir / "val_metrics.json").read_text(encoding="utf-8"))
        assert eval_val_metrics["device"] == "cpu"
        assert isinstance(eval_val_metrics["torch_num_threads"], int)
        np.testing.assert_allclose(eval_val_metrics["accuracy"], train_metrics["accuracy"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(eval_val_metrics["macro_f1"], train_metrics["macro_f1"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(eval_val_metrics["loss"], train_metrics["best_val_loss"], rtol=1e-12, atol=1e-12)

        # 4. Held-out test evaluation via CLI with --benchmark-inference & --error-gallery (CNN + RF).
        for ckpt, test_dir, expected_scope in (
            (cnn_ckpt, tmp_path / "cnn_test_eval", "model_forward_only"),
            (rf_ckpt, tmp_path / "rf_test_eval", "feature_extract_plus_predict_proba"),
        ):
            main(
                [
                    "--checkpoint",
                    str(ckpt),
                    "--split",
                    "test",
                    "--allow-test",
                    "--output-dir",
                    str(test_dir),
                    "--device",
                    "cpu",
                    "--benchmark-inference",
                    "--error-gallery",
                ]
            )
            test_metrics_path = test_dir / "test_metrics.json"
            test_preds_path = test_dir / "test_predictions.csv"
            test_cm_path = test_dir / "confusion_matrix_test.png"
            test_gallery_path = test_dir / "error_gallery_test.png"

            for p in (test_metrics_path, test_preds_path, test_cm_path, test_gallery_path):
                assert p.is_file()
            assert b"\r\n" not in test_metrics_path.read_bytes()
            assert b"\r\n" not in test_preds_path.read_bytes()
            assert test_cm_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
            assert test_gallery_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

            test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))
            assert test_metrics["split"] == "test"
            assert test_metrics["device"] == "cpu"
            assert isinstance(test_metrics["torch_num_threads"], int)
            assert test_metrics["inference_benchmark"]["scope"] == expected_scope
            assert set(test_metrics["inference_benchmark"]["batches"].keys()) == {"batch_1", "batch_64"}

            with test_preds_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            y_true = np.array([int(r["true_idx"]) for r in rows], dtype=np.int64)
            y_pred = np.array([int(r["pred_idx"]) for r in rows], dtype=np.int64)
            assert int(np.sum(y_true != y_pred)) >= 1

            labels = list(range(len(CLASS_NAMES)))
            np.testing.assert_allclose(test_metrics["accuracy"], accuracy_score(y_true, y_pred), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                test_metrics["macro_f1"],
                f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                test_metrics["weighted_f1"],
                f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
                rtol=1e-12,
                atol=1e-12,
            )
            assert test_metrics["confusion_matrix"] == confusion_matrix(y_true, y_pred, labels=labels).tolist()

        # 5. Verify no --split-csv CLI option exists (locked to checkpoint).
        with pytest.raises(SystemExit):
            main(["--checkpoint", str(cnn_ckpt), "--split-csv", "foo.csv"])

        # 6. Verify evaluate.py never imports train.py via AST inspection.
        eval_src = Path(evaluate_mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(eval_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "earthvision.train" and not alias.name.endswith(".train")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "earthvision.train" and not mod.endswith(".train")
                if mod == "earthvision":
                    assert all(alias.name != "train" for alias in node.names)


def _write_synthetic_metrics_run(
    run_dir: Path,
    *,
    run_id: str,
    split: str,
    model_family: str,
    model_type: str,
    bands: Sequence[str] | None,
    split_csv: str | None,
    seed: int | None,
    accuracy: float,
    macro_f1: float,
    weighted_f1: float | None = None,
    loss: float | None = None,
    metrics_filename: str | None = None,
    write_resolved_config: bool = False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    per_class = {
        cls_name: {
            "precision": macro_f1,
            "recall": macro_f1,
            "f1": macro_f1 + (0.01 if idx == 0 else 0.0),
            "support": 10,
        }
        for idx, cls_name in enumerate(CLASS_NAMES)
    }
    payload: dict[str, Any] = {
        "run_id": run_id,
        "split": split,
        "model_family": model_family,
        "model_type": model_type,
        "num_samples": 100,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": macro_f1 if weighted_f1 is None else weighted_f1,
        "class_names": list(CLASS_NAMES),
        "per_class": per_class,
        "confusion_matrix": [[10 if i == j else 0 for j in range(len(CLASS_NAMES))] for i in range(len(CLASS_NAMES))],
    }
    if bands is not None:
        payload["bands"] = list(bands)
    if split_csv is not None:
        payload["split_csv"] = split_csv
    if seed is not None:
        payload["seed"] = seed
    if loss is not None:
        payload["loss"] = loss

    fname = metrics_filename if metrics_filename is not None else f"{split}_metrics.json"
    (run_dir / fname).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    if write_resolved_config:
        resolved = {
            "run_id": run_id,
            "config": {
                "bands": list(bands or RGB_BANDS),
                "split_csv": split_csv or "data/splits/stratified_v1.csv",
                "seed": 42 if seed is None else seed,
            },
        }
        (run_dir / "resolved_config.json").write_text(
            json.dumps(resolved, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return run_dir


class TestAggregateEvaluationSummary:
    def test_groups_multi_seed_single_seed_paired_deltas_and_writes_lf_json(self, tmp_path: Path) -> None:
        split_csv = "data/splits/stratified_v1.csv"
        rgb_s42 = _write_synthetic_metrics_run(
            tmp_path / "cnn_rgb_42",
            run_id="cnn_rgb_42",
            split="test",
            model_family="cnn",
            model_type="eurosat_cnn",
            bands=RGB_BANDS,
            split_csv=split_csv,
            seed=42,
            accuracy=0.70,
            macro_f1=0.68,
            loss=0.80,
        )
        rgb_s123 = _write_synthetic_metrics_run(
            tmp_path / "cnn_rgb_123",
            run_id="cnn_rgb_123",
            split="test",
            model_family="cnn",
            model_type="eurosat_cnn",
            bands=RGB_BANDS,
            split_csv=split_csv,
            seed=123,
            accuracy=0.74,
            macro_f1=0.72,
            loss=0.70,
        )
        ms_s42 = _write_synthetic_metrics_run(
            tmp_path / "cnn_ms_42",
            run_id="cnn_ms_42",
            split="test",
            model_family="cnn",
            model_type="eurosat_cnn",
            bands=ALL_BANDS,
            split_csv=split_csv,
            seed=42,
            accuracy=0.82,
            macro_f1=0.80,
            loss=0.50,
        )
        ms_s123 = _write_synthetic_metrics_run(
            tmp_path / "cnn_ms_123",
            run_id="cnn_ms_123",
            split="test",
            model_family="cnn",
            model_type="eurosat_cnn",
            bands=ALL_BANDS,
            split_csv=split_csv,
            seed=123,
            accuracy=0.88,
            macro_f1=0.86,
            loss=0.40,
        )
        rf_s42 = _write_synthetic_metrics_run(
            tmp_path / "rf_rgb_42",
            run_id="rf_rgb_42",
            split="test",
            model_family="baseline",
            model_type="rf",
            bands=RGB_BANDS,
            split_csv=split_csv,
            seed=42,
            accuracy=0.60,
            macro_f1=0.58,
        )

        out_json = tmp_path / "summary" / "test_summary.json"
        summary = aggregate_evaluation_summary(
            [rgb_s123, ms_s42, rf_s42, rgb_s42, ms_s123],
            split="test",
            output_path=out_json,
        )

        assert out_json.is_file()
        raw_bytes = out_json.read_bytes()
        assert b"\r\n" not in raw_bytes
        assert json.loads(raw_bytes.decode("utf-8")) == summary

        assert summary["split"] == "test"
        assert summary["num_runs"] == 5
        assert len(summary["groups"]) == 3

        groups_by_id = {g["group_id"]: g for g in summary["groups"]}
        rgb_grp = groups_by_id["cnn_eurosat_cnn_rgb_stratified_v1"]
        ms_grp = groups_by_id["cnn_eurosat_cnn_ms_stratified_v1"]
        rf_grp = groups_by_id["baseline_rf_rgb_stratified_v1"]

        assert rgb_grp["seeds"] == [42, 123]
        np.testing.assert_allclose(rgb_grp["metrics"]["accuracy"]["mean"], 0.72, rtol=1e-12)
        np.testing.assert_allclose(
            rgb_grp["metrics"]["accuracy"]["std"],
            float(np.std([0.70, 0.74], ddof=1)),
            rtol=1e-12,
        )
        assert rgb_grp["metrics"]["accuracy"]["min"] == 0.70
        assert rgb_grp["metrics"]["accuracy"]["max"] == 0.74
        np.testing.assert_allclose(ms_grp["metrics"]["accuracy"]["mean"], 0.85, rtol=1e-12)
        np.testing.assert_allclose(
            ms_grp["metrics"]["accuracy"]["std"],
            float(np.std([0.82, 0.88], ddof=1)),
            rtol=1e-12,
        )
        assert rf_grp["metrics"]["accuracy"]["n"] == 1
        assert rf_grp["metrics"]["accuracy"]["std"] is None

        assert len(summary["comparisons"]) == 1
        comp = summary["comparisons"][0]
        np.testing.assert_allclose(comp["accuracy_delta_ms_minus_rgb"], 0.13, rtol=1e-12)
        np.testing.assert_allclose(comp["macro_f1_delta_ms_minus_rgb"], 0.13, rtol=1e-12)
        np.testing.assert_allclose(comp["paired_accuracy_delta"]["mean"], 0.13, rtol=1e-12)
        np.testing.assert_allclose(
            comp["paired_accuracy_delta"]["std"],
            float(np.std([0.12, 0.14], ddof=1)),
            rtol=1e-12,
        )
        np.testing.assert_allclose(comp["paired_accuracy_delta"]["min"], 0.12, rtol=1e-12)
        np.testing.assert_allclose(comp["paired_accuracy_delta"]["max"], 0.14, rtol=1e-12)

    def test_val_fallback_to_metrics_json_and_resolved_config(self, tmp_path: Path) -> None:
        val_dir = tmp_path / "val_fallback_run"
        _write_synthetic_metrics_run(
            val_dir,
            run_id="val_fallback_run",
            split="val",
            model_family="baseline",
            model_type="rf",
            bands=None,
            split_csv=None,
            seed=None,
            accuracy=0.77,
            macro_f1=0.75,
            metrics_filename="metrics.json",
            write_resolved_config=False,
        )
        resolved = {
            "run_id": "val_fallback_run",
            "config": {
                "bands": list(RGB_BANDS),
                "split_csv": "data/splits/stratified_v1.csv",
                "seed": 99,
            },
        }
        (val_dir / "resolved_config.json").write_text(
            json.dumps(resolved, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        summary = aggregate_evaluation_summary([val_dir], split="val")
        assert summary["num_runs"] == 1
        grp = summary["groups"][0]
        assert grp["bands"] == list(RGB_BANDS)
        assert grp["split_csv"] == "data/splits/stratified_v1.csv"
        assert grp["seeds"] == [99]
        assert grp["metrics"]["accuracy"]["std"] is None

    def test_rejects_duplicate_seeds_split_mismatch_and_invalid_inputs(self, tmp_path: Path) -> None:
        r1 = _write_synthetic_metrics_run(
            tmp_path / "dup1",
            run_id="dup1",
            split="test",
            model_family="baseline",
            model_type="rf",
            bands=RGB_BANDS,
            split_csv="data/splits/s.csv",
            seed=42,
            accuracy=0.7,
            macro_f1=0.7,
        )
        r2 = _write_synthetic_metrics_run(
            tmp_path / "dup2",
            run_id="dup2",
            split="test",
            model_family="baseline",
            model_type="rf",
            bands=RGB_BANDS,
            split_csv="data/splits/s.csv",
            seed=42,
            accuracy=0.8,
            macro_f1=0.8,
        )
        with pytest.raises(ValueError, match="Duplicate seed"):
            aggregate_evaluation_summary([r1, r2], split="test")

        wrong_split = _write_synthetic_metrics_run(
            tmp_path / "wrong_split",
            run_id="wrong_split",
            split="val",
            model_family="baseline",
            model_type="rf",
            bands=RGB_BANDS,
            split_csv="data/splits/s.csv",
            seed=42,
            accuracy=0.7,
            macro_f1=0.7,
            metrics_filename="test_metrics.json",
        )
        with pytest.raises(ValueError, match="Expected split='test'"):
            aggregate_evaluation_summary([wrong_split], split="test")

        with pytest.raises(ValueError, match="non-empty"):
            aggregate_evaluation_summary([], split="test")
        with pytest.raises(ValueError, match="Unsupported split"):
            aggregate_evaluation_summary([r1], split="train")  # type: ignore[arg-type]
        with pytest.raises(FileNotFoundError, match="Run directory not found"):
            aggregate_evaluation_summary([tmp_path / "missing_dir"], split="test")


class TestToPosixPathStrAndLoadPredictionsCsv:
    def test_to_posix_path_str_relative_outside_and_default_cwd(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        base_dir = tmp_path / "workspace"
        nested = base_dir / "data" / "raw" / "Forest" / "Forest_1.tif"
        nested.parent.mkdir(parents=True)
        nested.write_bytes(b"")

        rel = to_posix_path_str(nested, base_dir=base_dir)
        assert rel == "data/raw/Forest/Forest_1.tif"
        assert "\\" not in rel

        # Relative input path resolves against base_dir.
        rel_from_rel = to_posix_path_str(Path("data/raw/Forest/Forest_1.tif"), base_dir=base_dir)
        assert rel_from_rel == "data/raw/Forest/Forest_1.tif"

        # Path outside base_dir falls back to absolute POSIX path.
        outside = tmp_path / "elsewhere" / "patch.tif"
        outside.parent.mkdir(parents=True)
        outside.write_bytes(b"")
        out_str = to_posix_path_str(outside, base_dir=base_dir)
        assert out_str == outside.resolve().as_posix()
        assert "\\" not in out_str

        # Default base_dir uses current working directory.
        monkeypatch.chdir(base_dir)
        assert to_posix_path_str(nested) == "data/raw/Forest/Forest_1.tif"

    def test_load_predictions_csv_round_trip(
        self,
        tmp_path: Path,
        record_factory,
    ) -> None:
        records = [
            record_factory(1, CLASS_NAMES[0], split="test"),
            record_factory(2, CLASS_NAMES[2], split="test"),
        ]
        y_pred = np.array([0, 4], dtype=np.int64)
        probs = np.full((2, len(CLASS_NAMES)), 0.01, dtype=np.float64)
        probs[0, 0] = 0.91
        probs[1, 4] = 0.65
        probs[1, 2] = 0.27

        csv_path = tmp_path / "test_predictions.csv"
        save_predictions_csv(csv_path, records, y_pred, probs, class_names=CLASS_NAMES)

        loaded = load_predictions_csv(csv_path, class_names=CLASS_NAMES)
        assert len(loaded) == 2

        first, second = loaded
        assert first["sample_id"] == records[0].sample_id
        assert first["rel_path"] == records[0].rel_path
        assert first["true_label"] == CLASS_NAMES[0]
        assert first["true_idx"] == 0
        assert first["pred_label"] == CLASS_NAMES[0]
        assert first["pred_idx"] == 0
        np.testing.assert_allclose(first["pred_confidence"], 0.91, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(first["true_prob"], 0.91, rtol=1e-6, atol=1e-6)
        assert set(first["probabilities"].keys()) == set(CLASS_NAMES)
        np.testing.assert_allclose(first["probabilities"][CLASS_NAMES[0]], 0.91, rtol=1e-6, atol=1e-6)

        assert second["sample_id"] == records[1].sample_id
        assert second["true_label"] == CLASS_NAMES[2]
        assert second["true_idx"] == 2
        assert second["pred_label"] == CLASS_NAMES[4]
        assert second["pred_idx"] == 4
        np.testing.assert_allclose(second["pred_confidence"], 0.65, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(second["true_prob"], 0.27, rtol=1e-6, atol=1e-6)

    def test_load_predictions_csv_validation_errors(self, tmp_path: Path) -> None:
        names = ("Alpha", "Beta")
        header = "sample_id,rel_path,true_label,true_idx,pred_label,pred_idx,prob_Alpha,prob_Beta\n"

        # Missing file
        with pytest.raises(FileNotFoundError, match="not found"):
            load_predictions_csv(tmp_path / "missing.csv", class_names=names)

        # Header only (empty CSV)
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text(header, encoding="utf-8", newline="\n")
        with pytest.raises(ValueError, match="no sample rows"):
            load_predictions_csv(empty_csv, class_names=names)

        # Missing probability column
        missing_prob = tmp_path / "missing_prob.csv"
        missing_prob.write_text(
            "sample_id,rel_path,true_label,true_idx,pred_label,pred_idx,prob_Alpha\n"
            "s1,s1.tif,Alpha,0,Alpha,0,0.9\n",
            encoding="utf-8",
            newline="\n",
        )
        with pytest.raises(ValueError, match="missing columns"):
            load_predictions_csv(missing_prob, class_names=names)

        # Empty sample_id
        empty_id = tmp_path / "empty_id.csv"
        empty_id.write_text(
            header + ",s1.tif,Alpha,0,Alpha,0,0.9,0.1\n",
            encoding="utf-8",
            newline="\n",
        )
        with pytest.raises(ValueError, match="Empty sample_id"):
            load_predictions_csv(empty_id, class_names=names)

        # Duplicate sample_id
        dup_id = tmp_path / "dup_id.csv"
        dup_id.write_text(
            header
            + "s1,s1.tif,Alpha,0,Alpha,0,0.9,0.1\n"
            + "s1,s2.tif,Beta,1,Beta,1,0.2,0.8\n",
            encoding="utf-8",
            newline="\n",
        )
        with pytest.raises(ValueError, match="Duplicate sample_id"):
            load_predictions_csv(dup_id, class_names=names)

        # Out-of-range label index
        oob_idx = tmp_path / "oob_idx.csv"
        oob_idx.write_text(
            header + "s1,s1.tif,Alpha,0,Alpha,2,0.9,0.1\n",
            encoding="utf-8",
            newline="\n",
        )
        with pytest.raises(ValueError, match="out of range"):
            load_predictions_csv(oob_idx, class_names=names)

        # true_label/true_idx mismatch
        bad_true = tmp_path / "bad_true.csv"
        bad_true.write_text(
            header + "s1,s1.tif,Beta,0,Alpha,0,0.9,0.1\n",
            encoding="utf-8",
            newline="\n",
        )
        with pytest.raises(ValueError, match="true_label/true_idx mismatch"):
            load_predictions_csv(bad_true, class_names=names)

        # pred_label/pred_idx mismatch
        bad_pred = tmp_path / "bad_pred.csv"
        bad_pred.write_text(
            header + "s1,s1.tif,Alpha,0,Beta,0,0.9,0.1\n",
            encoding="utf-8",
            newline="\n",
        )
        with pytest.raises(ValueError, match="pred_label/pred_idx mismatch"):
            load_predictions_csv(bad_pred, class_names=names)

        # Negative and non-finite probabilities
        for tag, bad_prob in (
            ("neg", "-0.01"),
            ("nan", "nan"),
            ("inf", "inf"),
            ("ninf", "-inf"),
        ):
            bad_csv = tmp_path / f"bad_prob_{tag}.csv"
            bad_csv.write_text(
                header + f"s1,s1.tif,Alpha,0,Alpha,0,{bad_prob},0.1\n",
                encoding="utf-8",
                newline="\n",
            )
            with pytest.raises(ValueError, match="Invalid probability"):
                load_predictions_csv(bad_csv, class_names=names)

