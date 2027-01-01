"""Unit and end-to-end synthetic tests for earthvision.train."""

from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch

from earthvision import train as train_mod
from earthvision.models import EuroSATCNN, baseline_feature_names
from earthvision.preprocessing import BandStandardizer
from earthvision.splits import (
    ALL_BANDS,
    CLASS_NAMES,
    CLASS_TO_IDX,
    RGB_BANDS,
    SampleRecord,
    load_split_records as real_load_split_records,
    save_split_csv,
)
from earthvision.train import (
    main,
    train_baseline,
    train_cnn,
    validate_run_id,
    validate_train_config,
)
from tests.conftest import write_synthetic_geotiff

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_valid_config(
    data_root: Path,
    split_csv: Path,
    output_root: Path,
    checkpoint_root: Path,
    *,
    bands: tuple[str, ...] = RGB_BANDS,
    model_type: str = "rf",
    params: dict[str, Any] | None = None,
    seed: int = 42,
    require_disjoint_groups: bool = False,
    max_workers: int = 1,
) -> dict[str, Any]:
    return {
        "model_family": "baseline",
        "data_root": str(data_root),
        "split_csv": str(split_csv),
        "require_disjoint_groups": require_disjoint_groups,
        "bands": list(bands),
        "seed": seed,
        "output_root": str(output_root),
        "checkpoint_root": str(checkpoint_root),
        "model": {
            "type": model_type,
            "params": params if params is not None else {},
        },
        "io": {
            "max_workers": max_workers,
        },
    }


def _make_valid_cnn_config(
    data_root: Path,
    split_csv: Path,
    output_root: Path,
    checkpoint_root: Path,
    *,
    bands: tuple[str, ...] = ALL_BANDS,
    params: dict[str, Any] | None = None,
    training: dict[str, Any] | None = None,
    io: dict[str, Any] | None = None,
    seed: int = 42,
    require_disjoint_groups: bool = False,
) -> dict[str, Any]:
    default_params: dict[str, Any] = {
        "channels": [8, 16],
        "convs_per_stage": 1,
        "dropout": 0.1,
    }
    default_training: dict[str, Any] = {
        "epochs": 2,
        "batch_size": 4,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "min_lr": 1e-5,
        "early_stopping_patience": None,
        "augment": True,
        "device": "cpu",
        "deterministic": False,
    }
    default_io: dict[str, Any] = {
        "max_workers": 1,
        "preload": True,
        "num_workers": 0,
    }
    return {
        "model_family": "cnn",
        "data_root": str(data_root),
        "split_csv": str(split_csv),
        "require_disjoint_groups": require_disjoint_groups,
        "bands": list(bands),
        "seed": seed,
        "output_root": str(output_root),
        "checkpoint_root": str(checkpoint_root),
        "model": {
            "type": "eurosat_cnn",
            "params": default_params if params is None else params,
        },
        "training": default_training if training is None else training,
        "io": default_io if io is None else io,
    }


def _create_synthetic_10class_dataset(
    base_dir: Path,
    *,
    share_group_between_train_and_val: bool = False,
) -> tuple[Path, Path]:
    """Create a tiny synthetic 10-class 13-band EuroSAT dataset and frozen split CSV."""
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
                # Distinct per-class level + slight variation so all bands have non-zero variance.
                base_val = 500 + cls_idx * 400 + k * 25
                patch = np.zeros((len(ALL_BANDS), 8, 8), dtype=np.uint16)
                for b_idx in range(len(ALL_BANDS)):
                    gradient = np.arange(64, dtype=np.uint16).reshape(8, 8) * np.uint16(3)
                    patch[b_idx] = np.uint16(base_val + b_idx * 50) + gradient

                write_synthetic_geotiff(data_root / rel_path, patch)

                if share_group_between_train_and_val and cls_idx == 0 and split_name in ("train", "val"):
                    group = "shared_group_0"
                else:
                    group = f"grp_{split_name}_{cls_idx}_{k}"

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
                        spatial_group=group,
                    )
                )
                sample_counter += 1

    save_split_csv(records, split_csv)
    return data_root, split_csv


class TestValidateTrainConfig:
    def test_valid_config_passes_and_normalizes_defaults(self, tmp_path: Path) -> None:
        cfg = {
            "model_family": "baseline",
            "data_root": str(tmp_path / "raw"),
            "split_csv": str(tmp_path / "split.csv"),
            "require_disjoint_groups": False,
            "bands": list(RGB_BANDS),
            "seed": 42,
            "output_root": str(tmp_path / "runs"),
            "checkpoint_root": str(tmp_path / "ckpts"),
            "model": {"type": "rf"},
            "io": {},
        }
        normalized = validate_train_config(cfg)
        assert normalized["bands"] == list(RGB_BANDS)
        assert normalized["model"] == {"type": "rf", "params": {}}
        assert normalized["io"] == {"max_workers": 1}

    def test_rejects_non_mapping_missing_and_unknown_keys(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="mapping"):
            validate_train_config(["not", "a", "dict"])  # type: ignore[arg-type]

        base = _make_valid_config(
            tmp_path / "raw",
            tmp_path / "split.csv",
            tmp_path / "runs",
            tmp_path / "ckpts",
        )
        for missing_key in list(base.keys()):
            bad = dict(base)
            bad.pop(missing_key)
            with pytest.raises(ValueError, match="Missing required config keys"):
                validate_train_config(bad)

        extra_top = {**base, "unexpected": 1}
        with pytest.raises(ValueError, match="Unknown config keys"):
            validate_train_config(extra_top)

        extra_model = {**base, "model": {"type": "rf", "params": {}, "extra_key": 1}}
        with pytest.raises(ValueError, match="Unknown keys in config\\['model'\\]"):
            validate_train_config(extra_model)

        extra_io = {**base, "io": {"max_workers": 1, "num_workers": 2}}
        with pytest.raises(ValueError, match="Unknown keys in config\\['io'\\]"):
            validate_train_config(extra_io)

    def test_rejects_invalid_fields(self, tmp_path: Path) -> None:
        base = _make_valid_config(
            tmp_path / "raw",
            tmp_path / "split.csv",
            tmp_path / "runs",
            tmp_path / "ckpts",
        )

        # Invalid bands
        for bad_bands in ([], "B04", ["B04", "UNKNOWN"], ["B04", "B04"]):
            with pytest.raises(ValueError):
                validate_train_config({**base, "bands": bad_bands})

        # Bool / non-int seed
        for bad_seed in (True, False, 3.5, "42"):
            with pytest.raises(ValueError, match="seed"):
                validate_train_config({**base, "seed": bad_seed})

        # random_state in model.params
        with pytest.raises(ValueError, match="random_state"):
            validate_train_config({**base, "model": {"type": "rf", "params": {"random_state": 1}}})

        # Unsupported model_family and model.type
        with pytest.raises(ValueError, match="Unsupported model_family"):
            validate_train_config({**base, "model_family": "transformer"})
        with pytest.raises(ValueError, match="Unsupported baseline model type"):
            validate_train_config({**base, "model": {"type": "svm", "params": {}}})

        # Invalid io.max_workers
        for bad_workers in (0, -1, True):
            with pytest.raises(ValueError, match="io.max_workers"):
                validate_train_config({**base, "io": {"max_workers": bad_workers}})

    def test_valid_cnn_config_passes_and_normalizes_defaults(self, tmp_path: Path) -> None:
        cfg = {
            "model_family": "cnn",
            "data_root": str(tmp_path / "raw"),
            "split_csv": str(tmp_path / "split.csv"),
            "require_disjoint_groups": False,
            "bands": list(RGB_BANDS),
            "seed": 42,
            "output_root": str(tmp_path / "runs"),
            "checkpoint_root": str(tmp_path / "ckpts"),
            "model": {"type": "eurosat_cnn"},
            "training": {
                "epochs": 5,
                "batch_size": 16,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
            },
            "io": {},
        }
        normalized = validate_train_config(cfg)
        assert normalized["model"] == {
            "type": "eurosat_cnn",
            "params": {
                "channels": [32, 64, 128, 256],
                "convs_per_stage": 2,
                "dropout": 0.2,
            },
        }
        assert normalized["training"] == {
            "epochs": 5,
            "batch_size": 16,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "min_lr": 1e-5,
            "early_stopping_patience": 7,
            "augment": True,
            "device": "auto",
            "deterministic": False,
        }
        assert normalized["io"] == {
            "max_workers": 1,
            "preload": False,
            "num_workers": 0,
        }

    def test_cnn_config_rejects_missing_unknown_and_invalid_fields(self, tmp_path: Path) -> None:
        base = _make_valid_cnn_config(
            tmp_path / "raw",
            tmp_path / "split.csv",
            tmp_path / "runs",
            tmp_path / "ckpts",
        )

        for missing_key in list(base.keys()):
            bad = dict(base)
            bad.pop(missing_key)
            with pytest.raises(ValueError, match="Missing required config keys"):
                validate_train_config(bad)

        with pytest.raises(ValueError, match="Unknown config keys"):
            validate_train_config({**base, "unexpected": 1})

        with pytest.raises(ValueError, match="Unknown keys in config\\['model'\\]"):
            validate_train_config({**base, "model": {**base["model"], "extra": 1}})

        with pytest.raises(ValueError, match="Missing required key 'type'"):
            validate_train_config({**base, "model": {"params": {}}})

        with pytest.raises(ValueError, match="Unsupported cnn model type"):
            validate_train_config({**base, "model": {"type": "resnet", "params": {}}})

        with pytest.raises(ValueError, match="Unknown keys in config\\['model'\\]\\['params'\\]"):
            validate_train_config(
                {**base, "model": {"type": "eurosat_cnn", "params": {"lr": 1e-3}}}
            )

        for bad_channels in ([], "32", [0], [8, -1], [True]):
            with pytest.raises(ValueError, match="channels"):
                validate_train_config(
                    {**base, "model": {"type": "eurosat_cnn", "params": {"channels": bad_channels}}}
                )

        for bad_cps in (0, -1, True):
            with pytest.raises(ValueError, match="convs_per_stage"):
                validate_train_config(
                    {
                        **base,
                        "model": {"type": "eurosat_cnn", "params": {"convs_per_stage": bad_cps}},
                    }
                )

        for bad_dropout in (-0.1, 1.0, 1.2, True):
            with pytest.raises(ValueError, match="dropout"):
                validate_train_config(
                    {**base, "model": {"type": "eurosat_cnn", "params": {"dropout": bad_dropout}}}
                )

        for req_train_key in ("epochs", "batch_size", "learning_rate", "weight_decay"):
            bad_training = dict(base["training"])
            bad_training.pop(req_train_key)
            with pytest.raises(ValueError, match="Missing required keys in config\\['training'\\]"):
                validate_train_config({**base, "training": bad_training})

        with pytest.raises(ValueError, match="Unknown keys in config\\['training'\\]"):
            validate_train_config({**base, "training": {**base["training"], "optimizer": "sgd"}})

        with pytest.raises(ValueError, match="Unknown keys in config\\['io'\\]"):
            validate_train_config({**base, "io": {**base["io"], "pin_memory": True}})

        with pytest.raises(ValueError, match="io.preload=True cannot be combined"):
            validate_train_config(
                {**base, "io": {"max_workers": 1, "preload": True, "num_workers": 1}}
            )

        with pytest.raises(ValueError, match="cannot exceed"):
            validate_train_config(
                {
                    **base,
                    "training": {**base["training"], "learning_rate": 1e-4, "min_lr": 1e-3},
                }
            )

        for bad_device in ("tpu", "gpu", 123):
            with pytest.raises(ValueError, match="training.device"):
                validate_train_config(
                    {**base, "training": {**base["training"], "device": bad_device}}
                )

        for bad_epochs in (0, -1, True):
            with pytest.raises(ValueError, match="training.epochs"):
                validate_train_config(
                    {**base, "training": {**base["training"], "epochs": bad_epochs}}
                )

        for bad_bs in (0, -2, True):
            with pytest.raises(ValueError, match="training.batch_size"):
                validate_train_config(
                    {**base, "training": {**base["training"], "batch_size": bad_bs}}
                )

    def test_committed_configs_pass_validation(self) -> None:
        configs_dir = REPO_ROOT / "configs"
        baseline_cfgs = sorted(configs_dir.glob("baseline_*.json"))
        cnn_cfgs = sorted(configs_dir.glob("cnn_*.json"))
        assert len(baseline_cfgs) >= 4
        assert len(cnn_cfgs) >= 4

        for cfg_path in baseline_cfgs:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            normalized = validate_train_config(raw)
            assert normalized["model_family"] == "baseline"

        for cfg_path in cnn_cfgs:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            normalized = validate_train_config(raw)
            assert normalized["model_family"] == "cnn"


class TestValidateRunId:
    @pytest.mark.parametrize(
        "valid_id",
        ["baseline_rgb_rf", "run-01.seed42", "A1_b.c-2"],
    )
    def test_accepts_valid_run_ids(self, valid_id: str) -> None:
        assert validate_run_id(valid_id) == valid_id

    @pytest.mark.parametrize(
        "bad_id",
        ["", "..", "../escape", "a..b", "sub/dir", r"sub\dir", ".hidden", "-dash", "bad space"],
    )
    def test_rejects_unsafe_or_empty_run_ids(self, bad_id: str) -> None:
        with pytest.raises(ValueError):
            validate_run_id(bad_id)


class TestTrainBaselineEndToEnd:
    @pytest.mark.parametrize(
        ("model_type", "bands", "params"),
        [
            ("rf", RGB_BANDS, {"n_estimators": 10, "n_jobs": 1}),
            ("logreg", ALL_BANDS, {"max_iter": 200}),
        ],
    )
    def test_end_to_end_artifacts_checkpoint_and_metrics_match_csv(
        self,
        tmp_path: Path,
        model_type: str,
        bands: tuple[str, ...],
        params: dict[str, Any],
    ) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        output_root = tmp_path / "results" / "runs"
        checkpoint_root = tmp_path / "checkpoints"
        cfg = _make_valid_config(
            data_root,
            split_csv,
            output_root,
            checkpoint_root,
            bands=bands,
            model_type=model_type,
            params=params,
            seed=19,
            max_workers=2,
        )
        run_id = f"synth_{model_type}"

        result = train_baseline(cfg, run_id=run_id)
        run_dir = Path(result["run_dir"])
        ckpt_path = Path(result["checkpoint_path"])

        assert run_dir == output_root / run_id
        assert ckpt_path == checkpoint_root / run_id / "model.pkl"

        # Verify all 4 run artifacts exist and have valid formats/line endings.
        resolved_path = run_dir / "resolved_config.json"
        metrics_path = run_dir / "metrics.json"
        preds_path = run_dir / "val_predictions.csv"
        cm_path = run_dir / "confusion_matrix_val.png"
        for p in (resolved_path, metrics_path, preds_path, cm_path, ckpt_path):
            assert p.is_file()

        assert b"\r\n" not in resolved_path.read_bytes()
        assert b"\r\n" not in metrics_path.read_bytes()
        assert b"\r\n" not in preds_path.read_bytes()
        assert cm_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # Verify checkpoint reloads cleanly with expected metadata keys.
        with ckpt_path.open("rb") as f:
            ckpt = pickle.load(f)
        for key in ("config", "pipeline", "bands", "feature_names", "class_names", "seed"):
            assert key in ckpt
        assert ckpt["config"]["bands"] == list(bands)
        assert ckpt["config"]["require_disjoint_groups"] == cfg["require_disjoint_groups"]
        assert ckpt["bands"] == list(bands)
        assert ckpt["feature_names"] == list(baseline_feature_names(bands))
        assert ckpt["class_names"] == list(CLASS_NAMES)
        assert ckpt["seed"] == 19

        # Verify metrics.json matches recomputed scikit-learn metrics from val_predictions.csv.
        metrics_json = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert metrics_json["split"] == "val"
        assert metrics_json["model_type"] == model_type

        with preds_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(CLASS_NAMES)
        y_true = np.array([int(r["true_idx"]) for r in rows], dtype=np.int64)
        y_pred = np.array([int(r["pred_idx"]) for r in rows], dtype=np.int64)
        labels = list(range(len(CLASS_NAMES)))

        np.testing.assert_allclose(metrics_json["accuracy"], accuracy_score(y_true, y_pred), rtol=1e-12)
        np.testing.assert_allclose(
            metrics_json["macro_f1"],
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            metrics_json["weighted_f1"],
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
            rtol=1e-12,
        )
        assert metrics_json["confusion_matrix"] == confusion_matrix(y_true, y_pred, labels=labels).tolist()

    def test_overwrite_guard(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        cfg = _make_valid_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            params={"n_estimators": 5},
        )
        train_baseline(cfg, run_id="dup_run", overwrite=False)

        with pytest.raises(FileExistsError, match="already exists"):
            train_baseline(cfg, run_id="dup_run", overwrite=False)

        res = train_baseline(cfg, run_id="dup_run", overwrite=True)
        assert Path(res["run_dir"]).is_dir()

    def test_require_disjoint_groups_rejects_shared_groups(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(
            tmp_path / "dataset",
            share_group_between_train_and_val=True,
        )
        cfg = _make_valid_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            params={"n_estimators": 5},
            require_disjoint_groups=True,
        )
        with pytest.raises(ValueError, match="Spatial group overlap"):
            train_baseline(cfg, run_id="disjoint_fail")


class TestTrainCnnEndToEnd:
    def test_end_to_end_artifacts_checkpoint_and_metrics_match_csv(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        output_root = tmp_path / "results" / "runs"
        checkpoint_root = tmp_path / "checkpoints"
        cfg = _make_valid_cnn_config(
            data_root,
            split_csv,
            output_root,
            checkpoint_root,
            bands=ALL_BANDS,
            params={"channels": [8, 16], "convs_per_stage": 1, "dropout": 0.1},
            training={
                "epochs": 2,
                "batch_size": 4,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
                "min_lr": 1e-5,
                "early_stopping_patience": None,
                "augment": True,
                "device": "cpu",
                "deterministic": False,
            },
            io={"max_workers": 1, "preload": True, "num_workers": 0},
            seed=19,
        )
        run_id = "synth_cnn"

        result = train_cnn(cfg, run_id=run_id)
        run_dir = Path(result["run_dir"])
        ckpt_path = Path(result["checkpoint_path"])

        assert run_dir == output_root / run_id
        assert ckpt_path == checkpoint_root / run_id / "best.pt"

        resolved_path = run_dir / "resolved_config.json"
        standardizer_path = run_dir / "standardizer.json"
        history_path = run_dir / "history.json"
        curves_path = run_dir / "training_curves.png"
        metrics_path = run_dir / "metrics.json"
        preds_path = run_dir / "val_predictions.csv"
        cm_path = run_dir / "confusion_matrix_val.png"

        for p in (
            resolved_path,
            standardizer_path,
            history_path,
            curves_path,
            metrics_path,
            preds_path,
            cm_path,
            ckpt_path,
        ):
            assert p.is_file()

        for text_artifact in (resolved_path, standardizer_path, history_path, metrics_path, preds_path):
            assert b"\r\n" not in text_artifact.read_bytes()
        for png_artifact in (curves_path, cm_path):
            raw_png = png_artifact.read_bytes()
            assert len(raw_png) > 100
            assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        for key in (
            "model_state_dict",
            "model_kwargs",
            "config",
            "standardizer",
            "bands",
            "class_names",
            "seed",
            "epoch",
        ):
            assert key in ckpt
        assert ckpt["bands"] == list(ALL_BANDS)
        assert ckpt["class_names"] == list(CLASS_NAMES)
        assert ckpt["seed"] == 19
        assert 1 <= ckpt["epoch"] <= 2

        reloaded_model = EuroSATCNN(**ckpt["model_kwargs"])
        reloaded_model.load_state_dict(ckpt["model_state_dict"])
        reloaded_std = BandStandardizer.from_dict(ckpt["standardizer"])
        saved_std = BandStandardizer.load_json(standardizer_path)
        assert reloaded_std.bands == saved_std.bands == ALL_BANDS
        np.testing.assert_allclose(reloaded_std.mean, saved_std.mean, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(reloaded_std.std, saved_std.std, rtol=0.0, atol=0.0)

        history = json.loads(history_path.read_text(encoding="utf-8"))
        assert len(history) == 2
        assert [entry["epoch"] for entry in history] == [1, 2]

        metrics_json = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert metrics_json["split"] == "val"
        assert metrics_json["model_family"] == "cnn"
        assert metrics_json["model_type"] == "eurosat_cnn"
        assert metrics_json["total_epochs_run"] == 2
        assert metrics_json["best_epoch"] == ckpt["epoch"]

        with preds_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(CLASS_NAMES)
        y_true = np.array([int(r["true_idx"]) for r in rows], dtype=np.int64)
        y_pred = np.array([int(r["pred_idx"]) for r in rows], dtype=np.int64)
        labels = list(range(len(CLASS_NAMES)))

        np.testing.assert_allclose(metrics_json["accuracy"], accuracy_score(y_true, y_pred), rtol=1e-12)
        np.testing.assert_allclose(
            metrics_json["macro_f1"],
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            metrics_json["weighted_f1"],
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
            rtol=1e-12,
        )
        assert metrics_json["confusion_matrix"] == confusion_matrix(y_true, y_pred, labels=labels).tolist()

    def test_overwrite_guard(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        cfg = _make_valid_cnn_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            training={
                "epochs": 1,
                "batch_size": 4,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
                "device": "cpu",
            },
        )
        train_cnn(cfg, run_id="dup_cnn", overwrite=False)

        with pytest.raises(FileExistsError, match="already exists"):
            train_cnn(cfg, run_id="dup_cnn", overwrite=False)

        res = train_cnn(cfg, run_id="dup_cnn", overwrite=True)
        assert Path(res["run_dir"]).is_dir()

    def test_require_disjoint_groups_rejects_shared_groups(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(
            tmp_path / "dataset",
            share_group_between_train_and_val=True,
        )
        cfg = _make_valid_cnn_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            require_disjoint_groups=True,
        )
        with pytest.raises(ValueError, match="Spatial group overlap"):
            train_cnn(cfg, run_id="disjoint_cnn_fail")

    def test_early_stopping_and_tie_breaker(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        cfg = _make_valid_cnn_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            bands=RGB_BANDS,
            params={"channels": [8], "convs_per_stage": 1, "dropout": 0.0},
            training={
                "epochs": 6,
                "batch_size": 4,
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "early_stopping_patience": 2,
                "device": "cpu",
            },
        )

        # Epoch sequence:
        # 1: f1=0.50, loss=1.00 -> best=1
        # 2: f1=0.50, loss=0.80 -> tie-break on lower val_loss -> best=2 (no_improve=0)
        # 3: f1=0.50, loss=0.90 -> worse loss on tie -> no_improve=1
        # 4: f1=0.45, loss=0.70 -> worse macro_f1 -> no_improve=2 => early stop at ep 4
        scripted_val = [
            (0.50, 1.00),
            (0.50, 0.80),
            (0.50, 0.90),
            (0.45, 0.70),
        ]
        orig_eval = train_mod._evaluate_cnn_loader
        call_idx = {"n": 0}

        def _fake_eval(
            model: Any,
            loader: Any,
            criterion: Any,
            device: Any,
            *,
            return_outputs: bool = False,
        ) -> dict[str, Any]:
            if return_outputs:
                return orig_eval(model, loader, criterion, device, return_outputs=True)
            idx = call_idx["n"]
            call_idx["n"] += 1
            macro_f1, loss = scripted_val[idx]
            dummy_metrics = {
                "num_samples": len(CLASS_NAMES),
                "accuracy": macro_f1,
                "macro_f1": macro_f1,
                "weighted_f1": macro_f1,
                "class_names": list(CLASS_NAMES),
                "per_class": {},
                "confusion_matrix": [[0] * len(CLASS_NAMES) for _ in CLASS_NAMES],
            }
            return {"loss": loss, "metrics_body": dummy_metrics}

        monkeypatch.setattr(train_mod, "_evaluate_cnn_loader", _fake_eval)
        res = train_cnn(cfg, run_id="early_stop_cnn")

        assert res["metrics"]["total_epochs_run"] == 4
        assert res["metrics"]["best_epoch"] == 2
        ckpt = torch.load(res["checkpoint_path"], map_location="cpu", weights_only=True)
        assert ckpt["epoch"] == 2
        assert ckpt["val_macro_f1"] == 0.50
        assert ckpt["val_loss"] == 0.80


class TestTrainCliMain:
    def test_cli_seed_override_and_custom_run_id(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        output_root = tmp_path / "runs"
        checkpoint_root = tmp_path / "ckpts"
        cfg = _make_valid_config(
            data_root,
            split_csv,
            output_root,
            checkpoint_root,
            params={"n_estimators": 5},
            seed=42,
        )
        cfg_path = tmp_path / "exp_rgb_rf.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")

        # --seed appends _seed<N> to default run_id and overrides seed.
        main(["--config", str(cfg_path), "--seed", "7"])
        seed_run_dir = output_root / "exp_rgb_rf_seed7"
        assert (seed_run_dir / "resolved_config.json").is_file()
        assert (seed_run_dir / "metrics.json").is_file()
        assert (seed_run_dir / "val_predictions.csv").is_file()
        assert (seed_run_dir / "confusion_matrix_val.png").is_file()
        assert (checkpoint_root / "exp_rgb_rf_seed7" / "model.pkl").is_file()

        resolved = json.loads((seed_run_dir / "resolved_config.json").read_text(encoding="utf-8"))
        assert resolved["run_id"] == "exp_rgb_rf_seed7"
        assert resolved["config"]["seed"] == 7

        # --run-id uses explicit custom run_id.
        main(["--config", str(cfg_path), "--run-id", "custom_cli_run"])
        custom_run_dir = output_root / "custom_cli_run"
        assert (custom_run_dir / "resolved_config.json").is_file()
        assert (checkpoint_root / "custom_cli_run" / "model.pkl").is_file()

    def test_cli_cnn_seed_override_and_custom_run_id(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        output_root = tmp_path / "runs"
        checkpoint_root = tmp_path / "ckpts"
        cfg = _make_valid_cnn_config(
            data_root,
            split_csv,
            output_root,
            checkpoint_root,
            training={
                "epochs": 1,
                "batch_size": 4,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
                "early_stopping_patience": None,
                "device": "cpu",
            },
            seed=42,
        )
        cfg_path = tmp_path / "exp_ms_cnn.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")

        main(["--config", str(cfg_path), "--seed", "7"])
        seed_run_dir = output_root / "exp_ms_cnn_seed7"
        for artifact in (
            "resolved_config.json",
            "standardizer.json",
            "history.json",
            "training_curves.png",
            "metrics.json",
            "val_predictions.csv",
            "confusion_matrix_val.png",
        ):
            assert (seed_run_dir / artifact).is_file()
        assert (checkpoint_root / "exp_ms_cnn_seed7" / "best.pt").is_file()

        resolved = json.loads((seed_run_dir / "resolved_config.json").read_text(encoding="utf-8"))
        assert resolved["run_id"] == "exp_ms_cnn_seed7"
        assert resolved["config"]["seed"] == 7

        main(["--config", str(cfg_path), "--run-id", "custom_cnn_cli_run"])
        custom_run_dir = output_root / "custom_cnn_cli_run"
        assert (custom_run_dir / "resolved_config.json").is_file()
        assert (checkpoint_root / "custom_cnn_cli_run" / "best.pt").is_file()


class TestTrainTestSplitIsolation:
    def test_ast_never_requests_test_split_or_allow_test(self) -> None:
        train_src_path = Path(train_mod.__file__)
        tree = ast.parse(train_src_path.read_text(encoding="utf-8"))

        calls: list[ast.Call] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                func_name = (
                    func.id
                    if isinstance(func, ast.Name)
                    else func.attr
                    if isinstance(func, ast.Attribute)
                    else None
                )
                if func_name == "load_split_records":
                    calls.append(node)

        assert len(calls) >= 4
        for call in calls:
            # Split argument (2nd positional or keyword 'split') must be strictly "train" or "val".
            split_node = call.args[1] if len(call.args) >= 2 else None
            for kw in call.keywords:
                if kw.arg == "split":
                    split_node = kw.value
                if kw.arg == "allow_test":
                    assert isinstance(kw.value, ast.Constant) and kw.value.value is False
            assert isinstance(split_node, ast.Constant)
            assert split_node.value in {"train", "val"}

    def test_runtime_only_requests_train_and_val(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        cfg = _make_valid_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            params={"n_estimators": 5},
        )

        observed_calls: list[tuple[str, bool]] = []

        def _guarded_loader(
            split_csv_arg: Path,
            split: str,
            *,
            allow_test: bool = False,
            validate: bool = True,
            require_disjoint_groups: bool = False,
        ) -> list[SampleRecord]:
            assert split in {"train", "val"}
            assert allow_test is False
            observed_calls.append((split, allow_test))
            return real_load_split_records(
                split_csv_arg,
                split,  # type: ignore[arg-type]
                allow_test=allow_test,
                validate=validate,
                require_disjoint_groups=require_disjoint_groups,
            )

        monkeypatch.setattr(train_mod, "load_split_records", _guarded_loader)
        train_baseline(cfg, run_id="isolation_check")

        assert observed_calls == [("train", False), ("val", False)]

    def test_runtime_cnn_only_requests_train_and_val(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        cfg = _make_valid_cnn_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            training={
                "epochs": 1,
                "batch_size": 4,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
                "early_stopping_patience": None,
                "device": "cpu",
            },
        )

        observed_calls: list[tuple[str, bool]] = []

        def _guarded_loader(
            split_csv_arg: Path,
            split: str,
            *,
            allow_test: bool = False,
            validate: bool = True,
            require_disjoint_groups: bool = False,
        ) -> list[SampleRecord]:
            assert split in {"train", "val"}
            assert allow_test is False
            observed_calls.append((split, allow_test))
            return real_load_split_records(
                split_csv_arg,
                split,  # type: ignore[arg-type]
                allow_test=allow_test,
                validate=validate,
                require_disjoint_groups=require_disjoint_groups,
            )

        monkeypatch.setattr(train_mod, "load_split_records", _guarded_loader)
        train_cnn(cfg, run_id="cnn_isolation_check")

        assert observed_calls == [("train", False), ("val", False)]


def _create_separable_10class_dataset(base_dir: Path) -> tuple[Path, Path]:
    """Create a tiny 10-class 13-band dataset where each class dominates its own band."""
    data_root = base_dir / "raw"
    split_csv = base_dir / "splits" / "separable_split.csv"
    records: list[SampleRecord] = []

    sample_counter = 1
    split_plan = (("train", 2), ("val", 1), ("test", 1))
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        for split_name, count in split_plan:
            for k in range(count):
                stem = f"{cls_name}/{cls_name}_{sample_counter}"
                rel_path = f"{stem}.tif"
                gradient = np.arange(64, dtype=np.uint16).reshape(8, 8)
                patch = np.full((len(ALL_BANDS), 8, 8), 200, dtype=np.uint16) + gradient
                patch[cls_idx] = np.uint16(3000 + k * 20) + gradient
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
                        spatial_group=f"sep_{split_name}_{cls_idx}_{k}",
                    )
                )
                sample_counter += 1

    save_split_csv(records, split_csv)
    return data_root, split_csv


class TestTrainCnnMechanics:
    def test_tiny_cnn_overfits_separable_20_patches(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_separable_10class_dataset(tmp_path / "dataset")
        cfg = _make_valid_cnn_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            bands=ALL_BANDS,
            params={"channels": [16, 32], "convs_per_stage": 1, "dropout": 0.0},
            training={
                "epochs": 30,
                "batch_size": 10,
                "learning_rate": 1e-2,
                "weight_decay": 0.0,
                "min_lr": 1e-4,
                "early_stopping_patience": None,
                "augment": False,
                "device": "cpu",
                "deterministic": False,
            },
            io={"max_workers": 1, "preload": True, "num_workers": 0},
            seed=7,
        )

        res = train_cnn(cfg, run_id="tiny_overfit")
        history = json.loads((Path(res["run_dir"]) / "history.json").read_text(encoding="utf-8"))
        assert len(history) == 30
        assert history[-1]["train_loss"] < history[0]["train_loss"] * 0.3
        assert history[-1]["train_accuracy"] >= 0.90

    def test_training_loop_calls_zero_grad_before_each_step(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        cfg = _make_valid_cnn_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            training={
                "epochs": 1,
                "batch_size": 4,
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "min_lr": 1e-5,
                "early_stopping_patience": None,
                "augment": False,
                "device": "cpu",
                "deterministic": False,
            },
        )

        stats = {"zero_grad_calls": 0, "step_calls": 0}
        real_adamw = torch.optim.AdamW

        class _SpyAdamW(real_adamw):  # type: ignore[misc, valid-type]
            def zero_grad(self, set_to_none: bool = True) -> None:
                stats["zero_grad_calls"] += 1
                super().zero_grad(set_to_none=set_to_none)
                for group in self.param_groups:
                    for param in group["params"]:
                        assert param.grad is None or bool(torch.all(param.grad == 0))

            def step(self, closure: Any = None) -> Any:
                stats["step_calls"] += 1
                assert stats["zero_grad_calls"] == stats["step_calls"]
                return super().step(closure=closure)

        monkeypatch.setattr(torch.optim, "AdamW", _SpyAdamW)
        train_cnn(cfg, run_id="spy_zero_grad")
        assert stats["zero_grad_calls"] == 5
        assert stats["step_calls"] == 5

    def test_training_and_eval_modes_switch_correctly_and_affect_bn_dropout(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        cfg = _make_valid_cnn_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            training={
                "epochs": 1,
                "batch_size": 4,
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "min_lr": 1e-5,
                "early_stopping_patience": None,
                "augment": False,
                "device": "cpu",
                "deterministic": False,
            },
        )

        modes_seen: list[bool] = []
        orig_build_cnn = train_mod.build_cnn

        def _spy_build_cnn(*args: Any, **kwargs: Any) -> EuroSATCNN:
            model = orig_build_cnn(*args, **kwargs)
            model.register_forward_pre_hook(lambda mod, _inp: modes_seen.append(mod.training))
            return model

        monkeypatch.setattr(train_mod, "build_cnn", _spy_build_cnn)
        train_cnn(cfg, run_id="spy_modes")

        # 20 train samples / batch 4 = 5 train batches (True), then 10 val samples / batch 4 = 3 val batches (False)
        # followed by final best-checkpoint val evaluation (3 more False batches).
        assert modes_seen[:5] == [True] * 5
        assert all(m is False for m in modes_seen[5:])
        assert len(modes_seen) >= 8

        # Direct BatchNorm2d and Dropout behavioral check in train() vs eval() mode.
        model = EuroSATCNN(
            in_channels=3,
            num_classes=len(CLASS_NAMES),
            channels=(8, 16),
            convs_per_stage=1,
            dropout=0.5,
        )
        bn_layer = next(m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
        assert bn_layer.running_mean is not None
        x = torch.randn(4, 3, 16, 16) * 2.0 + 3.0

        init_mean = bn_layer.running_mean.detach().clone()
        model.train()
        torch.manual_seed(1)
        out_train_1 = model(x).detach().clone()
        torch.manual_seed(2)
        out_train_2 = model(x).detach().clone()
        assert not torch.equal(bn_layer.running_mean, init_mean)
        assert not torch.equal(out_train_1, out_train_2)

        eval_mean_before = bn_layer.running_mean.detach().clone()
        model.eval()
        with torch.no_grad():
            torch.manual_seed(1)
            out_eval_1 = model(x).detach().clone()
            torch.manual_seed(2)
            out_eval_2 = model(x).detach().clone()
        assert torch.equal(bn_layer.running_mean, eval_mean_before)
        assert torch.equal(out_eval_1, out_eval_2)

    def test_cosine_lr_scheduler_steps_monotonically(self, tmp_path: Path) -> None:
        data_root, split_csv = _create_synthetic_10class_dataset(tmp_path / "dataset")
        lr0 = 1e-2
        min_lr = 1e-4
        epochs = 4
        cfg = _make_valid_cnn_config(
            data_root,
            split_csv,
            tmp_path / "runs",
            tmp_path / "ckpts",
            training={
                "epochs": epochs,
                "batch_size": 10,
                "learning_rate": lr0,
                "weight_decay": 0.0,
                "min_lr": min_lr,
                "early_stopping_patience": None,
                "augment": False,
                "device": "cpu",
                "deterministic": False,
            },
        )

        res = train_cnn(cfg, run_id="cosine_lr_check")
        history = json.loads((Path(res["run_dir"]) / "history.json").read_text(encoding="utf-8"))
        lrs = [float(entry["lr"]) for entry in history]
        expected_lrs = [
            min_lr + 0.5 * (lr0 - min_lr) * (1.0 + math.cos(math.pi * t / epochs))
            for t in range(epochs)
        ]

        assert lrs[0] == pytest.approx(lr0, abs=1e-12)
        assert all(a > b for a, b in zip(lrs, lrs[1:]))
        assert lrs[-1] > min_lr
        np.testing.assert_allclose(lrs, expected_lrs, rtol=1e-12, atol=1e-12)
