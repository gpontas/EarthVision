"""Training CLI and experiment-tracking workflow for EarthVision (train/val only)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import pickle
import platform
import re
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np
import rasterio
import sklearn
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from earthvision.dataset import EuroSATDataset
from earthvision.evaluate import (
    compute_classification_metrics,
    save_confusion_matrix_plot,
    save_predictions_csv,
    save_training_curves_plot,
)
from earthvision.models import (
    ALLOWED_CNN_PARAM_KEYS,
    EuroSATCNN,
    baseline_feature_names,
    build_baseline_pipeline,
    build_cnn,
    extract_patch_band_stats,
)
from earthvision.preprocessing import (
    RandomDihedralTransform,
    extract_dataset_features,
    fit_band_standardizer,
    make_torch_generator,
    make_worker_init_fn,
    seed_everything,
)
from earthvision.splits import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    load_split_records,
    resolve_band_indices,
)

logger = logging.getLogger(__name__)

_REQUIRED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "model_family",
        "data_root",
        "split_csv",
        "require_disjoint_groups",
        "bands",
        "seed",
        "output_root",
        "checkpoint_root",
        "model",
        "io",
    }
)
_SUPPORTED_MODEL_FAMILIES: frozenset[str] = frozenset({"baseline", "cnn"})
_ALLOWED_MODEL_KEYS: frozenset[str] = frozenset({"type", "params"})
_ALLOWED_BASELINE_IO_KEYS: frozenset[str] = frozenset({"max_workers"})
_ALLOWED_CNN_IO_KEYS: frozenset[str] = frozenset({"max_workers", "preload", "num_workers"})
_REQUIRED_CNN_TRAINING_KEYS: frozenset[str] = frozenset(
    {"epochs", "batch_size", "learning_rate", "weight_decay"}
)
_ALLOWED_CNN_TRAINING_KEYS: frozenset[str] = _REQUIRED_CNN_TRAINING_KEYS | frozenset(
    {"min_lr", "early_stopping_patience", "augment", "device", "deterministic"}
)
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_non_empty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config field {field!r} must be a non-empty string, got {value!r}.")
    return value


def _validate_int(value: Any, field: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Config field {field!r} must be an integer, got {value!r}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"Config field {field!r} must be >= {min_value}, got {value}.")
    return int(value)


def _validate_float(
    value: Any,
    field: str,
    *,
    min_value: float | None = None,
    strictly_greater: bool = False,
    less_than: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Config field {field!r} must be numeric, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Config field {field!r} must be finite, got {value!r}.")
    if min_value is not None:
        if strictly_greater and fval <= min_value:
            raise ValueError(f"Config field {field!r} must be > {min_value}, got {fval}.")
        if not strictly_greater and fval < min_value:
            raise ValueError(f"Config field {field!r} must be >= {min_value}, got {fval}.")
    if less_than is not None and fval >= less_than:
        raise ValueError(f"Config field {field!r} must be < {less_than}, got {fval}.")
    return fval


def _validate_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Config field {field!r} must be a bool, got {value!r}.")
    return value


def validate_run_id(run_id: str) -> str:
    """Validate that ``run_id`` is filesystem-safe and free of path traversal.

    Args:
        run_id: Candidate run directory identifier.

    Returns:
        Validated ``run_id`` string.

    Raises:
        ValueError: If ``run_id`` is empty, contains separators/``..``, or illegal characters.
    """
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string.")
    if ".." in run_id or not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            f"Invalid run_id {run_id!r}: must match {_RUN_ID_PATTERN.pattern!r} without '..'."
        )
    return run_id


def validate_train_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an experiment training configuration against the strict schema.

    Args:
        config: Raw configuration mapping loaded from JSON.

    Returns:
        Normalized copy of the validated configuration dictionary.

    Raises:
        TypeError: If ``config`` is not a mapping.
        ValueError: If required keys are missing, unknown keys exist, or any field has an invalid value.
    """
    if not isinstance(config, Mapping):
        raise TypeError(f"Training config must be a mapping, got {type(config).__name__}.")

    if "model_family" not in config:
        missing_init = sorted(_REQUIRED_TOP_LEVEL_KEYS - set(config.keys()))
        raise ValueError(f"Missing required config keys: {missing_init}.")

    model_family = config["model_family"]
    if model_family not in _SUPPORTED_MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported model_family {model_family!r}. Supported: {sorted(_SUPPORTED_MODEL_FAMILIES)}."
        )

    expected_keys = (
        _REQUIRED_TOP_LEVEL_KEYS
        if model_family == "baseline"
        else (_REQUIRED_TOP_LEVEL_KEYS | {"training"})
    )
    keys = set(config.keys())
    missing = sorted(expected_keys - keys)
    extra = sorted(keys - expected_keys)
    if missing:
        raise ValueError(f"Missing required config keys: {missing}.")
    if extra:
        raise ValueError(f"Unknown config keys: {extra}.")

    data_root = _validate_non_empty_str(config["data_root"], "data_root")
    split_csv = _validate_non_empty_str(config["split_csv"], "split_csv")
    output_root = _validate_non_empty_str(config["output_root"], "output_root")
    checkpoint_root = _validate_non_empty_str(config["checkpoint_root"], "checkpoint_root")
    require_disjoint_groups = _validate_bool(
        config["require_disjoint_groups"], "require_disjoint_groups"
    )

    raw_bands = config["bands"]
    if isinstance(raw_bands, (str, bytes)) or not isinstance(raw_bands, Sequence):
        raise ValueError("Config field 'bands' must be a list/sequence of Sentinel-2 band names.")
    bands = [str(b) for b in raw_bands]
    resolve_band_indices(bands)

    seed = _validate_int(config["seed"], "seed")

    raw_model = config["model"]
    if not isinstance(raw_model, Mapping):
        raise ValueError(f"Config field 'model' must be a mapping, got {type(raw_model).__name__}.")
    model_extra = sorted(set(raw_model.keys()) - _ALLOWED_MODEL_KEYS)
    if model_extra:
        raise ValueError(f"Unknown keys in config['model']: {model_extra}.")
    if "type" not in raw_model:
        raise ValueError("Missing required key 'type' in config['model'].")
    model_type = raw_model["type"]

    raw_params = raw_model.get("params", {})
    if not isinstance(raw_params, Mapping):
        raise ValueError(
            f"Config field 'model.params' must be a mapping, got {type(raw_params).__name__}."
        )

    raw_io = config["io"]
    if not isinstance(raw_io, Mapping):
        raise ValueError(f"Config field 'io' must be a mapping, got {type(raw_io).__name__}.")

    if model_family == "baseline":
        if not isinstance(model_type, str) or model_type not in {"rf", "logreg"}:
            raise ValueError(
                f"Unsupported baseline model type {model_type!r}. Expected 'rf' or 'logreg'."
            )
        if "random_state" in raw_params:
            raise ValueError(
                "Do not set 'random_state' in config['model']['params']; use top-level 'seed'."
            )
        io_extra = sorted(set(raw_io.keys()) - _ALLOWED_BASELINE_IO_KEYS)
        if io_extra:
            raise ValueError(f"Unknown keys in config['io']: {io_extra}.")
        max_workers = _validate_int(raw_io.get("max_workers", 1), "io.max_workers", min_value=1)
        return {
            "model_family": model_family,
            "data_root": data_root,
            "split_csv": split_csv,
            "require_disjoint_groups": require_disjoint_groups,
            "bands": bands,
            "seed": seed,
            "output_root": output_root,
            "checkpoint_root": checkpoint_root,
            "model": {
                "type": model_type,
                "params": dict(raw_params),
            },
            "io": {
                "max_workers": max_workers,
            },
        }

    # CNN configuration validation
    if model_type != "eurosat_cnn":
        raise ValueError(
            f"Unsupported cnn model type {model_type!r}. Expected 'eurosat_cnn'."
        )
    cnn_param_extra = sorted(set(raw_params.keys()) - ALLOWED_CNN_PARAM_KEYS)
    if cnn_param_extra:
        raise ValueError(f"Unknown keys in config['model']['params']: {cnn_param_extra}.")
    raw_channels = raw_params.get("channels", [32, 64, 128, 256])
    if isinstance(raw_channels, (str, bytes)) or not isinstance(raw_channels, Sequence) or not raw_channels:
        raise ValueError("Config field 'model.params.channels' must be a non-empty list of ints.")
    channels = [_validate_int(c, "model.params.channels element", min_value=1) for c in raw_channels]
    convs_per_stage = _validate_int(
        raw_params.get("convs_per_stage", 2), "model.params.convs_per_stage", min_value=1
    )
    dropout = _validate_float(
        raw_params.get("dropout", 0.2), "model.params.dropout", min_value=0.0, less_than=1.0
    )

    raw_training = config["training"]
    if not isinstance(raw_training, Mapping):
        raise ValueError(
            f"Config field 'training' must be a mapping, got {type(raw_training).__name__}."
        )
    train_keys = set(raw_training.keys())
    train_missing = sorted(_REQUIRED_CNN_TRAINING_KEYS - train_keys)
    train_extra = sorted(train_keys - _ALLOWED_CNN_TRAINING_KEYS)
    if train_missing:
        raise ValueError(f"Missing required keys in config['training']: {train_missing}.")
    if train_extra:
        raise ValueError(f"Unknown keys in config['training']: {train_extra}.")

    epochs = _validate_int(raw_training["epochs"], "training.epochs", min_value=1)
    batch_size = _validate_int(raw_training["batch_size"], "training.batch_size", min_value=1)
    learning_rate = _validate_float(
        raw_training["learning_rate"], "training.learning_rate", min_value=0.0, strictly_greater=True
    )
    weight_decay = _validate_float(
        raw_training["weight_decay"], "training.weight_decay", min_value=0.0
    )
    min_lr = _validate_float(raw_training.get("min_lr", 1e-5), "training.min_lr", min_value=0.0)
    if min_lr > learning_rate:
        raise ValueError(
            f"Config field 'training.min_lr' ({min_lr}) cannot exceed 'training.learning_rate' ({learning_rate})."
        )
    raw_patience = raw_training.get("early_stopping_patience", 7)
    early_stopping_patience = (
        None
        if raw_patience is None
        else _validate_int(raw_patience, "training.early_stopping_patience", min_value=1)
    )
    augment = _validate_bool(raw_training.get("augment", True), "training.augment")
    device_pref = raw_training.get("device", "auto")
    if not isinstance(device_pref, str) or device_pref not in {"auto", "cpu", "cuda"}:
        raise ValueError(
            f"Config field 'training.device' must be 'auto', 'cpu', or 'cuda', got {device_pref!r}."
        )
    deterministic = _validate_bool(raw_training.get("deterministic", False), "training.deterministic")

    io_extra = sorted(set(raw_io.keys()) - _ALLOWED_CNN_IO_KEYS)
    if io_extra:
        raise ValueError(f"Unknown keys in config['io']: {io_extra}.")
    max_workers = _validate_int(raw_io.get("max_workers", 1), "io.max_workers", min_value=1)
    preload = _validate_bool(raw_io.get("preload", False), "io.preload")
    num_workers = _validate_int(raw_io.get("num_workers", 0), "io.num_workers", min_value=0)
    if preload and num_workers > 0:
        raise ValueError(
            "io.preload=True cannot be combined with io.num_workers > 0 (avoids worker cache duplication)."
        )

    return {
        "model_family": model_family,
        "data_root": data_root,
        "split_csv": split_csv,
        "require_disjoint_groups": require_disjoint_groups,
        "bands": bands,
        "seed": seed,
        "output_root": output_root,
        "checkpoint_root": checkpoint_root,
        "model": {
            "type": model_type,
            "params": {
                "channels": channels,
                "convs_per_stage": convs_per_stage,
                "dropout": dropout,
            },
        },
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "min_lr": min_lr,
            "early_stopping_patience": early_stopping_patience,
            "augment": augment,
            "device": device_pref,
            "deterministic": deterministic,
        },
        "io": {
            "max_workers": max_workers,
            "preload": preload,
            "num_workers": num_workers,
        },
    }


def _to_posix_path_str(path: Path, *, base_dir: Path | None = None) -> str:
    cwd = (base_dir or Path.cwd()).resolve()
    resolved = path if path.is_absolute() else (cwd / path)
    resolved = resolved.resolve()
    try:
        return resolved.relative_to(cwd).as_posix()
    except ValueError:
        return resolved.as_posix()


def _get_git_status() -> tuple[str, bool | None]:
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return commit, bool(dirty_out.strip())
    except (subprocess.SubprocessError, OSError):
        return "unknown", None


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def _resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_pref == "cpu":
        return torch.device("cpu")
    if device_pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested training.device='cuda', but CUDA is not available.")
        return torch.device("cuda")
    raise ValueError(f"Unsupported device preference: {device_pref!r}.")


def _build_resolved_metadata(
    *,
    run_id: str,
    normalized_cfg: Mapping[str, Any],
    config_path: Path | None,
    command: str | None,
    git_commit: str,
    git_dirty: bool | None,
    device: str,
    ckpt_path: Path,
    extra_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "run_id": run_id,
        "config": dict(normalized_cfg),
        "config_path": _to_posix_path_str(config_path) if config_path is not None else None,
        "command": command,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "device": device,
        "torch_num_threads": torch.get_num_threads(),
        "library_versions": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "scikit_learn": sklearn.__version__,
            "rasterio": rasterio.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "checkpoint_path": _to_posix_path_str(ckpt_path),
    }
    if extra_fields:
        payload.update(extra_fields)
    return payload


def _evaluate_cnn_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    *,
    return_outputs: bool = False,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []
    prob_parts: list[np.ndarray] = []

    with torch.inference_mode():
        for x_batch, y_batch in loader:
            x_dev = x_batch.to(device)
            y_dev = y_batch.to(device=device, dtype=torch.long)
            logits = model(x_dev)
            loss = criterion(logits, y_dev)
            batch_n = int(y_dev.shape[0])
            total_loss += float(loss.item()) * batch_n
            total_samples += batch_n

            preds = logits.argmax(dim=1)
            y_true_parts.append(y_dev.cpu().numpy().astype(np.int64, copy=False))
            y_pred_parts.append(preds.cpu().numpy().astype(np.int64, copy=False))
            if return_outputs:
                probs = torch.softmax(logits, dim=1)
                prob_parts.append(probs.cpu().numpy().astype(np.float64, copy=False))

    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)
    metrics_body = compute_classification_metrics(y_true, y_pred, class_names=CLASS_NAMES)
    out: dict[str, Any] = {
        "loss": total_loss / total_samples,
        "metrics_body": metrics_body,
        "y_true": y_true,
        "y_pred": y_pred,
    }
    if return_outputs:
        out["probs"] = np.concatenate(prob_parts, axis=0)
    return out


def train_baseline(
    config: Mapping[str, Any],
    *,
    run_id: str,
    config_path: Path | None = None,
    overwrite: bool = False,
    command: str | None = None,
) -> dict[str, Any]:
    """Fit a classical scikit-learn baseline on train and evaluate strictly on val.

    Args:
        config: Validated or raw training config dictionary for ``model_family="baseline"``.
        run_id: Unique folder name under ``output_root`` and ``checkpoint_root``.
        config_path: Optional path to the source config JSON for provenance metadata.
        overwrite: If ``False``, raise ``FileExistsError`` when ``output_root / run_id`` exists.
        command: Optional CLI invocation string recorded in ``resolved_config.json``.

    Returns:
        Summary dictionary with ``run_id``, ``run_dir``, ``checkpoint_path``, and ``metrics``.

    Raises:
        FileExistsError: If the run directory already exists and ``overwrite=False``.
        FileNotFoundError: If ``data_root`` or ``split_csv`` does not exist.
        ValueError: If config validation fails, splits fail validation, or fitted class indices
            do not match ``0..len(CLASS_NAMES)-1``.
    """
    cfg = validate_train_config(config)
    if cfg["model_family"] != "baseline":
        raise ValueError(
            f"train_baseline expects model_family='baseline', got {cfg['model_family']!r}."
        )
    validated_run_id = validate_run_id(run_id)

    output_root = Path(cfg["output_root"])
    checkpoint_root = Path(cfg["checkpoint_root"])
    run_dir = output_root / validated_run_id
    if run_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Run directory already exists: {run_dir}. Pass --overwrite or a different --run-id."
        )

    t_start = time.perf_counter()
    seed = cfg["seed"]
    seed_everything(seed)

    data_root = Path(cfg["data_root"])
    split_csv = Path(cfg["split_csv"])
    bands = tuple(cfg["bands"])
    feature_names = baseline_feature_names(bands)
    max_workers = int(cfg["io"]["max_workers"])
    require_disjoint = bool(cfg["require_disjoint_groups"])

    train_records = load_split_records(
        split_csv,
        "train",
        require_disjoint_groups=require_disjoint,
    )
    val_records = load_split_records(
        split_csv,
        "val",
        require_disjoint_groups=require_disjoint,
    )

    logger.info(
        "Extracting baseline features (%s, %d bands, max_workers=%d): train=%d, val=%d",
        validated_run_id,
        len(bands),
        max_workers,
        len(train_records),
        len(val_records),
    )

    t0 = time.perf_counter()
    x_train, y_train = extract_dataset_features(
        train_records,
        data_root,
        bands,
        extract_patch_band_stats,
        max_workers=max_workers,
    )
    feat_train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_val, y_val = extract_dataset_features(
        val_records,
        data_root,
        bands,
        extract_patch_band_stats,
        max_workers=max_workers,
    )
    feat_val_s = time.perf_counter() - t0

    model_type = str(cfg["model"]["type"])
    model_params = dict(cfg["model"]["params"])
    pipeline = build_baseline_pipeline(model_type, model_params, seed=seed)

    t0 = time.perf_counter()
    pipeline.fit(x_train, y_train)
    fit_s = time.perf_counter() - t0

    expected_classes = np.arange(len(CLASS_NAMES), dtype=np.int64)
    if not np.array_equal(pipeline.classes_, expected_classes):
        raise ValueError(
            f"Fitted pipeline classes {pipeline.classes_.tolist()} do not match expected {expected_classes.tolist()}."
        )

    normalized_cfg = {
        **cfg,
        "data_root": _to_posix_path_str(data_root),
        "split_csv": _to_posix_path_str(split_csv),
        "output_root": _to_posix_path_str(output_root),
        "checkpoint_root": _to_posix_path_str(checkpoint_root),
    }

    git_commit, git_dirty = _get_git_status()
    ckpt_dir = checkpoint_root / validated_run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "model.pkl"
    ckpt_payload = {
        "model_family": "baseline",
        "model_type": model_type,
        "config": normalized_cfg,
        "pipeline": pipeline,
        "bands": list(bands),
        "feature_names": list(feature_names),
        "class_names": list(CLASS_NAMES),
        "class_to_idx": dict(CLASS_TO_IDX),
        "seed": seed,
        "split_csv": _to_posix_path_str(split_csv),
        "git_commit": git_commit,
    }
    with ckpt_path.open("wb") as f:
        pickle.dump(ckpt_payload, f)

    with ckpt_path.open("rb") as f:
        reloaded_ckpt = pickle.load(f)
    reloaded_pipeline = reloaded_ckpt["pipeline"]
    if not np.array_equal(reloaded_pipeline.classes_, expected_classes):
        raise ValueError("Reloaded pipeline classes mismatch expected class indices.")

    t0 = time.perf_counter()
    y_pred = np.asarray(reloaded_pipeline.predict(x_val), dtype=np.int64)
    probs = np.asarray(reloaded_pipeline.predict_proba(x_val), dtype=np.float64)
    val_predict_s = time.perf_counter() - t0
    total_s = time.perf_counter() - t_start

    metrics_body = compute_classification_metrics(y_val, y_pred, class_names=CLASS_NAMES)
    metrics_payload: dict[str, Any] = {
        "run_id": validated_run_id,
        "split": "val",
        "model_family": "baseline",
        "model_type": model_type,
        **metrics_body,
        "timing": {
            "feature_extraction_train_s": round(feat_train_s, 4),
            "feature_extraction_val_s": round(feat_val_s, 4),
            "fit_wall_time_s": round(fit_s, 4),
            "val_predict_wall_time_s": round(val_predict_s, 4),
            "total_wall_time_s": round(total_s, 4),
        },
    }

    resolved_payload = _build_resolved_metadata(
        run_id=validated_run_id,
        normalized_cfg=normalized_cfg,
        config_path=config_path,
        command=command,
        git_commit=git_commit,
        git_dirty=git_dirty,
        device="cpu",
        ckpt_path=ckpt_path,
        extra_fields={"feature_names": list(feature_names)},
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "resolved_config.json", resolved_payload)
    _write_json(run_dir / "metrics.json", metrics_payload)
    save_predictions_csv(
        run_dir / "val_predictions.csv",
        val_records,
        y_pred,
        probs,
        class_names=CLASS_NAMES,
    )
    save_confusion_matrix_plot(
        metrics_body["confusion_matrix"],
        CLASS_NAMES,
        run_dir / "confusion_matrix_val.png",
        title=f"{validated_run_id} (val) | acc={metrics_body['accuracy']:.4f}, macro_f1={metrics_body['macro_f1']:.4f}",
    )

    logger.info(
        "Completed %s: val_acc=%.4f, val_macro_f1=%.4f (%.2fs)",
        validated_run_id,
        metrics_body["accuracy"],
        metrics_body["macro_f1"],
        total_s,
    )
    return {
        "run_id": validated_run_id,
        "run_dir": run_dir,
        "checkpoint_path": ckpt_path,
        "metrics": metrics_payload,
    }


def train_cnn(
    config: Mapping[str, Any],
    *,
    run_id: str,
    config_path: Path | None = None,
    overwrite: bool = False,
    command: str | None = None,
) -> dict[str, Any]:
    """Train a PyTorch ``EuroSATCNN`` from scratch on train and select on val.

    Args:
        config: Validated or raw training config dictionary for ``model_family="cnn"``.
        run_id: Unique folder name under ``output_root`` and ``checkpoint_root``.
        config_path: Optional path to the source config JSON for provenance metadata.
        overwrite: If ``False``, raise ``FileExistsError`` when ``output_root / run_id`` exists.
        command: Optional CLI invocation string recorded in ``resolved_config.json``.

    Returns:
        Summary dictionary with ``run_id``, ``run_dir``, ``checkpoint_path``, and ``metrics``.

    Raises:
        FileExistsError: If the run directory already exists and ``overwrite=False``.
        FileNotFoundError: If ``data_root`` or ``split_csv`` does not exist.
        RuntimeError: If CUDA is explicitly requested while unavailable.
        ValueError: If config validation fails, splits fail validation, or model setup fails.
    """
    cfg = validate_train_config(config)
    if cfg["model_family"] != "cnn":
        raise ValueError(f"train_cnn expects model_family='cnn', got {cfg['model_family']!r}.")
    validated_run_id = validate_run_id(run_id)

    output_root = Path(cfg["output_root"])
    checkpoint_root = Path(cfg["checkpoint_root"])
    run_dir = output_root / validated_run_id
    if run_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Run directory already exists: {run_dir}. Pass --overwrite or a different --run-id."
        )

    t_start = time.perf_counter()
    seed = int(cfg["seed"])
    train_cfg = cfg["training"]
    io_cfg = cfg["io"]
    seed_everything(seed, deterministic=bool(train_cfg["deterministic"]))
    device = _resolve_device(str(train_cfg["device"]))

    data_root = Path(cfg["data_root"])
    split_csv = Path(cfg["split_csv"])
    bands = tuple(cfg["bands"])
    require_disjoint = bool(cfg["require_disjoint_groups"])
    max_workers = int(io_cfg["max_workers"])
    preload = bool(io_cfg["preload"])
    num_workers = int(io_cfg["num_workers"])

    train_records = load_split_records(
        split_csv,
        "train",
        require_disjoint_groups=require_disjoint,
    )
    val_records = load_split_records(
        split_csv,
        "val",
        require_disjoint_groups=require_disjoint,
    )

    rel_split_csv = _to_posix_path_str(split_csv)
    t0 = time.perf_counter()
    standardizer = fit_band_standardizer(
        train_records,
        data_root,
        bands,
        split_source=rel_split_csv,
        max_workers=max_workers,
    )
    std_fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    train_transform = RandomDihedralTransform() if bool(train_cfg["augment"]) else None
    train_ds = EuroSATDataset(
        records=train_records,
        data_root=data_root,
        bands=bands,
        standardizer=standardizer,
        transform=train_transform,
        preload=preload,
        preload_workers=max_workers,
    )
    val_ds = EuroSATDataset(
        records=val_records,
        data_root=data_root,
        bands=bands,
        standardizer=standardizer,
        transform=None,
        preload=preload,
        preload_workers=max_workers,
    )
    dataset_setup_s = time.perf_counter() - t0

    batch_size = int(train_cfg["batch_size"])
    worker_init = make_worker_init_fn() if num_workers > 0 else None
    loader_generator = make_torch_generator(seed)
    train_loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=False,
        worker_init_fn=worker_init,
        generator=loader_generator,
    )
    val_loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
        worker_init_fn=worker_init,
    )

    model = build_cnn(
        in_channels=len(bands),
        num_classes=len(CLASS_NAMES),
        params=cfg["model"]["params"],
    ).to(device)
    num_params = int(sum(p.numel() for p in model.parameters()))
    criterion = nn.CrossEntropyLoss()
    epochs = int(train_cfg["epochs"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=float(train_cfg["min_lr"]),
    )

    normalized_cfg = {
        **cfg,
        "data_root": _to_posix_path_str(data_root),
        "split_csv": rel_split_csv,
        "output_root": _to_posix_path_str(output_root),
        "checkpoint_root": _to_posix_path_str(checkpoint_root),
    }
    git_commit, git_dirty = _get_git_status()
    ckpt_dir = checkpoint_root / validated_run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best.pt"

    patience = train_cfg["early_stopping_patience"]
    best_val_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []

    logger.info(
        "Training EuroSATCNN (%s, %d bands, params=%d, device=%s, preload=%s): train=%d, val=%d",
        validated_run_id,
        len(bands),
        num_params,
        device.type,
        preload,
        len(train_records),
        len(val_records),
    )

    t_train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        lr_before_step = float(optimizer.param_groups[0]["lr"])
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for x_batch, y_batch in train_loader:
            x_dev = x_batch.to(device)
            y_dev = y_batch.to(device=device, dtype=torch.long)
            optimizer.zero_grad()
            logits = model(x_dev)
            loss = criterion(logits, y_dev)
            loss.backward()
            optimizer.step()

            batch_n = int(y_dev.shape[0])
            train_loss_sum += float(loss.item()) * batch_n
            train_correct += int((logits.argmax(dim=1) == y_dev).sum().item())
            train_total += batch_n

        scheduler.step()
        train_loss = train_loss_sum / train_total
        train_acc = train_correct / train_total

        val_res = _evaluate_cnn_loader(model, val_loader, criterion, device, return_outputs=False)
        val_loss = float(val_res["loss"])
        val_acc = float(val_res["metrics_body"]["accuracy"])
        val_macro_f1 = float(val_res["metrics_body"]["macro_f1"])
        ep_s = time.perf_counter() - t_ep

        history.append(
            {
                "epoch": epoch,
                "lr": lr_before_step,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": val_macro_f1,
                "epoch_time_s": round(ep_s, 4),
            }
        )

        improved = (val_macro_f1 > best_val_macro_f1) or (
            val_macro_f1 == best_val_macro_f1 and val_loss < best_val_loss
        )
        if improved:
            best_val_macro_f1 = val_macro_f1
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ckpt_payload = {
                "model_family": "cnn",
                "model_type": str(cfg["model"]["type"]),
                "config": normalized_cfg,
                "model_kwargs": model.model_kwargs(),
                "model_state_dict": cpu_state,
                "bands": list(bands),
                "class_names": list(CLASS_NAMES),
                "class_to_idx": dict(CLASS_TO_IDX),
                "standardizer": standardizer.to_dict(),
                "epoch": epoch,
                "val_macro_f1": val_macro_f1,
                "val_accuracy": val_acc,
                "val_loss": val_loss,
                "seed": seed,
                "split_csv": rel_split_csv,
                "git_commit": git_commit,
            }
            torch.save(ckpt_payload, ckpt_path)
        else:
            no_improve += 1

        logger.info(
            "Epoch %02d/%02d | lr=%.2e | train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f macro_f1=%.4f%s (%.1fs)",
            epoch,
            epochs,
            lr_before_step,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            val_macro_f1,
            " *" if improved else "",
            ep_s,
        )

        if patience is not None and no_improve >= int(patience):
            logger.info(
                "Early stopping at epoch %d (best_epoch=%d, best_val_macro_f1=%.4f).",
                epoch,
                best_epoch,
                best_val_macro_f1,
            )
            break

    train_wall_s = time.perf_counter() - t_train_start

    reloaded_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    eval_model = EuroSATCNN(**reloaded_ckpt["model_kwargs"]).to(device)
    eval_model.load_state_dict(reloaded_ckpt["model_state_dict"])

    t0 = time.perf_counter()
    final_val = _evaluate_cnn_loader(eval_model, val_loader, criterion, device, return_outputs=True)
    val_eval_s = time.perf_counter() - t0
    total_s = time.perf_counter() - t_start

    metrics_body = final_val["metrics_body"]
    metrics_payload: dict[str, Any] = {
        "run_id": validated_run_id,
        "split": "val",
        "model_family": "cnn",
        "model_type": str(cfg["model"]["type"]),
        "best_epoch": int(best_epoch),
        "total_epochs_run": len(history),
        "best_val_loss": float(final_val["loss"]),
        **metrics_body,
        "timing": {
            "standardizer_fit_s": round(std_fit_s, 4),
            "dataset_setup_s": round(dataset_setup_s, 4),
            "train_wall_time_s": round(train_wall_s, 4),
            "val_eval_wall_time_s": round(val_eval_s, 4),
            "total_wall_time_s": round(total_s, 4),
        },
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    std_path = run_dir / "standardizer.json"
    standardizer.save_json(std_path)

    resolved_payload = _build_resolved_metadata(
        run_id=validated_run_id,
        normalized_cfg=normalized_cfg,
        config_path=config_path,
        command=command,
        git_commit=git_commit,
        git_dirty=git_dirty,
        device=device.type,
        ckpt_path=ckpt_path,
        extra_fields={
            "num_parameters": num_params,
            "standardizer_path": _to_posix_path_str(std_path),
        },
    )

    _write_json(run_dir / "resolved_config.json", resolved_payload)
    _write_json(run_dir / "history.json", history)
    _write_json(run_dir / "metrics.json", metrics_payload)
    save_predictions_csv(
        run_dir / "val_predictions.csv",
        val_records,
        final_val["y_pred"],
        final_val["probs"],
        class_names=CLASS_NAMES,
    )
    save_confusion_matrix_plot(
        metrics_body["confusion_matrix"],
        CLASS_NAMES,
        run_dir / "confusion_matrix_val.png",
        title=(
            f"{validated_run_id} (val, ep {best_epoch}) | "
            f"acc={metrics_body['accuracy']:.4f}, macro_f1={metrics_body['macro_f1']:.4f}"
        ),
    )
    save_training_curves_plot(
        history,
        run_dir / "training_curves.png",
        title=f"{validated_run_id} Training Curves",
        best_epoch=best_epoch,
    )

    logger.info(
        "Completed %s: best_epoch=%d/%d, val_acc=%.4f, val_macro_f1=%.4f (%.2fs)",
        validated_run_id,
        best_epoch,
        len(history),
        metrics_body["accuracy"],
        metrics_body["macro_f1"],
        total_s,
    )
    return {
        "run_id": validated_run_id,
        "run_dir": run_dir,
        "checkpoint_path": ckpt_path,
        "metrics": metrics_payload,
    }


def run_from_config(
    config_path: Path,
    *,
    seed_override: int | None = None,
    run_id_override: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Load a JSON config file, apply optional CLI overrides, and run training.

    Args:
        config_path: Path to the JSON training configuration file.
        seed_override: Optional integer seed overriding ``config["seed"]`` and appending
            ``_seed<N>`` to the default ``run_id``.
        run_id_override: Optional explicit run directory identifier overriding the default.
        overwrite: If ``True``, allow writing into an existing run directory under ``output_root``.

    Returns:
        Summary dictionary returned by ``train_baseline`` or ``train_cnn`` containing
        ``run_id``, ``run_dir``, ``checkpoint_path``, and ``metrics``.

    Raises:
        FileNotFoundError: If ``config_path`` or configured data/split paths do not exist.
        FileExistsError: If the target run directory exists and ``overwrite=False``.
        ValueError: If JSON parsing, seed override, config validation, or training fails.
    """
    cfg_path = Path(config_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    raw_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict):
        raise ValueError(f"Top-level JSON in {cfg_path} must be an object.")

    if seed_override is not None:
        validated_seed = _validate_int(seed_override, "seed")
        raw_config["seed"] = validated_seed
        default_run_id = f"{cfg_path.stem}_seed{validated_seed}"
    else:
        default_run_id = cfg_path.stem

    run_id = run_id_override if run_id_override is not None else default_run_id
    cmd_parts = ["python", "-m", "earthvision.train", "--config", _to_posix_path_str(cfg_path)]
    if seed_override is not None:
        cmd_parts.extend(["--seed", str(validated_seed)])
    if run_id_override is not None:
        cmd_parts.extend(["--run-id", run_id_override])
    if overwrite:
        cmd_parts.append("--overwrite")

    validated = validate_train_config(raw_config)
    trainer = train_baseline if validated["model_family"] == "baseline" else train_cnn
    return trainer(
        validated,
        run_id=run_id,
        config_path=cfg_path,
        overwrite=overwrite,
        command=" ".join(cmd_parts),
    )


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for training EarthVision models on train/val splits.

    Args:
        argv: Optional sequence of CLI arguments (defaults to ``sys.argv[1:]``).

    Returns:
        None.

    Raises:
        SystemExit: On invalid CLI arguments.
        FileNotFoundError: If ``--config`` or configured data/split paths do not exist.
        FileExistsError: If the target run directory exists without ``--overwrite``.
        ValueError: If config validation or training fails.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train an EarthVision model from a JSON config.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the experiment JSON configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override (also appends _seed<N> to default run_id).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional custom run directory name under output_root and checkpoint_root.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing run directory under output_root.",
    )
    args = parser.parse_args(argv)
    result = run_from_config(
        args.config,
        seed_override=args.seed,
        run_id_override=args.run_id,
        overwrite=bool(args.overwrite),
    )
    metrics = result["metrics"]
    print(
        f"Run {result['run_id']} finished: "
        f"val_acc={metrics['accuracy']:.4f}, val_macro_f1={metrics['macro_f1']:.4f} "
        f"-> {result['run_dir']}"
    )


if __name__ == "__main__":
    main()
