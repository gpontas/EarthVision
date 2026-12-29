"""Evaluation, metric serialization, latency benchmarking, and error analysis."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import pickle
import platform
import subprocess
import sys
import time
from typing import Any, Literal, Mapping, Sequence

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import rasterio
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from earthvision.dataset import EuroSATDataset
from earthvision.models import (
    EuroSATCNN,
    baseline_feature_names,
    extract_patch_band_stats,
)
from earthvision.preprocessing import (
    BandStandardizer,
    COPERNICUS_ATTRIBUTION,
    extract_dataset_features,
    read_band_composite,
    read_patch_bands,
)
from earthvision.splits import (
    ALL_BANDS,
    CLASS_NAMES,
    RGB_BANDS,
    SampleRecord,
    load_split_records,
    resolve_band_indices,
)

logger = logging.getLogger(__name__)

_VALID_EVAL_SPLITS: tuple[str, ...] = ("val", "test")


def _validate_class_names(class_names: Sequence[str]) -> list[str]:
    if isinstance(class_names, (str, bytes)):
        raise ValueError("class_names must be a sequence of class name strings, not a string.")
    names = [str(c) for c in class_names]
    if len(names) < 2:
        raise ValueError(f"class_names must contain at least 2 classes, got {len(names)}.")
    if len(set(names)) != len(names):
        raise ValueError(f"class_names contains duplicates: {names}.")
    return names


def _as_label_array(values: Sequence[int] | np.ndarray, name: str, num_classes: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must contain integer class indices, got dtype {arr.dtype}.")
    arr_i64 = arr.astype(np.int64, copy=False)
    if int(arr_i64.min()) < 0 or int(arr_i64.max()) >= num_classes:
        raise ValueError(
            f"{name} indices must be in 0..{num_classes - 1}, "
            f"got range [{int(arr_i64.min())}, {int(arr_i64.max())}]."
        )
    return arr_i64


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute overall, macro/weighted, per-class, and confusion matrix classification metrics.

    Args:
        y_true: 1D sequence or integer array of ground-truth class indices in ``0..K-1``.
        y_pred: 1D sequence or integer array of predicted class indices in ``0..K-1``.
        class_names: Ordered class names of length ``K >= 2`` matching label indices ``0..K-1``.

    Returns:
        Dictionary containing ``num_samples``, ``accuracy``, ``macro_f1``, ``weighted_f1``,
        ``class_names``, ``per_class`` (precision/recall/f1/support per class), and
        ``confusion_matrix`` (``K x K`` integer list).

    Raises:
        ValueError: If inputs are empty, have mismatched lengths, invalid dtypes, or out-of-range labels.
    """
    names = _validate_class_names(class_names)
    num_classes = len(names)
    yt = _as_label_array(y_true, "y_true", num_classes)
    yp = _as_label_array(y_pred, "y_pred", num_classes)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"y_true and y_pred lengths must match, got {yt.shape[0]} vs {yp.shape[0]}."
        )

    labels = list(range(num_classes))
    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0))
    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(yt, yp, labels=labels)

    per_class: dict[str, dict[str, Any]] = {}
    for idx, cls_name in enumerate(names):
        per_class[cls_name] = {
            "precision": float(precisions[idx]),
            "recall": float(recalls[idx]),
            "f1": float(f1s[idx]),
            "support": int(supports[idx]),
        }

    return {
        "num_samples": int(yt.shape[0]),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "class_names": names,
        "per_class": per_class,
        "confusion_matrix": [[int(v) for v in row] for row in cm],
    }


def save_predictions_csv(
    path: Path,
    records: Sequence[SampleRecord],
    y_pred: Sequence[int] | np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> None:
    """Write per-sample predictions and class probabilities to a UTF-8 LF CSV file.

    Args:
        path: Output CSV path (parent directories created if absent).
        records: Non-empty sequence of ``SampleRecord`` objects of length ``N``.
        y_pred: Predicted class indices of shape ``(N,)`` in ``0..K-1``.
        probs: Class probability matrix of shape ``(N, K)`` with finite values.
        class_names: Ordered class names of length ``K`` matching columns of ``probs``.

    Returns:
        None.

    Raises:
        ValueError: If inputs are empty, shapes/labels mismatch, or ``probs`` contains non-finite values.
        OSError: If the output CSV cannot be written.
    """
    if not records:
        raise ValueError("records must not be empty.")
    names = _validate_class_names(class_names)
    num_classes = len(names)
    num_samples = len(records)

    yp = _as_label_array(y_pred, "y_pred", num_classes)
    if yp.shape[0] != num_samples:
        raise ValueError(
            f"y_pred length ({yp.shape[0]}) does not match records length ({num_samples})."
        )

    prob_arr = np.asarray(probs, dtype=np.float64)
    if prob_arr.ndim != 2 or prob_arr.shape != (num_samples, num_classes):
        raise ValueError(
            f"probs must have shape ({num_samples}, {num_classes}), got {prob_arr.shape}."
        )
    if not np.all(np.isfinite(prob_arr)):
        raise ValueError("probs contains non-finite values.")

    for r in records:
        if r.label_idx < 0 or r.label_idx >= num_classes:
            raise ValueError(
                f"Record {r.sample_id!r} has out-of-range label_idx={r.label_idx} for {num_classes} classes."
            )
        if r.label != names[r.label_idx]:
            raise ValueError(
                f"Record {r.sample_id!r} label {r.label!r} mismatches class_names[{r.label_idx}]={names[r.label_idx]!r}."
            )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prob_cols = [f"prob_{name}" for name in names]
    fieldnames = [
        "sample_id",
        "rel_path",
        "true_label",
        "true_idx",
        "pred_label",
        "pred_idx",
        *prob_cols,
    ]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fieldnames)
        for idx, r in enumerate(records):
            pred_idx = int(yp[idx])
            row = [
                r.sample_id,
                r.rel_path,
                r.label,
                int(r.label_idx),
                names[pred_idx],
                pred_idx,
                *[f"{float(p):.6f}" for p in prob_arr[idx]],
            ]
            writer.writerow(row)


def save_confusion_matrix_plot(
    cm: np.ndarray | Sequence[Sequence[int]],
    class_names: Sequence[str],
    path: Path,
    *,
    title: str,
) -> None:
    """Render and save a confusion matrix PNG headlessly via Matplotlib OO FigureCanvasAgg.

    Args:
        cm: Square confusion matrix of shape ``(K, K)`` where rows are true classes
            and columns are predicted classes.
        class_names: Ordered class names of length ``K >= 2``.
        path: Output PNG file path (parent directories created if absent).
        title: Figure title.

    Returns:
        None.

    Raises:
        ValueError: If ``cm`` is not a valid 2D square matrix matching ``class_names`` or has
            negative/non-finite entries.
        OSError: If the PNG file cannot be saved.
    """
    names = _validate_class_names(class_names)
    num_classes = len(names)
    cm_arr = np.asarray(cm, dtype=np.float64)
    if cm_arr.ndim != 2 or cm_arr.shape != (num_classes, num_classes):
        raise ValueError(
            f"Confusion matrix must have shape ({num_classes}, {num_classes}), got {cm_arr.shape}."
        )
    if not np.all(np.isfinite(cm_arr)) or np.any(cm_arr < 0):
        raise ValueError("Confusion matrix values must be finite and non-negative.")

    row_sums = cm_arr.sum(axis=1, keepdims=True)
    row_pct = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0) * 100.0

    fig = Figure(figsize=(10.5, 8.8), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    im = ax.imshow(row_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row recall (%)", fontsize=10)

    ticks = np.arange(num_classes)
    ax.set_xticks(ticks)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(ticks)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    ax.set_title(title, fontsize=12, pad=12)

    for i in range(num_classes):
        for j in range(num_classes):
            pct = float(row_pct[i, j])
            count = int(round(float(cm_arr[i, j])))
            text_color = "white" if pct >= 50.0 else "black"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7.5,
            )

    fig.tight_layout()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)


_REQUIRED_HISTORY_KEYS: tuple[str, ...] = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "val_macro_f1",
)


def save_training_curves_plot(
    history: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    title: str,
    best_epoch: int | None = None,
) -> None:
    """Render loss and accuracy/macro-F1 training curves headlessly via Matplotlib OO API.

    Args:
        history: Non-empty sequence of per-epoch metric dictionaries containing ``epoch``,
            ``train_loss``, ``train_accuracy``, ``val_loss``, ``val_accuracy``, and ``val_macro_f1``.
        path: Output PNG file path (parent directories created if absent).
        title: Overall figure title.
        best_epoch: Optional 1-based epoch number highlighted with a vertical dashed marker.

    Returns:
        None.

    Raises:
        ValueError: If ``history`` is empty, entries are not mappings or lack required finite
            numeric fields, or ``best_epoch`` is invalid.
        OSError: If the PNG file cannot be saved.
    """
    if isinstance(history, (str, bytes)) or not history:
        raise ValueError("history must be a non-empty sequence of epoch metric mappings.")
    if best_epoch is not None and (
        isinstance(best_epoch, bool) or not isinstance(best_epoch, int) or best_epoch < 1
    ):
        raise ValueError(f"best_epoch must be a positive integer (>= 1) or None, got {best_epoch!r}.")

    epochs: list[int] = []
    train_loss: list[float] = []
    val_loss: list[float] = []
    train_acc: list[float] = []
    val_acc: list[float] = []
    val_f1: list[float] = []

    for idx, entry in enumerate(history):
        if not isinstance(entry, Mapping):
            raise ValueError(f"history[{idx}] must be a mapping, got {type(entry).__name__}.")
        missing = [k for k in _REQUIRED_HISTORY_KEYS if k not in entry]
        if missing:
            raise ValueError(f"history[{idx}] is missing required keys: {missing}.")

        epoch_val = entry["epoch"]
        if isinstance(epoch_val, bool) or not isinstance(epoch_val, int):
            raise ValueError(f"history[{idx}]['epoch'] must be an integer, got {epoch_val!r}.")
        epochs.append(int(epoch_val))

        parsed: dict[str, float] = {}
        for key in _REQUIRED_HISTORY_KEYS[1:]:
            val = entry[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"history[{idx}][{key!r}] must be numeric, got {val!r}.")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"history[{idx}][{key!r}] must be finite, got {val!r}.")
            parsed[key] = fval

        train_loss.append(parsed["train_loss"])
        val_loss.append(parsed["val_loss"])
        train_acc.append(parsed["train_accuracy"])
        val_acc.append(parsed["val_accuracy"])
        val_f1.append(parsed["val_macro_f1"])

    fig = Figure(figsize=(12.0, 4.8), dpi=150)
    FigureCanvasAgg(fig)
    ax_loss = fig.add_subplot(1, 2, 1)
    ax_metric = fig.add_subplot(1, 2, 2)

    ax_loss.plot(epochs, train_loss, marker="o", linewidth=1.6, label="train_loss")
    ax_loss.plot(epochs, val_loss, marker="s", linewidth=1.6, label="val_loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-entropy loss")
    ax_loss.set_title("Loss")
    ax_loss.grid(True, alpha=0.3)

    ax_metric.plot(epochs, train_acc, marker="o", linewidth=1.6, label="train_accuracy")
    ax_metric.plot(epochs, val_acc, marker="s", linewidth=1.6, label="val_accuracy")
    ax_metric.plot(epochs, val_f1, marker="^", linewidth=1.6, label="val_macro_f1")
    ax_metric.set_xlabel("Epoch")
    ax_metric.set_ylabel("Score")
    ax_metric.set_ylim(0.0, 1.02)
    ax_metric.set_title("Accuracy & Macro F1")
    ax_metric.grid(True, alpha=0.3)

    if best_epoch is not None:
        ax_loss.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.2, label=f"best (ep {best_epoch})")
        ax_metric.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.2, label=f"best (ep {best_epoch})")

    ax_loss.legend(loc="best", fontsize=8.5)
    ax_metric.legend(loc="best", fontsize=8.5)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer (>= 1), got {value!r}.")
    return int(value)


def _resolve_eval_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cpu")
    if isinstance(device, torch.device):
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device, but CUDA is not available.")
        return device
    if not isinstance(device, str):
        raise ValueError(f"device must be a str, torch.device, or None, got {type(device).__name__}.")
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device='cuda', but CUDA is not available.")
        return torch.device("cuda")
    raise ValueError(f"Unsupported device {device!r}. Expected 'auto', 'cpu', or 'cuda'.")


def to_posix_path_str(path: Path, *, base_dir: Path | None = None) -> str:
    """Format ``path`` as a POSIX string relative to ``base_dir`` (or cwd) when possible.

    Args:
        path: Absolute or relative filesystem path.
        base_dir: Reference base directory; defaults to the current working directory.

    Returns:
        POSIX-formatted path relative to ``base_dir`` if inside it, otherwise absolute POSIX path.
    """
    cwd = (base_dir or Path.cwd()).resolve()
    resolved = path if path.is_absolute() else (cwd / path)
    resolved = resolved.resolve()
    try:
        return resolved.relative_to(cwd).as_posix()
    except ValueError:
        return resolved.as_posix()


def _to_posix_path_str(path: Path, *, base_dir: Path | None = None) -> str:
    return to_posix_path_str(path, base_dir=base_dir)


def _get_git_status_tracked() -> tuple[str, bool | None]:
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
            ["git", "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return commit, bool(dirty_out.strip())
    except (subprocess.SubprocessError, OSError):
        return "unknown", None


def _write_json(path: Path, payload: Any) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def _collect_inference_hardware(
    *,
    device: str,
    torch_num_threads: int | None = None,
    rf_n_jobs: int | None = None,
) -> dict[str, Any]:
    hw: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "device": device,
        "torch_num_threads": torch_num_threads,
    }
    if device == "cuda" and torch.cuda.is_available():
        hw["cuda_device_name"] = torch.cuda.get_device_name(0)
    if rf_n_jobs is not None:
        hw["rf_n_jobs"] = rf_n_jobs
    return hw


def load_checkpoint(
    checkpoint_path: Path,
    *,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Load and validate a self-contained EarthVision checkpoint (``.pt`` or ``.pkl``).

    Security note: ``.pkl`` baseline checkpoints are deserialized with Python ``pickle``;
    only load trusted local checkpoint files. ``.pt`` CNN checkpoints are strictly
    loaded with ``torch.load(..., weights_only=True)``.

    Args:
        checkpoint_path: Path to ``best.pt`` (CNN) or ``model.pkl`` (classical baseline).
        device: Target compute device for ``.pt`` models (``"auto"``, ``"cpu"``, ``"cuda"``,
            ``torch.device``, or ``None`` for CPU).

    Returns:
        Validated dictionary containing the checkpoint metadata and reconstructed model/pipeline
        (plus train-fitted ``BandStandardizer`` and ``device`` for CNN checkpoints).

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        RuntimeError: If CUDA is explicitly requested while unavailable.
        ValueError: If suffix, payload structure, band order, class mapping, or standardizer
            invariants fail validation.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    suffix = ckpt_path.suffix.lower()
    if suffix == ".pt":
        target_device = _resolve_eval_device(device)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping inside {ckpt_path}, got {type(raw).__name__}.")
        if raw.get("model_family") != "cnn":
            raise ValueError(
                f"Expected model_family='cnn' in {ckpt_path}, got {raw.get('model_family')!r}."
            )
        if raw.get("model_type") != "eurosat_cnn":
            raise ValueError(
                f"Expected model_type='eurosat_cnn' in {ckpt_path}, got {raw.get('model_type')!r}."
            )
        required_keys = {
            "model_family",
            "model_type",
            "config",
            "model_kwargs",
            "model_state_dict",
            "bands",
            "class_names",
            "standardizer",
            "epoch",
            "seed",
            "split_csv",
        }
        missing = sorted(required_keys - set(raw.keys()))
        if missing:
            raise ValueError(f"CNN checkpoint {ckpt_path} is missing required keys: {missing}.")
        if not isinstance(raw["model_kwargs"], Mapping):
            raise ValueError(
                f"CNN checkpoint {ckpt_path} 'model_kwargs' must be a mapping, "
                f"got {type(raw['model_kwargs']).__name__}."
            )

        class_names = tuple(str(c) for c in raw["class_names"])
        if class_names != CLASS_NAMES:
            raise ValueError(
                f"Checkpoint class_names {class_names} do not match expected {CLASS_NAMES}."
            )
        bands = tuple(str(b) for b in raw["bands"])
        resolve_band_indices(bands)

        standardizer = BandStandardizer.from_dict(raw["standardizer"])
        if standardizer.bands != bands:
            raise ValueError(
                f"Checkpoint standardizer bands {standardizer.bands} do not match {bands}."
            )

        model_kwargs = dict(raw["model_kwargs"])
        if int(model_kwargs.get("in_channels", -1)) != len(bands):
            raise ValueError(
                f"Checkpoint model in_channels={model_kwargs.get('in_channels')} != len(bands)={len(bands)}."
            )
        if int(model_kwargs.get("num_classes", -1)) != len(class_names):
            raise ValueError(
                f"Checkpoint model num_classes={model_kwargs.get('num_classes')} != {len(class_names)}."
            )

        model = EuroSATCNN(**model_kwargs)
        model.load_state_dict(raw["model_state_dict"])
        model = model.to(target_device)
        model.eval()

        return {
            **dict(raw),
            "checkpoint_path": ckpt_path,
            "bands": bands,
            "class_names": class_names,
            "standardizer": standardizer,
            "model": model,
            "device": target_device,
        }

    if suffix == ".pkl":
        with ckpt_path.open("rb") as f:
            raw = pickle.load(f)
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping inside {ckpt_path}, got {type(raw).__name__}.")
        if raw.get("model_family") != "baseline":
            raise ValueError(
                f"Expected model_family='baseline' in {ckpt_path}, got {raw.get('model_family')!r}."
            )
        required_keys = {
            "model_family",
            "model_type",
            "config",
            "pipeline",
            "bands",
            "feature_names",
            "class_names",
            "seed",
            "split_csv",
        }
        missing = sorted(required_keys - set(raw.keys()))
        if missing:
            raise ValueError(f"Baseline checkpoint {ckpt_path} is missing required keys: {missing}.")

        class_names = tuple(str(c) for c in raw["class_names"])
        if class_names != CLASS_NAMES:
            raise ValueError(
                f"Checkpoint class_names {class_names} do not match expected {CLASS_NAMES}."
            )
        bands = tuple(str(b) for b in raw["bands"])
        resolve_band_indices(bands)
        expected_feat_names = baseline_feature_names(bands)
        actual_feat_names = tuple(str(fn) for fn in raw["feature_names"])
        if actual_feat_names != expected_feat_names:
            raise ValueError(
                f"Checkpoint feature_names do not match expected order for bands {bands}."
            )

        pipeline = raw["pipeline"]
        expected_classes = np.arange(len(class_names), dtype=np.int64)
        if not hasattr(pipeline, "classes_") or not np.array_equal(pipeline.classes_, expected_classes):
            raise ValueError(
                f"Baseline pipeline classes_ do not match expected {expected_classes.tolist()}."
            )

        return {
            **dict(raw),
            "checkpoint_path": ckpt_path,
            "bands": bands,
            "feature_names": actual_feat_names,
            "class_names": class_names,
        }

    raise ValueError(
        f"Unsupported checkpoint suffix {ckpt_path.suffix!r} for {ckpt_path}. Expected '.pt' or '.pkl'."
    )


def extract_top_confusions(
    cm: np.ndarray | Sequence[Sequence[int]],
    class_names: Sequence[str] = CLASS_NAMES,
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Extract the largest off-diagonal confusion pairs from a confusion matrix.

    Args:
        cm: Square confusion matrix of shape ``(K, K)`` (rows = true, cols = predicted).
        class_names: Ordered class names of length ``K >= 2``.
        top_k: Maximum number of nonzero off-diagonal pairs to return (``>= 1``).

    Returns:
        List of dicts ``{"true_label", "pred_label", "count", "row_pct"}`` sorted by
        descending ``count`` (ties broken deterministically by class names).

    Raises:
        ValueError: If ``cm`` or ``class_names`` is invalid, or ``top_k < 1``.
    """
    _validate_positive_int(top_k, "top_k")
    names = _validate_class_names(class_names)
    num_classes = len(names)
    cm_arr = np.asarray(cm, dtype=np.float64)
    if cm_arr.ndim != 2 or cm_arr.shape != (num_classes, num_classes):
        raise ValueError(
            f"Confusion matrix must have shape ({num_classes}, {num_classes}), got {cm_arr.shape}."
        )
    if not np.all(np.isfinite(cm_arr)) or np.any(cm_arr < 0):
        raise ValueError("Confusion matrix values must be finite and non-negative.")

    row_sums = cm_arr.sum(axis=1)
    pairs: list[dict[str, Any]] = []
    for i in range(num_classes):
        row_total = float(row_sums[i])
        for j in range(num_classes):
            if i == j:
                continue
            count = int(round(float(cm_arr[i, j])))
            if count <= 0:
                continue
            row_pct = (count / row_total * 100.0) if row_total > 0.0 else 0.0
            pairs.append(
                {
                    "true_label": names[i],
                    "pred_label": names[j],
                    "count": count,
                    "row_pct": round(row_pct, 4),
                }
            )

    pairs.sort(key=lambda item: (-item["count"], item["true_label"], item["pred_label"]))
    return pairs[:top_k]


def load_predictions_csv(
    predictions_csv: Path,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
) -> list[dict[str, Any]]:
    """Load and strictly validate all sample rows from a ``<split>_predictions.csv`` file.

    Args:
        predictions_csv: Path to a predictions CSV produced by ``save_predictions_csv``.
        class_names: Ordered class names of length ``K >= 2`` matching label indices ``0..K-1``.

    Returns:
        List of dictionaries (one per sample) containing ``sample_id``, ``rel_path``,
        ``true_label``, ``true_idx``, ``pred_label``, ``pred_idx``, ``pred_confidence``,
        ``true_prob``, and ``probabilities`` (mapping each class name to its float probability).

    Raises:
        FileNotFoundError: If ``predictions_csv`` does not exist.
        ValueError: If the CSV is empty, missing required/probability columns, contains
            duplicate ``sample_id`` values, has mismatched label/index pairs, or contains
            non-finite/negative probabilities.
    """
    names = _validate_class_names(class_names)
    num_classes = len(names)
    csv_path = Path(predictions_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Predictions CSV not found: {csv_path}")

    prob_cols = [f"prob_{c}" for c in names]
    required_cols = {
        "sample_id",
        "rel_path",
        "true_label",
        "true_idx",
        "pred_label",
        "pred_idx",
        *prob_cols,
    }
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or ())
        missing = sorted(required_cols - fieldnames)
        if missing:
            raise ValueError(f"Predictions CSV {csv_path} is missing columns: {missing}.")

        for row_num, row in enumerate(reader, start=2):
            sample_id = str(row["sample_id"])
            if not sample_id:
                raise ValueError(f"Empty sample_id in {csv_path} at line {row_num}.")
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample_id {sample_id!r} in {csv_path}.")
            seen_ids.add(sample_id)

            true_idx = int(row["true_idx"])
            pred_idx = int(row["pred_idx"])
            if not (0 <= true_idx < num_classes) or not (0 <= pred_idx < num_classes):
                raise ValueError(
                    f"Label index out of range 0..{num_classes - 1} in {csv_path} "
                    f"for {sample_id!r}: true_idx={true_idx}, pred_idx={pred_idx}."
                )
            true_label = str(row["true_label"])
            pred_label = str(row["pred_label"])
            if names[true_idx] != true_label:
                raise ValueError(
                    f"true_label/true_idx mismatch in {csv_path} for {sample_id!r}: "
                    f"got ({true_idx}, {true_label!r}), expected {names[true_idx]!r}."
                )
            if names[pred_idx] != pred_label:
                raise ValueError(
                    f"pred_label/pred_idx mismatch in {csv_path} for {sample_id!r}: "
                    f"got ({pred_idx}, {pred_label!r}), expected {names[pred_idx]!r}."
                )

            probabilities: dict[str, float] = {}
            for cls_name, col in zip(names, prob_cols):
                prob = float(row[col])
                if not math.isfinite(prob) or prob < 0.0:
                    raise ValueError(
                        f"Invalid probability {col}={row[col]!r} in {csv_path} for {sample_id!r}."
                    )
                probabilities[cls_name] = prob

            records.append(
                {
                    "sample_id": sample_id,
                    "rel_path": str(row["rel_path"]),
                    "true_label": true_label,
                    "true_idx": true_idx,
                    "pred_label": pred_label,
                    "pred_idx": pred_idx,
                    "pred_confidence": probabilities[pred_label],
                    "true_prob": probabilities[true_label],
                    "probabilities": probabilities,
                }
            )

    if not records:
        raise ValueError(f"Predictions CSV {csv_path} contains no sample rows.")
    return records


def load_misclassified_samples(
    predictions_csv: Path,
    *,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Load misclassified samples from a predictions CSV, sorted by descending confidence.

    Args:
        predictions_csv: Path to a ``<split>_predictions.csv`` file produced by
            ``save_predictions_csv``.
        top_k: Optional maximum number of highest-confidence misclassifications to return.

    Returns:
        List of dictionaries sorted by descending ``pred_confidence`` (ties broken by
        ``sample_id``), each containing ``sample_id``, ``rel_path``, ``true_label``,
        ``true_idx``, ``pred_label``, ``pred_idx``, ``pred_confidence``, and ``true_prob``.

    Raises:
        FileNotFoundError: If ``predictions_csv`` does not exist.
        ValueError: If ``top_k < 1``, required columns are missing, or probabilities are malformed.
    """
    if top_k is not None:
        _validate_positive_int(top_k, "top_k")
    csv_path = Path(predictions_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Predictions CSV not found: {csv_path}")

    required_cols = {"sample_id", "rel_path", "true_label", "true_idx", "pred_label", "pred_idx"}
    errors: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or ())
        missing = sorted(required_cols - fieldnames)
        if missing:
            raise ValueError(f"Predictions CSV {csv_path} is missing columns: {missing}.")

        for row in reader:
            true_idx = int(row["true_idx"])
            pred_idx = int(row["pred_idx"])
            if true_idx == pred_idx:
                continue
            true_label = row["true_label"]
            pred_label = row["pred_label"]
            pred_prob_col = f"prob_{pred_label}"
            true_prob_col = f"prob_{true_label}"
            if pred_prob_col not in row or true_prob_col not in row:
                raise ValueError(
                    f"Predictions CSV {csv_path} is missing probability columns "
                    f"({pred_prob_col!r}, {true_prob_col!r})."
                )
            pred_conf = float(row[pred_prob_col])
            true_prob = float(row[true_prob_col])
            if not math.isfinite(pred_conf) or not math.isfinite(true_prob):
                raise ValueError(f"Non-finite probabilities found in {csv_path} for {row['sample_id']!r}.")
            errors.append(
                {
                    "sample_id": row["sample_id"],
                    "rel_path": row["rel_path"],
                    "true_label": true_label,
                    "true_idx": true_idx,
                    "pred_label": pred_label,
                    "pred_idx": pred_idx,
                    "pred_confidence": pred_conf,
                    "true_prob": true_prob,
                }
            )

    errors.sort(key=lambda item: (-item["pred_confidence"], item["sample_id"]))
    if top_k is not None:
        return errors[:top_k]
    return errors


def save_error_gallery_plot(
    misclassified: Sequence[Mapping[str, Any]],
    data_root: Path,
    path: Path,
    *,
    title: str,
    max_samples: int = 12,
    display_scale_dn: float = 2750.0,
) -> bool:
    """Render a headless grid of true-color RGB thumbnails for misclassified Sentinel-2 patches.

    Args:
        misclassified: Sequence of misclassification mappings (must include ``rel_path``,
            ``sample_id``, ``true_label``, ``pred_label``, and optional ``pred_confidence``).
        data_root: Root directory containing the 13-band EuroSAT GeoTIFF patches.
        path: Output PNG path (parent directories created if absent).
        title: Figure title.
        max_samples: Maximum number of error patches to display (``>= 1``).
        display_scale_dn: Shared linear reflectance DN divisor for RGB visualization.

    Returns:
        ``True`` if the gallery PNG was written, or ``False`` (with a warning log) when
        ``misclassified`` is empty.

    Raises:
        FileNotFoundError: If ``data_root`` or a referenced GeoTIFF does not exist.
        ValueError: If parameters are invalid or GeoTIFF validation fails.
        OSError: If the PNG file cannot be saved.
    """
    _validate_positive_int(max_samples, "max_samples")
    if isinstance(display_scale_dn, bool) or not isinstance(display_scale_dn, (int, float)):
        raise ValueError(f"display_scale_dn must be numeric, got {display_scale_dn!r}.")
    scale_dn = float(display_scale_dn)
    if not math.isfinite(scale_dn) or scale_dn <= 0.0:
        raise ValueError(f"display_scale_dn must be finite and > 0, got {display_scale_dn!r}.")

    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {root}")

    if not misclassified:
        logger.warning("No misclassified samples found; skipping error gallery plot at %s", path)
        return False

    samples = list(misclassified)[:max_samples]
    num_tiles = len(samples)
    ncols = min(4, num_tiles)
    nrows = math.ceil(num_tiles / ncols)

    fig = Figure(figsize=(4.0 * ncols, 4.1 * nrows + 1.4), dpi=150)
    FigureCanvasAgg(fig)

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for idx in range(nrows * ncols):
            ax = fig.add_subplot(nrows, ncols, idx + 1)
            if idx >= num_tiles:
                ax.axis("off")
                continue
            item = samples[idx]
            rgb = read_band_composite(
                root / str(item["rel_path"]),
                RGB_BANDS,
                scale_dn=scale_dn,
            )
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])

            conf = item.get("pred_confidence")
            conf_str = f" (p={float(conf):.2f})" if conf is not None else ""
            ax.set_title(
                f"{item['sample_id']}\nTrue: {item['true_label']}\nPred: {item['pred_label']}{conf_str}",
                fontsize=8.0,
                pad=6,
            )

    fig.suptitle(
        f"{title}\nTrue-color RGB (B04/B03/B02, linear 0\u2013{scale_dn:g} DN)",
        fontsize=11.5,
    )
    fig.text(
        0.5,
        0.01,
        COPERNICUS_ATTRIBUTION,
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.035, 0.99, 0.90), h_pad=2.8, w_pad=1.6)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return True


def _validate_benchmark_args(
    patch_size: int,
    batch_sizes: Sequence[int],
    warmup_iters: int,
    timed_iters: int,
    seed: int,
) -> list[int]:
    _validate_positive_int(patch_size, "patch_size")
    _validate_positive_int(timed_iters, "timed_iters")
    if isinstance(warmup_iters, bool) or not isinstance(warmup_iters, int) or warmup_iters < 0:
        raise ValueError(f"warmup_iters must be an integer >= 0, got {warmup_iters!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")
    if isinstance(batch_sizes, (str, bytes)) or not batch_sizes:
        raise ValueError("batch_sizes must be a non-empty sequence of positive integers.")
    return [_validate_positive_int(b, "batch_size") for b in batch_sizes]


def benchmark_cnn_inference(
    model: nn.Module,
    in_channels: int,
    *,
    patch_size: int = 64,
    batch_sizes: Sequence[int] = (1, 64),
    device: torch.device | str = "cpu",
    warmup_iters: int = 10,
    timed_iters: int = 50,
    seed: int = 0,
) -> dict[str, Any]:
    """Benchmark pure forward-pass inference latency for a PyTorch CNN on synthetic tensors.

    Args:
        model: Initialized PyTorch CNN module taking ``(B, in_channels, H, W)`` float32 tensors.
        in_channels: Number of input spectral bands (``>= 1``).
        patch_size: Spatial height/width of square patches in pixels (``>= 1``).
        batch_sizes: Non-empty sequence of positive batch sizes to benchmark.
        device: Target PyTorch device (``"auto"``, ``"cpu"``, ``"cuda"``, or ``torch.device``).
        warmup_iters: Un-timed warmup forward passes per batch size (``>= 0``).
        timed_iters: Timed forward passes per batch size (``>= 1``).
        seed: Local random seed for deterministic synthetic input generation.

    Returns:
        Dictionary containing ``scope``, ``excludes``, ``timing_method``, ``hardware``,
        and per-batch-size latency/throughput measurements.

    Raises:
        RuntimeError: If CUDA is explicitly requested while unavailable.
        ValueError: If any argument is invalid.
    """
    _validate_positive_int(in_channels, "in_channels")
    validated_batches = _validate_benchmark_args(
        patch_size, batch_sizes, warmup_iters, timed_iters, seed
    )

    dev = _resolve_eval_device(device)
    model = model.to(dev)
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    batch_results: dict[str, dict[str, Any]] = {}
    with torch.inference_mode():
        for bs in validated_batches:
            x = torch.randn(
                (bs, in_channels, patch_size, patch_size),
                generator=gen,
                dtype=torch.float32,
            ).to(dev)
            for _ in range(warmup_iters):
                _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()

            timings_ms: list[float] = []
            for _ in range(timed_iters):
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(x)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                timings_ms.append((t1 - t0) * 1000.0)

            arr_ms = np.asarray(timings_ms, dtype=np.float64)
            mean_ms = float(arr_ms.mean())
            std_ms = float(arr_ms.std(ddof=1)) if timed_iters >= 2 else 0.0
            median_ms = float(np.median(arr_ms))
            batch_results[f"batch_{bs}"] = {
                "batch_size": bs,
                "input_shape": [bs, in_channels, patch_size, patch_size],
                "warmup_iters": warmup_iters,
                "timed_iters": timed_iters,
                "mean_ms_per_batch": round(mean_ms, 4),
                "std_ms_per_batch": round(std_ms, 4),
                "median_ms_per_batch": round(median_ms, 4),
                "mean_ms_per_patch": round(mean_ms / bs, 4),
                "median_ms_per_patch": round(median_ms / bs, 4),
                "patches_per_sec": round((bs * 1000.0) / mean_ms, 2) if mean_ms > 0.0 else None,
            }

    timing_method = (
        "time.perf_counter with torch.inference_mode and torch.cuda.synchronize"
        if dev.type == "cuda"
        else "time.perf_counter with torch.inference_mode on CPU"
    )
    return {
        "scope": "model_forward_only",
        "excludes": ["geotiff_io", "band_standardization"],
        "timing_method": timing_method,
        "hardware": _collect_inference_hardware(
            device=dev.type,
            torch_num_threads=torch.get_num_threads(),
        ),
        "batches": batch_results,
    }


def benchmark_baseline_inference(
    pipeline: Any,
    num_bands: int,
    *,
    patch_size: int = 64,
    batch_sizes: Sequence[int] = (1, 64),
    warmup_iters: int = 5,
    timed_iters: int = 30,
    seed: int = 0,
    sample_patches: np.ndarray | None = None,
) -> dict[str, Any]:
    """Benchmark in-memory feature extraction plus scikit-learn inference latency for baselines.

    Args:
        pipeline: Fitted scikit-learn ``Pipeline`` supporting ``predict_proba``.
        num_bands: Number of input spectral bands (``>= 1``).
        patch_size: Patch spatial height/width when generating synthetic DN patches (``>= 1``).
        batch_sizes: Non-empty sequence of positive batch sizes to benchmark.
        warmup_iters: Un-timed warmup iterations per batch size (``>= 0``).
        timed_iters: Timed iterations per batch size (``>= 1``).
        seed: Local NumPy RNG seed when ``sample_patches`` is not provided.
        sample_patches: Optional in-memory numeric patch array of shape ``(N, num_bands, H, W)``
            used as realistic Sentinel-2 DN inputs instead of synthetic arrays.

    Returns:
        Dictionary containing ``scope``, ``excludes``, ``input_source``, ``timing_method``,
        ``hardware``, and per-batch-size feature extraction + ``predict_proba`` latencies.

    Raises:
        ValueError: If arguments or ``sample_patches`` dimensions are invalid.
    """
    _validate_positive_int(num_bands, "num_bands")
    validated_batches = _validate_benchmark_args(
        patch_size, batch_sizes, warmup_iters, timed_iters, seed
    )

    max_bs = max(validated_batches)
    if sample_patches is not None:
        pool = np.asarray(sample_patches)
        if pool.ndim != 4 or pool.shape[0] < 1 or pool.shape[1] != num_bands:
            raise ValueError(
                f"sample_patches must have shape (N >= 1, {num_bands}, H, W), got {pool.shape}."
            )
        input_source = "real_split_patches"
    else:
        rng = np.random.default_rng(seed)
        pool = rng.integers(200, 3500, size=(max_bs, num_bands, patch_size, patch_size), dtype=np.uint16)
        input_source = "synthetic_uint16_dn"

    clf_step = pipeline.named_steps.get("clf") if hasattr(pipeline, "named_steps") else None
    rf_n_jobs = getattr(clf_step, "n_jobs", None)

    batch_results: dict[str, dict[str, Any]] = {}
    for bs in validated_batches:
        if pool.shape[0] >= bs:
            batch_arr = pool[:bs]
        else:
            reps = math.ceil(bs / pool.shape[0])
            batch_arr = np.tile(pool, (reps, 1, 1, 1))[:bs]

        for _ in range(warmup_iters):
            feats = np.vstack([extract_patch_band_stats(batch_arr[i]) for i in range(bs)])
            _ = pipeline.predict_proba(feats)

        extract_ms_list: list[float] = []
        predict_ms_list: list[float] = []
        total_ms_list: list[float] = []
        for _ in range(timed_iters):
            t0 = time.perf_counter()
            feats = np.vstack([extract_patch_band_stats(batch_arr[i]) for i in range(bs)])
            t1 = time.perf_counter()
            _ = pipeline.predict_proba(feats)
            t2 = time.perf_counter()
            extract_ms_list.append((t1 - t0) * 1000.0)
            predict_ms_list.append((t2 - t1) * 1000.0)
            total_ms_list.append((t2 - t0) * 1000.0)

        ext_arr = np.asarray(extract_ms_list, dtype=np.float64)
        pred_arr = np.asarray(predict_ms_list, dtype=np.float64)
        tot_arr = np.asarray(total_ms_list, dtype=np.float64)
        tot_mean = float(tot_arr.mean())
        tot_std = float(tot_arr.std(ddof=1)) if timed_iters >= 2 else 0.0
        tot_median = float(np.median(tot_arr))
        batch_results[f"batch_{bs}"] = {
            "batch_size": bs,
            "input_shape": list(batch_arr.shape),
            "warmup_iters": warmup_iters,
            "timed_iters": timed_iters,
            "feature_extract_mean_ms": round(float(ext_arr.mean()), 4),
            "predict_proba_mean_ms": round(float(pred_arr.mean()), 4),
            "total_mean_ms_per_batch": round(tot_mean, 4),
            "total_std_ms_per_batch": round(tot_std, 4),
            "total_median_ms_per_batch": round(tot_median, 4),
            "mean_ms_per_patch": round(tot_mean / bs, 4),
            "median_ms_per_patch": round(tot_median / bs, 4),
            "patches_per_sec": round((bs * 1000.0) / tot_mean, 2) if tot_mean > 0.0 else None,
        }

    return {
        "scope": "feature_extract_plus_predict_proba",
        "excludes": ["geotiff_io"],
        "input_source": input_source,
        "timing_method": "time.perf_counter over per-patch extract_patch_band_stats + sklearn predict_proba on CPU",
        "hardware": _collect_inference_hardware(device="cpu", rf_n_jobs=rf_n_jobs),
        "batches": batch_results,
    }


def _evaluate_cnn_checkpoint(
    ckpt: Mapping[str, Any],
    records: Sequence[SampleRecord],
    data_root: Path,
    *,
    batch_size: int,
    max_workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    dataset = EuroSATDataset(
        records=records,
        data_root=data_root,
        bands=ckpt["bands"],
        standardizer=ckpt["standardizer"],
        transform=None,
        preload=(max_workers > 1),
        preload_workers=max_workers,
    )
    loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        persistent_workers=False,
    )
    model: EuroSATCNN = ckpt["model"]
    dev: torch.device = ckpt["device"]
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []
    prob_parts: list[np.ndarray] = []

    model.eval()
    with torch.inference_mode():
        for x_batch, y_batch in loader:
            x_dev = x_batch.to(dev)
            y_dev = y_batch.to(device=dev, dtype=torch.long)
            logits = model(x_dev)
            loss = criterion(logits, y_dev)
            batch_n = int(y_dev.shape[0])
            total_loss += float(loss.item()) * batch_n
            total_samples += batch_n

            y_true_parts.append(y_dev.cpu().numpy().astype(np.int64, copy=False))
            y_pred_parts.append(logits.argmax(dim=1).cpu().numpy().astype(np.int64, copy=False))
            prob_parts.append(torch.softmax(logits, dim=1).cpu().numpy().astype(np.float64, copy=False))

    return (
        np.concatenate(y_true_parts),
        np.concatenate(y_pred_parts),
        np.concatenate(prob_parts, axis=0),
        total_loss / total_samples,
    )


def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    split: Literal["val", "test"] = "val",
    allow_test: bool = False,
    output_dir: Path | None = None,
    data_root: Path | None = None,
    batch_size: int | None = None,
    device: str = "auto",
    max_workers: int | None = None,
    benchmark_inference: bool = False,
    save_error_gallery: bool = False,
    overwrite: bool = False,
    command: str | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen checkpoint on ``val`` or held-out ``test`` (requires ``allow_test=True``).

    Args:
        checkpoint_path: Path to ``best.pt`` or ``model.pkl``.
        split: Target split to evaluate (``"val"`` or ``"test"``).
        allow_test: Must be ``True`` when ``split == "test"``; guards against accidental test leakage.
        output_dir: Output directory for metrics/predictions/plots (defaults to
            ``<config.output_root>/<checkpoint_path.parent.name>``).
        data_root: Optional dataset root override (e.g. for Docker/moved datasets).
        batch_size: Optional DataLoader batch size override for CNN evaluation.
        device: Device preference for CNN evaluation (``"auto"``, ``"cpu"``, or ``"cuda"``).
        max_workers: Optional worker thread count override for dataset loading/feature extraction.
        benchmark_inference: If ``True``, runs pure-compute latency benchmarking at batch sizes 1 and 64.
        save_error_gallery: If ``True``, writes ``error_gallery_<split>.png`` for top misclassifications.
        overwrite: If ``False``, raises ``FileExistsError`` if any target output file already exists.
        command: Optional CLI command string recorded in ``<split>_metrics.json``.

    Returns:
        Summary dictionary with ``run_id``, ``split``, ``output_dir``, ``metrics_path``,
        ``predictions_path``, ``confusion_matrix_path``, ``error_gallery_path``, and ``metrics``.

    Raises:
        FileExistsError: If any target output path already exists and ``overwrite=False``.
        FileNotFoundError: If checkpoint, split CSV, or dataset root does not exist.
        ValueError: If split/allow_test/checkpoint invariants or arguments fail validation.
    """
    if split not in _VALID_EVAL_SPLITS:
        raise ValueError(f"Unsupported split {split!r}. Expected one of {_VALID_EVAL_SPLITS}.")
    if split == "test" and not allow_test:
        raise ValueError(
            "Held-out test evaluation requires explicit allow_test=True (--allow-test)."
        )
    if batch_size is not None:
        _validate_positive_int(batch_size, "batch_size")
    if max_workers is not None:
        _validate_positive_int(max_workers, "max_workers")

    ckpt_path = Path(checkpoint_path)
    ckpt = load_checkpoint(ckpt_path, device=device)
    cfg = ckpt.get("config")
    if not isinstance(cfg, Mapping):
        raise ValueError(f"Checkpoint {ckpt_path} is missing a valid 'config' dictionary.")
    for req_cfg_key in ("output_root", "data_root", "require_disjoint_groups", "io"):
        if req_cfg_key not in cfg:
            raise ValueError(f"Checkpoint {ckpt_path} config is missing required key {req_cfg_key!r}.")
    if not isinstance(cfg["io"], Mapping) or "max_workers" not in cfg["io"]:
        raise ValueError(f"Checkpoint {ckpt_path} config['io'] must contain 'max_workers'.")

    model_family = str(ckpt["model_family"])
    if model_family == "cnn":
        if not isinstance(cfg.get("training"), Mapping) or "batch_size" not in cfg["training"]:
            raise ValueError(
                f"CNN checkpoint {ckpt_path} config['training'] must contain 'batch_size'."
            )

    run_id = ckpt_path.parent.name
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(str(cfg["output_root"])) / run_id
    )
    resolved_data_root = (
        Path(data_root) if data_root is not None else Path(str(cfg["data_root"]))
    )
    resolved_split_csv = Path(str(ckpt["split_csv"]))
    require_disjoint = bool(cfg["require_disjoint_groups"])
    workers = max_workers if max_workers is not None else int(cfg["io"]["max_workers"])

    metrics_path = out_dir / f"{split}_metrics.json"
    preds_path = out_dir / f"{split}_predictions.csv"
    cm_path = out_dir / f"confusion_matrix_{split}.png"
    gallery_path = out_dir / f"error_gallery_{split}.png"

    target_paths = [metrics_path, preds_path, cm_path]
    if save_error_gallery:
        target_paths.append(gallery_path)
    if not overwrite:
        existing = [p for p in target_paths if p.exists()]
        if existing:
            raise FileExistsError(
                f"Evaluation output path(s) already exist: {[str(p) for p in existing]}. "
                f"Pass --overwrite to replace."
            )

    records = load_split_records(
        resolved_split_csv,
        split,
        allow_test=allow_test,
        require_disjoint_groups=require_disjoint,
    )

    t0 = time.perf_counter()
    cnn_loss: float | None = None
    if model_family == "cnn":
        eval_batch_size = (
            batch_size if batch_size is not None else int(cfg["training"]["batch_size"])
        )
        y_true, y_pred, probs, cnn_loss = _evaluate_cnn_checkpoint(
            ckpt,
            records,
            resolved_data_root,
            batch_size=eval_batch_size,
            max_workers=workers,
        )
    else:
        x_eval, y_true = extract_dataset_features(
            records,
            resolved_data_root,
            ckpt["bands"],
            extract_patch_band_stats,
            max_workers=workers,
        )
        pipeline = ckpt["pipeline"]
        y_pred = np.asarray(pipeline.predict(x_eval), dtype=np.int64)
        probs = np.asarray(pipeline.predict_proba(x_eval), dtype=np.float64)

    eval_wall_time_s = time.perf_counter() - t0

    inference_benchmark: dict[str, Any] | None = None
    if benchmark_inference:
        if model_family == "cnn":
            inference_benchmark = benchmark_cnn_inference(
                ckpt["model"],
                len(ckpt["bands"]),
                device=ckpt["device"],
            )
        else:
            indices = resolve_band_indices(ckpt["bands"])
            rasterio_indices = tuple(i + 1 for i in indices)
            sample_count = min(64, len(records))
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
                sample_patches = np.stack(
                    [
                        read_patch_bands(resolved_data_root / records[i].rel_path, rasterio_indices)
                        for i in range(sample_count)
                    ],
                    axis=0,
                )
            inference_benchmark = benchmark_baseline_inference(
                ckpt["pipeline"],
                len(ckpt["bands"]),
                sample_patches=sample_patches,
            )

    metrics_body = compute_classification_metrics(y_true, y_pred, class_names=ckpt["class_names"])
    top_confusions = extract_top_confusions(
        metrics_body["confusion_matrix"],
        ckpt["class_names"],
        top_k=10,
    )
    eval_git_commit, eval_git_dirty = _get_git_status_tracked()
    eval_device = ckpt["device"].type if model_family == "cnn" else "cpu"

    metrics_payload: dict[str, Any] = {
        "run_id": run_id,
        "split": split,
        "split_csv": _to_posix_path_str(resolved_split_csv),
        "require_disjoint_groups": require_disjoint,
        "model_family": model_family,
        "model_type": str(ckpt["model_type"]),
        "bands": list(ckpt["bands"]),
        "seed": int(ckpt["seed"]),
        "device": eval_device,
        "torch_num_threads": torch.get_num_threads(),
        "checkpoint_path": _to_posix_path_str(ckpt_path),
        "checkpoint_git_commit": ckpt.get("git_commit"),
        "eval_git_commit": eval_git_commit,
        "eval_git_dirty": eval_git_dirty,
        "eval_timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "command": command,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "library_versions": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "scikit_learn": sklearn.__version__,
            "rasterio": rasterio.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "eval_wall_time_s": round(eval_wall_time_s, 4),
    }
    if model_family == "cnn":
        metrics_payload["checkpoint_epoch"] = int(ckpt["epoch"])
        metrics_payload["loss"] = float(cnn_loss)  # type: ignore[arg-type]
    metrics_payload.update(metrics_body)
    metrics_payload["top_confusions"] = top_confusions
    if inference_benchmark is not None:
        metrics_payload["inference_benchmark"] = inference_benchmark

    out_dir.mkdir(parents=True, exist_ok=True)
    save_predictions_csv(
        preds_path,
        records,
        y_pred,
        probs,
        class_names=ckpt["class_names"],
    )
    save_confusion_matrix_plot(
        metrics_body["confusion_matrix"],
        ckpt["class_names"],
        cm_path,
        title=(
            f"{run_id} ({split}) | acc={metrics_body['accuracy']:.4f}, "
            f"macro_f1={metrics_body['macro_f1']:.4f}"
        ),
    )

    written_gallery: Path | None = None
    if save_error_gallery:
        errors = load_misclassified_samples(preds_path)
        wrote = save_error_gallery_plot(
            errors,
            resolved_data_root,
            gallery_path,
            title=f"{run_id} ({split}): Top Misclassifications",
        )
        if wrote:
            written_gallery = gallery_path

    _write_json(metrics_path, metrics_payload)

    logger.info(
        "Evaluated %s on %s (N=%d): acc=%.4f, macro_f1=%.4f (%.2fs)",
        run_id,
        split,
        metrics_body["num_samples"],
        metrics_body["accuracy"],
        metrics_body["macro_f1"],
        eval_wall_time_s,
    )
    return {
        "run_id": run_id,
        "split": split,
        "output_dir": out_dir,
        "metrics_path": metrics_path,
        "predictions_path": preds_path,
        "confusion_matrix_path": cm_path,
        "error_gallery_path": written_gallery,
        "metrics": metrics_payload,
    }


def _aggregate_stat(values: Sequence[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    return {
        "n": n,
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if n >= 2 else None,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _load_run_metrics_for_summary(
    run_dir: Path,
    split: Literal["val", "test"],
) -> dict[str, Any]:
    target_path = run_dir / f"{split}_metrics.json"
    if not target_path.is_file() and split == "val":
        fallback_path = run_dir / "metrics.json"
        if fallback_path.is_file():
            target_path = fallback_path
    if not target_path.is_file():
        raise FileNotFoundError(f"Metrics file not found in {run_dir} for split={split!r}.")

    data = json.loads(target_path.read_text(encoding="utf-8"))
    if data.get("split") != split:
        raise ValueError(
            f"Expected split={split!r} in {target_path}, found {data.get('split')!r}."
        )

    # Backfill bands/split_csv/seed from resolved_config.json for val metrics.json from train.py.
    if not all(k in data for k in ("bands", "split_csv", "seed")):
        resolved_path = run_dir / "resolved_config.json"
        if not resolved_path.is_file():
            raise ValueError(
                f"{target_path} lacks provenance keys ('bands', 'split_csv', 'seed') and "
                f"{resolved_path} does not exist."
            )
        resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
        cfg = resolved["config"]
        data = {
            **data,
            "bands": list(data.get("bands", cfg["bands"])),
            "split_csv": str(data.get("split_csv", cfg["split_csv"])),
            "seed": int(data.get("seed", cfg["seed"])),
        }

    return data


def aggregate_evaluation_summary(
    run_dirs: Sequence[Path],
    *,
    split: Literal["val", "test"] = "test",
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate evaluation metrics across runs using structural metadata grouping.

    Groups runs by ``(model_family, model_type, tuple(bands), split_csv)`` and computes
    multi-seed ``mean``, sample ``std`` (``ddof=1`` when ``n >= 2``), ``min``, and ``max``,
    plus paired multispectral-minus-RGB comparisons sharing ``(model_family, model_type, split_csv)``.

    Args:
        run_dirs: Non-empty sequence of run artifact directories under ``results/runs/``.
        split: Split name to aggregate (``"val"`` or ``"test"``).
        output_path: Optional JSON output path (UTF-8 LF).

    Returns:
        Summary dictionary containing ``split``, ``num_runs``, ``groups``, and ``comparisons``.

    Raises:
        FileNotFoundError: If any run directory or target metrics JSON is missing.
        ValueError: If ``run_dirs`` is empty, ``split`` is invalid, splits mismatch, or duplicate
            seeds exist within the same structural group.
    """
    if split not in _VALID_EVAL_SPLITS:
        raise ValueError(f"Unsupported split {split!r}. Expected one of {_VALID_EVAL_SPLITS}.")
    if isinstance(run_dirs, (str, bytes)) or not run_dirs:
        raise ValueError("run_dirs must be a non-empty sequence of directory paths.")

    loaded_runs: list[dict[str, Any]] = []
    for raw_dir in run_dirs:
        run_dir = Path(raw_dir)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        loaded_runs.append(_load_run_metrics_for_summary(run_dir, split))

    grouped: dict[tuple[str, str, tuple[str, ...], str], list[dict[str, Any]]] = {}
    for run in loaded_runs:
        key = (
            str(run["model_family"]),
            str(run["model_type"]),
            tuple(str(b) for b in run["bands"]),
            str(run["split_csv"]),
        )
        grouped.setdefault(key, []).append(run)

    groups_out: list[dict[str, Any]] = []
    group_lookup: dict[tuple[str, str, tuple[str, ...], str], dict[str, Any]] = {}
    for key in sorted(grouped.keys()):
        model_family, model_type, bands, split_csv = key
        items = sorted(grouped[key], key=lambda item: int(item["seed"]))
        seeds = [int(item["seed"]) for item in items]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate seed(s) {seeds} found in group {key}.")

        class_names = list(items[0]["class_names"])
        per_class_f1: dict[str, dict[str, float | int | None]] = {}
        for cls_name in class_names:
            per_class_f1[cls_name] = _aggregate_stat(
                [float(item["per_class"][cls_name]["f1"]) for item in items]
            )

        metrics_summary: dict[str, Any] = {
            "accuracy": _aggregate_stat([float(item["accuracy"]) for item in items]),
            "macro_f1": _aggregate_stat([float(item["macro_f1"]) for item in items]),
            "weighted_f1": _aggregate_stat([float(item["weighted_f1"]) for item in items]),
        }
        if all("loss" in item and item["loss"] is not None for item in items):
            metrics_summary["loss"] = _aggregate_stat([float(item["loss"]) for item in items])

        band_tag = "rgb" if bands == RGB_BANDS else ("ms" if bands == ALL_BANDS else f"{len(bands)}b")
        group_entry: dict[str, Any] = {
            "group_id": f"{model_family}_{model_type}_{band_tag}_{Path(split_csv).stem}",
            "model_family": model_family,
            "model_type": model_type,
            "bands": list(bands),
            "band_set": band_tag,
            "split_csv": split_csv,
            "num_samples": int(items[0]["num_samples"]),
            "seeds": seeds,
            "run_ids": [str(item["run_id"]) for item in items],
            "metrics": metrics_summary,
            "per_class_f1": per_class_f1,
        }
        groups_out.append(group_entry)
        group_lookup[key] = group_entry

    comparisons_out: list[dict[str, Any]] = []
    arm_keys = sorted({(k[0], k[1], k[3]) for k in group_lookup})
    for model_family, model_type, split_csv in arm_keys:
        rgb_key = (model_family, model_type, RGB_BANDS, split_csv)
        ms_key = (model_family, model_type, ALL_BANDS, split_csv)
        if rgb_key in group_lookup and ms_key in group_lookup:
            rgb_grp = group_lookup[rgb_key]
            ms_grp = group_lookup[ms_key]
            acc_delta = float(ms_grp["metrics"]["accuracy"]["mean"]) - float(
                rgb_grp["metrics"]["accuracy"]["mean"]
            )
            f1_delta = float(ms_grp["metrics"]["macro_f1"]["mean"]) - float(
                rgb_grp["metrics"]["macro_f1"]["mean"]
            )
            per_class_delta = {
                cls_name: float(ms_grp["per_class_f1"][cls_name]["mean"])
                - float(rgb_grp["per_class_f1"][cls_name]["mean"])
                for cls_name in rgb_grp["per_class_f1"]
            }
            comp: dict[str, Any] = {
                "model_family": model_family,
                "model_type": model_type,
                "split_csv": split_csv,
                "rgb_group_id": rgb_grp["group_id"],
                "ms_group_id": ms_grp["group_id"],
                "accuracy_delta_ms_minus_rgb": acc_delta,
                "macro_f1_delta_ms_minus_rgb": f1_delta,
                "per_class_f1_delta_ms_minus_rgb": per_class_delta,
            }
            if rgb_grp["seeds"] == ms_grp["seeds"] and len(rgb_grp["seeds"]) >= 2:
                rgb_runs = {int(r["seed"]): r for r in grouped[rgb_key]}
                ms_runs = {int(r["seed"]): r for r in grouped[ms_key]}
                paired_acc = [
                    float(ms_runs[s]["accuracy"]) - float(rgb_runs[s]["accuracy"])
                    for s in rgb_grp["seeds"]
                ]
                paired_f1 = [
                    float(ms_runs[s]["macro_f1"]) - float(rgb_runs[s]["macro_f1"])
                    for s in rgb_grp["seeds"]
                ]
                comp["paired_accuracy_delta"] = _aggregate_stat(paired_acc)
                comp["paired_macro_f1_delta"] = _aggregate_stat(paired_f1)
            comparisons_out.append(comp)

    summary = {
        "split": split,
        "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "num_runs": len(loaded_runs),
        "groups": groups_out,
        "comparisons": comparisons_out,
    }
    if output_path is not None:
        _write_json(Path(output_path), summary)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point to evaluate a frozen EarthVision checkpoint.

    Args:
        argv: Optional sequence of CLI arguments (defaults to ``sys.argv[1:]``).

    Returns:
        None.

    Raises:
        SystemExit: On invalid CLI arguments.
        FileNotFoundError: If checkpoint, split CSV, or dataset root does not exist.
        FileExistsError: If target output files exist without ``--overwrite``.
        ValueError: If evaluation or ``--allow-test`` validation fails.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Evaluate a frozen EarthVision checkpoint on validation or held-out test data."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the frozen checkpoint (best.pt or model.pkl).",
    )
    parser.add_argument(
        "--split",
        choices=list(_VALID_EVAL_SPLITS),
        default="val",
        help="Split to evaluate ('val' by default; 'test' requires --allow-test).",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Explicitly unlock held-out test split evaluation (use once on frozen models).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for <split>_metrics.json, CSV, and plots.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional override for the EuroSAT GeoTIFF root directory.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch size override for CNN evaluation.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device for CNN evaluation.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Optional worker thread count override for dataset loading/feature extraction.",
    )
    parser.add_argument(
        "--benchmark-inference",
        action="store_true",
        help="Benchmark pure-compute inference latency at batch sizes 1 and 64.",
    )
    parser.add_argument(
        "--error-gallery",
        action="store_true",
        help="Render a thumbnail grid of top misclassified samples.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing evaluation artifacts in output_dir.",
    )
    args = parser.parse_args(argv)

    cmd_parts = [
        "python",
        "-m",
        "earthvision.evaluate",
        "--checkpoint",
        _to_posix_path_str(args.checkpoint),
        "--split",
        args.split,
    ]
    if args.allow_test:
        cmd_parts.append("--allow-test")
    if args.output_dir is not None:
        cmd_parts.extend(["--output-dir", _to_posix_path_str(args.output_dir)])
    if args.data_root is not None:
        cmd_parts.extend(["--data-root", _to_posix_path_str(args.data_root)])
    if args.batch_size is not None:
        cmd_parts.extend(["--batch-size", str(args.batch_size)])
    if args.device != "auto":
        cmd_parts.extend(["--device", args.device])
    if args.max_workers is not None:
        cmd_parts.extend(["--max-workers", str(args.max_workers)])
    if args.benchmark_inference:
        cmd_parts.append("--benchmark-inference")
    if args.error_gallery:
        cmd_parts.append("--error-gallery")
    if args.overwrite:
        cmd_parts.append("--overwrite")

    result = evaluate_checkpoint(
        args.checkpoint,
        split=args.split,
        allow_test=bool(args.allow_test),
        output_dir=args.output_dir,
        data_root=args.data_root,
        batch_size=args.batch_size,
        device=args.device,
        max_workers=args.max_workers,
        benchmark_inference=bool(args.benchmark_inference),
        save_error_gallery=bool(args.error_gallery),
        overwrite=bool(args.overwrite),
        command=" ".join(cmd_parts),
    )
    metrics = result["metrics"]
    print(
        f"Evaluated {result['run_id']} ({result['split']}): "
        f"acc={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f} "
        f"-> {result['metrics_path']}"
    )


if __name__ == "__main__":
    main()
