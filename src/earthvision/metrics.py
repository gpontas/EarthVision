"""Classification metrics, prediction CSV I/O, and multi-seed summary aggregation."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from earthvision.splits import ALL_BANDS, CLASS_NAMES, RGB_BANDS, SampleRecord
from earthvision.utils import validate_class_names as _validate_class_names, validate_positive_int, write_json

_VALID_EVAL_SPLITS: tuple[str, ...] = ("val", "test")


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

    per_class = {
        cls_name: {
            "precision": float(precisions[idx]),
            "recall": float(recalls[idx]),
            "f1": float(f1s[idx]),
            "support": int(supports[idx]),
        }
        for idx, cls_name in enumerate(names)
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
    validate_positive_int(top_k, "top_k")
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
    fieldnames = [
        "sample_id",
        "rel_path",
        "true_label",
        "true_idx",
        "pred_label",
        "pred_idx",
        *[f"prob_{name}" for name in names],
    ]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fieldnames)
        for idx, r in enumerate(records):
            pred_idx = int(yp[idx])
            writer.writerow(
                [
                    r.sample_id,
                    r.rel_path,
                    r.label,
                    int(r.label_idx),
                    names[pred_idx],
                    pred_idx,
                    *[f"{float(p):.6f}" for p in prob_arr[idx]],
                ]
            )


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
        ``true_prob``, and ``probabilities``.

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
        missing = sorted(required_cols - set(reader.fieldnames or ()))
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
        List of dicts sorted by descending ``pred_confidence`` (ties broken by ``sample_id``).

    Raises:
        FileNotFoundError: If ``predictions_csv`` does not exist.
        ValueError: If ``top_k < 1``, required columns are missing, or probabilities are malformed.
    """
    if top_k is not None:
        validate_positive_int(top_k, "top_k")
    csv_path = Path(predictions_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Predictions CSV not found: {csv_path}")

    required_cols = {"sample_id", "rel_path", "true_label", "true_idx", "pred_label", "pred_idx"}
    errors: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = sorted(required_cols - set(reader.fieldnames or ()))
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
    return errors[:top_k] if top_k is not None else errors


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


def _load_run_metrics_for_summary(run_dir: Path, split: Literal["val", "test"]) -> dict[str, Any]:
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

    # Backfill provenance keys from resolved_config.json for val metrics.json written by train.py.
    if not all(k in data for k in ("bands", "split_csv", "seed")):
        resolved_path = run_dir / "resolved_config.json"
        if not resolved_path.is_file():
            raise ValueError(
                f"{target_path} lacks provenance keys ('bands', 'split_csv', 'seed') and "
                f"{resolved_path} does not exist."
            )
        cfg = json.loads(resolved_path.read_text(encoding="utf-8"))["config"]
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
        per_class_f1 = {
            cls_name: _aggregate_stat(
                [float(item["per_class"][cls_name]["f1"]) for item in items]
            )
            for cls_name in class_names
        }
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
        write_json(Path(output_path), summary)
    return summary
