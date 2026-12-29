"""Spatial-block error concentration and block-bootstrap analysis for frozen test predictions."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _check_overwrite(path: Path, *, overwrite: bool) -> Path:
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {out_path}. Pass overwrite=True / --overwrite to replace it."
        )
    return out_path


def _load_split_blocks(split_csv: Path) -> dict[str, tuple[str, str]]:
    path = Path(split_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {path}")
    required = {"sample_id", "label", "spatial_group"}
    mapping: dict[str, tuple[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"Split CSV {path} is missing required columns: {missing}.")
        for row in reader:
            sample_id = str(row["sample_id"])
            if sample_id in mapping:
                raise ValueError(f"Duplicate sample_id {sample_id!r} in split CSV {path}.")
            block = str(row["spatial_group"])
            if not block:
                raise ValueError(f"Empty spatial_group for {sample_id!r} in split CSV {path}.")
            mapping[sample_id] = (block, str(row["label"]))
    if not mapping:
        raise ValueError(f"Split CSV {path} contains no rows.")
    return mapping


def _load_predictions_map(predictions_csv: Path) -> dict[str, tuple[str, str]]:
    path = Path(predictions_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Predictions CSV not found: {path}")
    required = {"sample_id", "true_label", "pred_label"}
    mapping: dict[str, tuple[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"Predictions CSV {path} is missing required columns: {missing}.")
        for row in reader:
            sid = str(row["sample_id"])
            if not sid:
                raise ValueError(f"Empty sample_id in predictions CSV {path}.")
            if sid in mapping:
                raise ValueError(f"Duplicate sample_id {sid!r} in predictions CSV {path}.")
            mapping[sid] = (str(row["true_label"]), str(row["pred_label"]))
    if not mapping:
        raise ValueError(f"Predictions CSV {path} contains no rows.")
    return mapping


def _class_f1_pct(y_true: np.ndarray, y_pred: np.ndarray, idx: np.ndarray, class_name: str) -> float:
    t = y_true[idx] == class_name
    p = y_pred[idx] == class_name
    denom = int(t.sum()) + int(p.sum())
    if denom == 0:
        return 0.0
    return float(200.0 * int((t & p).sum()) / denom)


def _subset_metrics(
    y_true: np.ndarray,
    p_rgb: np.ndarray,
    p_ms: np.ndarray,
    idx: np.ndarray,
) -> dict[str, Any]:
    acc_rgb = float((p_rgb[idx] == y_true[idx]).mean())
    acc_ms = float((p_ms[idx] == y_true[idx]).mean())
    crop_rgb = _class_f1_pct(y_true, p_rgb, idx, "PermanentCrop")
    crop_ms = _class_f1_pct(y_true, p_ms, idx, "PermanentCrop")
    riv_rgb = _class_f1_pct(y_true, p_rgb, idx, "River")
    riv_ms = _class_f1_pct(y_true, p_ms, idx, "River")
    return {
        "num_samples": int(idx.size),
        "accuracy_rgb": round(acc_rgb, 6),
        "accuracy_ms": round(acc_ms, 6),
        "accuracy_gain_pp": round(100.0 * (acc_ms - acc_rgb), 4),
        "permanent_crop_f1_rgb": round(crop_rgb / 100.0, 6),
        "permanent_crop_f1_ms": round(crop_ms / 100.0, 6),
        "permanent_crop_f1_gain_pp": round(crop_ms - crop_rgb, 4),
        "river_f1_rgb": round(riv_rgb / 100.0, 6),
        "river_f1_ms": round(riv_ms / 100.0, 6),
        "river_f1_gain_pp": round(riv_ms - riv_rgb, 4),
    }


def analyze_spatial_blocks(
    split_csv: Path,
    rgb_predictions_csv: Path,
    ms_predictions_csv: Path,
    *,
    n_bootstrap: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Analyze per-block concentration of PermanentCrop -> River errors and block-bootstrap gain.

    Reads frozen prediction CSVs and the corresponding spatial split CSV without retraining.

    Args:
        split_csv: Path to the spatial split CSV containing ``sample_id``, ``label``,
            and ``spatial_group`` columns.
        rgb_predictions_csv: Path to the RGB model's ``test_predictions.csv``.
        ms_predictions_csv: Path to the 13-band MS model's ``test_predictions.csv``.
        n_bootstrap: Number of whole-block bootstrap resamples (``>= 1``).
        seed: Random seed passed to ``np.random.default_rng`` for bootstrap reproducibility.

    Returns:
        Dictionary summarizing error concentration by spatial block, overall vs
        leave-worst-block-out metrics, and the 95% block-bootstrap interval for the
        overall MS minus RGB accuracy gain (percentage points).

    Raises:
        FileNotFoundError: If any input CSV does not exist.
        ValueError: If inputs fail validation, sample IDs/labels mismatch, or there are
            zero ``PermanentCrop -> River`` RGB errors.
    """
    _validate_positive_int(n_bootstrap, "n_bootstrap")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    split_map = _load_split_blocks(split_csv)
    rgb_by_id = _load_predictions_map(rgb_predictions_csv)
    ms_by_id = _load_predictions_map(ms_predictions_csv)
    if set(rgb_by_id.keys()) != set(ms_by_id.keys()):
        raise ValueError(
            "RGB and MS prediction CSVs must contain identical sample_id sets "
            f"({len(rgb_by_id)} vs {len(ms_by_id)} samples)."
        )

    ids = sorted(rgb_by_id.keys())
    blocks: list[str] = []
    true_labels: list[str] = []
    rgb_preds: list[str] = []
    ms_preds: list[str] = []

    for sid in ids:
        if sid not in split_map:
            raise ValueError(f"sample_id {sid!r} from predictions CSV not found in {split_csv}.")
        block_id, split_label = split_map[sid]
        rgb_true, rgb_pred = rgb_by_id[sid]
        ms_true, ms_pred = ms_by_id[sid]
        if rgb_true != ms_true or rgb_true != split_label:
            raise ValueError(
                f"Label mismatch for sample_id {sid!r}: split={split_label!r}, "
                f"rgb={rgb_true!r}, ms={ms_true!r}."
            )
        blocks.append(block_id)
        true_labels.append(rgb_true)
        rgb_preds.append(rgb_pred)
        ms_preds.append(ms_pred)

    block_arr = np.asarray(blocks)
    true_arr = np.asarray(true_labels)
    rgb_arr = np.asarray(rgb_preds)
    ms_arr = np.asarray(ms_preds)

    rgb_pc_to_riv = (true_arr == "PermanentCrop") & (rgb_arr == "River")
    ms_pc_to_riv = (true_arr == "PermanentCrop") & (ms_arr == "River")
    if int(rgb_pc_to_riv.sum()) == 0:
        raise ValueError("No PermanentCrop -> River RGB errors found to analyze by block.")

    by_block_counts = Counter(str(b) for b in block_arr[rgb_pc_to_riv]).most_common()
    worst_block_id, worst_err_count = by_block_counts[0]

    all_idx = np.arange(len(ids))
    rest_idx = np.where(block_arr != worst_block_id)[0]
    if rest_idx.size == 0:
        raise ValueError("All samples belong to a single block; cannot compute leave-one-block-out metrics.")

    unique_blocks = np.unique(block_arr)
    members = [np.where(block_arr == b)[0] for b in unique_blocks]
    rgb_ok = (rgb_arr == true_arr).astype(np.float64)
    ms_ok = (ms_arr == true_arr).astype(np.float64)
    diff_ok = ms_ok - rgb_ok

    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=np.float64)
    n_blocks = len(members)
    for draw_i in range(n_bootstrap):
        sample_idx = np.concatenate([members[k] for k in rng.integers(n_blocks, size=n_blocks)])
        draws[draw_i] = 100.0 * float(diff_ok[sample_idx].mean())
    ci_low, ci_high = np.percentile(draws, [2.5, 97.5])

    return {
        "split_csv": Path(split_csv).as_posix(),
        "rgb_predictions_csv": Path(rgb_predictions_csv).as_posix(),
        "ms_predictions_csv": Path(ms_predictions_csv).as_posix(),
        "total_samples": len(ids),
        "num_blocks": n_blocks,
        "permanent_crop_to_river_errors_rgb": {
            "total": int(rgb_pc_to_riv.sum()),
            "by_block": [
                {"spatial_group": blk, "count": int(cnt)}
                for blk, cnt in by_block_counts
            ],
        },
        "permanent_crop_to_river_errors_ms": {
            "total": int(ms_pc_to_riv.sum()),
        },
        "worst_block": {
            "spatial_group": worst_block_id,
            "num_samples": int((block_arr == worst_block_id).sum()),
            "permanent_crop_to_river_errors_rgb": int(worst_err_count),
        },
        "all_blocks": _subset_metrics(true_arr, rgb_arr, ms_arr, all_idx),
        "without_worst_block": _subset_metrics(true_arr, rgb_arr, ms_arr, rest_idx),
        "block_bootstrap": {
            "n_draws": int(n_bootstrap),
            "seed": int(seed),
            "ci95_accuracy_gain_pp": [round(float(ci_low), 2), round(float(ci_high), 2)],
            "note": (
                "Whole-block bootstrap resamples spatial blocks with replacement; "
                "this interval does not include variation across training seeds."
            ),
        },
    }


def _format_summary(report: Mapping[str, Any]) -> str:
    wb = report["worst_block"]
    all_b = report["all_blocks"]
    wo_b = report["without_worst_block"]
    ci = report["block_bootstrap"]["ci95_accuracy_gain_pp"]
    by_block = ", ".join(
        f"{item['spatial_group']}={item['count']}"
        for item in report["permanent_crop_to_river_errors_rgb"]["by_block"]
    )
    return "\n".join(
        [
            f"Samples: {report['total_samples']:,} across {report['num_blocks']} spatial blocks",
            f"PermanentCrop -> River (RGB): {report['permanent_crop_to_river_errors_rgb']['total']} ({by_block})",
            f"PermanentCrop -> River (MS):  {report['permanent_crop_to_river_errors_ms']['total']}",
            f"All blocks:                  acc gain = {all_b['accuracy_gain_pp']:.2f} pp, "
            f"PermanentCrop F1 gain = {all_b['permanent_crop_f1_gain_pp']:.2f} pp, "
            f"River F1 gain = {all_b['river_f1_gain_pp']:.2f} pp",
            f"Without {wb['spatial_group']} (n={wb['num_samples']}): "
            f"acc gain = {wo_b['accuracy_gain_pp']:.2f} pp, "
            f"PermanentCrop F1 gain = {wo_b['permanent_crop_f1_gain_pp']:.2f} pp, "
            f"River F1 gain = {wo_b['river_f1_gain_pp']:.2f} pp",
            f"95% block-bootstrap CI ({report['block_bootstrap']['n_draws']} draws, "
            f"seed={report['block_bootstrap']['seed']}): [{ci[0]:.2f}, {ci[1]:.2f}] pp",
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m earthvision.block_analysis``."""
    parser = argparse.ArgumentParser(
        description="Analyze per-block concentration of PermanentCrop -> River errors and bootstrap CI.",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=Path("data/splits/spatial_utm25km_v1.csv"),
        help="Path to spatial split CSV (default: data/splits/spatial_utm25km_v1.csv).",
    )
    parser.add_argument(
        "--rgb-predictions",
        type=Path,
        default=Path("results/runs/cnn_rgb_spatial_seed42/test_predictions.csv"),
        help="Path to RGB spatial test_predictions.csv.",
    )
    parser.add_argument(
        "--ms-predictions",
        type=Path,
        default=Path("results/runs/cnn_ms_spatial_seed42/test_predictions.csv"),
        help="Path to MS spatial test_predictions.csv.",
    )
    parser.add_argument(
        "--bootstrap-draws",
        type=int,
        default=5000,
        help="Number of whole-block bootstrap resamples (default: 5000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Bootstrap RNG seed (default: 0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path for the analysis report.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing --output JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m earthvision.block_analysis``."""
    args = build_parser().parse_args(argv)
    if args.output is not None:
        _check_overwrite(args.output, overwrite=args.overwrite)
    report = analyze_spatial_blocks(
        args.split_csv,
        args.rgb_predictions,
        args.ms_predictions,
        n_bootstrap=args.bootstrap_draws,
        seed=args.seed,
    )
    if args.output is not None:
        out_path = _check_overwrite(args.output, overwrite=args.overwrite)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(_format_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
