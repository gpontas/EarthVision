"""Frozen-checkpoint evaluation CLI and backwards-compatible re-exports."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import logging
from pathlib import Path
import platform
import sys
import time
from typing import Any, Literal, Mapping, Sequence

import matplotlib
import numpy as np
import rasterio
import sklearn
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from earthvision.checkpoints import load_checkpoint
from earthvision.dataset import EuroSATDataset
from earthvision.metrics import (
    aggregate_evaluation_summary,
    compute_classification_metrics,
    extract_top_confusions,
    load_misclassified_samples,
    load_predictions_csv,
    save_predictions_csv,
)
from earthvision.models import EuroSATCNN, extract_patch_band_stats
from earthvision.plots import (
    save_confusion_matrix_plot,
    save_error_gallery_plot,
    save_training_curves_plot,
)
from earthvision.preprocessing import extract_dataset_features
from earthvision.splits import SampleRecord, load_split_records
from earthvision.utils import (
    get_git_status,
    to_posix_path_str,
    validate_positive_int,
    write_json,
)

logger = logging.getLogger(__name__)

_VALID_EVAL_SPLITS: tuple[str, ...] = ("val", "test")

__all__ = [
    "aggregate_evaluation_summary",
    "compute_classification_metrics",
    "evaluate_checkpoint",
    "extract_top_confusions",
    "load_checkpoint",
    "load_misclassified_samples",
    "load_predictions_csv",
    "main",
    "save_confusion_matrix_plot",
    "save_error_gallery_plot",
    "save_predictions_csv",
    "save_training_curves_plot",
    "to_posix_path_str",
]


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
        validate_positive_int(batch_size, "batch_size")
    if max_workers is not None:
        validate_positive_int(max_workers, "max_workers")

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
    out_dir = Path(output_dir) if output_dir is not None else Path(str(cfg["output_root"])) / run_id
    resolved_data_root = Path(data_root) if data_root is not None else Path(str(cfg["data_root"]))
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
        eval_batch_size = batch_size if batch_size is not None else int(cfg["training"]["batch_size"])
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
    metrics_body = compute_classification_metrics(y_true, y_pred, class_names=ckpt["class_names"])
    top_confusions = extract_top_confusions(
        metrics_body["confusion_matrix"],
        ckpt["class_names"],
        top_k=10,
    )
    eval_git_commit, eval_git_dirty = get_git_status(include_untracked=False)
    eval_device = ckpt["device"].type if model_family == "cnn" else "cpu"

    metrics_payload: dict[str, Any] = {
        "run_id": run_id,
        "split": split,
        "split_csv": to_posix_path_str(resolved_split_csv),
        "require_disjoint_groups": require_disjoint,
        "model_family": model_family,
        "model_type": str(ckpt["model_type"]),
        "bands": list(ckpt["bands"]),
        "seed": int(ckpt["seed"]),
        "device": eval_device,
        "torch_num_threads": torch.get_num_threads(),
        "checkpoint_path": to_posix_path_str(ckpt_path),
        "checkpoint_git_commit": ckpt.get("git_commit"),
        "eval_git_commit": eval_git_commit or "unknown",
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

    out_dir.mkdir(parents=True, exist_ok=True)
    save_predictions_csv(preds_path, records, y_pred, probs, class_names=ckpt["class_names"])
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

    write_json(metrics_path, metrics_payload)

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
        to_posix_path_str(args.checkpoint),
        "--split",
        args.split,
    ]
    if args.allow_test:
        cmd_parts.append("--allow-test")
    if args.output_dir is not None:
        cmd_parts.extend(["--output-dir", to_posix_path_str(args.output_dir)])
    if args.data_root is not None:
        cmd_parts.extend(["--data-root", to_posix_path_str(args.data_root)])
    if args.batch_size is not None:
        cmd_parts.extend(["--batch-size", str(args.batch_size)])
    if args.device != "auto":
        cmd_parts.extend(["--device", args.device])
    if args.max_workers is not None:
        cmd_parts.extend(["--max-workers", str(args.max_workers)])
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
