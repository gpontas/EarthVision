"""Headless diagnostic plotting helpers for EarthVision training and evaluation."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import rasterio

from earthvision.preprocessing import COPERNICUS_ATTRIBUTION, read_band_composite
from earthvision.splits import RGB_BANDS
from earthvision.utils import validate_class_names as _validate_class_names, validate_positive_int

logger = logging.getLogger(__name__)

_REQUIRED_HISTORY_KEYS: tuple[str, ...] = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "val_macro_f1",
)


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
    validate_positive_int(max_samples, "max_samples")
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
