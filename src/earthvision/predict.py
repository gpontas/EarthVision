"""Frozen-checkpoint inference CLI and single-patch prediction cards for EuroSAT GeoTIFFs."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import rasterio
import torch

from earthvision.evaluate import load_checkpoint, to_posix_path_str
from earthvision.models import extract_patch_band_stats
from earthvision.preprocessing import (
    COPERNICUS_ATTRIBUTION,
    EUROSAT_PATCH_SHAPE,
    NIR_FALSE_COLOR_BANDS,
    read_band_composite,
    read_patch_bands,
)
from earthvision.splits import RGB_BANDS, resolve_band_indices

_VALID_TIF_SUFFIXES: frozenset[str] = frozenset({".tif", ".tiff"})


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


def _validate_spatial_shape(arr: np.ndarray, patch_path: Path) -> None:
    if arr.ndim != 3 or tuple(arr.shape[1:]) != EUROSAT_PATCH_SHAPE:
        raise ValueError(
            f"Expected spatial shape {EUROSAT_PATCH_SHAPE} for EuroSAT patch {patch_path}, "
            f"got {tuple(arr.shape[1:])}."
        )


def _validate_probabilities(probs: np.ndarray, num_classes: int, context: str) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.shape != (num_classes,):
        raise ValueError(
            f"Expected {num_classes} class probabilities for {context}, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"Predicted probabilities for {context} must be finite and non-negative.")
    return arr


def _build_prediction_record(
    patch_path: Path,
    probs: np.ndarray,
    class_names: Sequence[str],
    top_k: int,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    names = tuple(str(c) for c in class_names)
    checked = _validate_probabilities(probs, len(names), str(patch_path))
    order = sorted(range(len(names)), key=lambda i: (-float(checked[i]), i))
    pred_idx = order[0]
    top_items = [
        {"label": names[i], "idx": i, "prob": float(checked[i])}
        for i in order[:top_k]
    ]
    return {
        "input_path": to_posix_path_str(Path(patch_path), base_dir=base_dir),
        "pred_label": names[pred_idx],
        "pred_idx": pred_idx,
        "confidence": float(checked[pred_idx]),
        "top_k": top_items,
        "probabilities": {names[i]: float(checked[i]) for i in range(len(names))},
    }


def _validate_loaded_checkpoint(loaded_ckpt: Mapping[str, Any]) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    for key in ("model_family", "bands", "class_names"):
        if key not in loaded_ckpt:
            raise ValueError(f"loaded_ckpt is missing required key {key!r}.")
    family = str(loaded_ckpt["model_family"])
    if family not in {"cnn", "baseline"}:
        raise ValueError(f"Unsupported model_family {family!r}. Expected 'cnn' or 'baseline'.")
    bands = tuple(str(b) for b in loaded_ckpt["bands"])
    resolve_band_indices(bands)
    class_names = tuple(str(c) for c in loaded_ckpt["class_names"])
    if len(class_names) < 2:
        raise ValueError(f"class_names must contain at least 2 classes, got {len(class_names)}.")
    return family, bands, class_names


def discover_tif_paths(inputs: Sequence[Path | str]) -> list[Path]:
    """Discover, validate, and deduplicate GeoTIFF patch paths from files or directories.

    Explicit files keep their CLI order; directories are scanned recursively with a single
    ``rglob("*")`` filtered by lowercase ``.tif``/``.tiff`` suffix (avoiding duplicate
    matches on case-insensitive filesystems) and sorted deterministically by POSIX path.

    Args:
        inputs: Non-empty sequence of GeoTIFF file paths and/or directories.

    Returns:
        Deduplicated list of existing ``.tif``/``.tiff`` ``Path`` objects.

    Raises:
        ValueError: If ``inputs`` is empty/a string, a file is not a GeoTIFF, or no
            GeoTIFF files are discovered.
        FileNotFoundError: If any entry in ``inputs`` does not exist.
    """
    if isinstance(inputs, (str, bytes)) or not inputs:
        raise ValueError("inputs must be a non-empty sequence of file or directory paths.")

    discovered: list[Path] = []
    seen_resolved: set[Path] = set()

    for raw_entry in inputs:
        entry = Path(raw_entry)
        if not entry.exists():
            raise FileNotFoundError(f"Input path does not exist: {entry}")
        if entry.is_file():
            if entry.suffix.lower() not in _VALID_TIF_SUFFIXES:
                raise ValueError(
                    f"Unsupported input file suffix {entry.suffix!r} for {entry}. "
                    "Expected '.tif' or '.tiff'."
                )
            resolved = entry.resolve()
            if resolved not in seen_resolved:
                seen_resolved.add(resolved)
                discovered.append(entry)
        elif entry.is_dir():
            matches = [
                p for p in entry.rglob("*")
                if p.is_file() and p.suffix.lower() in _VALID_TIF_SUFFIXES
            ]
            matches.sort(key=lambda p: p.relative_to(entry).as_posix())
            for match in matches:
                resolved = match.resolve()
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    discovered.append(match)
        else:
            raise ValueError(f"Input path is neither a regular file nor a directory: {entry}")

    if not discovered:
        raise ValueError("No '.tif' or '.tiff' files found in the provided inputs.")
    return discovered


def predict_patch(
    patch_path: Path,
    loaded_ckpt: Mapping[str, Any],
    *,
    top_k: int = 3,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Run frozen-checkpoint land-cover classification on a single 13-band EuroSAT patch.

    Args:
        patch_path: Path to a 13-band Sentinel-2 GeoTIFF patch of spatial size ``(64, 64)``.
        loaded_ckpt: Validated checkpoint dictionary returned by
            ``earthvision.evaluate.load_checkpoint``.
        top_k: Number of highest-probability classes to include in ``"top_k"``
            (``1 <= top_k <= K``).
        base_dir: Optional reference directory for workspace-relative POSIX ``input_path``.

    Returns:
        Dictionary with keys ``input_path``, ``pred_label``, ``pred_idx``, ``confidence``,
        ``top_k`` (list of ``{"label", "idx", "prob"}``), and ``probabilities``
        (dict mapping every class name to its float probability).

    Raises:
        FileNotFoundError: If ``patch_path`` does not exist.
        ValueError: If ``loaded_ckpt`` is invalid, ``top_k`` is out of range, or the
            GeoTIFF fails 13-band, finite-value, or ``(64, 64)`` shape checks.
    """
    family, bands, class_names = _validate_loaded_checkpoint(loaded_ckpt)
    _validate_positive_int(top_k, "top_k")
    if top_k > len(class_names):
        raise ValueError(f"top_k ({top_k}) cannot exceed number of classes ({len(class_names)}).")

    rasterio_indices = tuple(i + 1 for i in resolve_band_indices(bands))
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        arr = read_patch_bands(Path(patch_path), rasterio_indices)
    _validate_spatial_shape(arr, Path(patch_path))

    if family == "cnn":
        standardizer = loaded_ckpt["standardizer"]
        model = loaded_ckpt["model"]
        device = loaded_ckpt["device"]
        arr_norm = standardizer.transform(arr)
        tensor = torch.from_numpy(arr_norm).unsqueeze(0).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    else:
        pipeline = loaded_ckpt["pipeline"]
        feats = extract_patch_band_stats(arr).reshape(1, -1)
        probs = np.asarray(pipeline.predict_proba(feats)[0], dtype=np.float64)

    return _build_prediction_record(Path(patch_path), probs, class_names, top_k, base_dir=base_dir)


def predict_paths(
    patch_paths: Sequence[Path | str],
    checkpoint_path: Path,
    *,
    device: torch.device | str | None = None,
    batch_size: int = 64,
    top_k: int = 3,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Run true batched frozen-checkpoint inference over a sequence of EuroSAT GeoTIFF patches.

    Args:
        patch_paths: Non-empty sequence of 13-band ``(64, 64)`` GeoTIFF patch paths.
        checkpoint_path: Path to a frozen ``.pt`` (CNN) or ``.pkl`` (baseline) checkpoint.
        device: Target device for CNN checkpoints (``"auto"``, ``"cpu"``, ``"cuda"``,
            ``torch.device``, or ``None`` for CPU).
        batch_size: Positive batch size used for batched CNN/baseline inference.
        top_k: Number of top classes stored per prediction (``1 <= top_k <= K``).
        base_dir: Optional reference directory for workspace-relative POSIX provenance paths.

    Returns:
        Payload dictionary containing ``checkpoint``, ``model_family``, ``model_type``,
        ``bands``, ``class_names``, ``device``, ``generated_utc``, ``num_inputs``,
        and ordered ``predictions`` list.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` or any patch file does not exist.
        ValueError: If arguments are invalid or any GeoTIFF fails validation.
    """
    if isinstance(patch_paths, (str, bytes)) or not patch_paths:
        raise ValueError("patch_paths must be a non-empty sequence of GeoTIFF paths.")
    _validate_positive_int(batch_size, "batch_size")
    _validate_positive_int(top_k, "top_k")

    paths = [Path(p) for p in patch_paths]
    ckpt_path = Path(checkpoint_path)
    loaded_ckpt = load_checkpoint(ckpt_path, device=device)
    family, bands, class_names = _validate_loaded_checkpoint(loaded_ckpt)
    if top_k > len(class_names):
        raise ValueError(f"top_k ({top_k}) cannot exceed number of classes ({len(class_names)}).")

    rasterio_indices = tuple(i + 1 for i in resolve_band_indices(bands))
    predictions: list[dict[str, Any]] = []

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        if family == "cnn":
            standardizer = loaded_ckpt["standardizer"]
            model = loaded_ckpt["model"]
            resolved_device = loaded_ckpt["device"]
            device_str = str(resolved_device)

            for start in range(0, len(paths), batch_size):
                chunk = paths[start : start + batch_size]
                batch_arrays: list[np.ndarray] = []
                for p in chunk:
                    arr = read_patch_bands(p, rasterio_indices)
                    _validate_spatial_shape(arr, p)
                    batch_arrays.append(standardizer.transform(arr))
                batch_tensor = torch.from_numpy(np.stack(batch_arrays, axis=0)).to(
                    device=resolved_device, dtype=torch.float32
                )
                with torch.inference_mode():
                    logits = model(batch_tensor)
                    batch_probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
                for p, probs in zip(chunk, batch_probs):
                    predictions.append(
                        _build_prediction_record(p, probs, class_names, top_k, base_dir=base_dir)
                    )
        else:
            pipeline = loaded_ckpt["pipeline"]
            device_str = "cpu"

            for start in range(0, len(paths), batch_size):
                chunk = paths[start : start + batch_size]
                batch_feats: list[np.ndarray] = []
                for p in chunk:
                    arr = read_patch_bands(p, rasterio_indices)
                    _validate_spatial_shape(arr, p)
                    batch_feats.append(extract_patch_band_stats(arr))
                feat_matrix = np.stack(batch_feats, axis=0).astype(np.float32, copy=False)
                batch_probs = np.asarray(pipeline.predict_proba(feat_matrix), dtype=np.float64)
                for p, probs in zip(chunk, batch_probs):
                    predictions.append(
                        _build_prediction_record(p, probs, class_names, top_k, base_dir=base_dir)
                    )

    return {
        "checkpoint": to_posix_path_str(ckpt_path, base_dir=base_dir),
        "model_family": family,
        "model_type": str(loaded_ckpt.get("model_type", family)),
        "bands": list(bands),
        "class_names": list(class_names),
        "device": device_str,
        "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "num_inputs": len(paths),
        "predictions": predictions,
    }


def save_predictions_json(
    payload: Mapping[str, Any],
    output_path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Serialize an inference payload dictionary to UTF-8 JSON with LF line endings.

    Args:
        payload: JSON-serializable prediction payload returned by ``predict_paths``.
        output_path: Destination ``.json`` file path.
        overwrite: When ``False``, raises ``FileExistsError`` if ``output_path`` exists.

    Returns:
        Written ``Path``.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is ``False``.
    """
    out_path = _check_overwrite(output_path, overwrite=overwrite)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out_path


def save_predictions_csv(
    predictions: Sequence[Mapping[str, Any]],
    class_names: Sequence[str],
    output_path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Save per-patch predictions and full class probabilities to a UTF-8 LF CSV file.

    Args:
        predictions: Non-empty sequence of prediction dictionaries containing
            ``input_path``, ``pred_label``, ``pred_idx``, ``confidence``, and ``probabilities``.
        class_names: Ordered sequence of class names defining ``prob_<class>`` columns.
        output_path: Destination ``.csv`` file path.
        overwrite: When ``False``, raises ``FileExistsError`` if ``output_path`` exists.

    Returns:
        Written ``Path``.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is ``False``.
        ValueError: If ``predictions`` or ``class_names`` is empty/invalid or probabilities miss classes.
    """
    if isinstance(class_names, (str, bytes)) or not class_names:
        raise ValueError("class_names must be a non-empty sequence of class name strings.")
    names = [str(c) for c in class_names]
    if not predictions:
        raise ValueError("predictions must not be empty.")

    out_path = _check_overwrite(output_path, overwrite=overwrite)
    fieldnames = ["input_path", "pred_label", "pred_idx", "confidence", *[f"prob_{c}" for c in names]]
    rows: list[dict[str, Any]] = []
    for pred in predictions:
        probs = pred["probabilities"]
        row: dict[str, Any] = {
            "input_path": str(pred["input_path"]),
            "pred_label": str(pred["pred_label"]),
            "pred_idx": int(pred["pred_idx"]),
            "confidence": f"{float(pred['confidence']):.6f}",
        }
        for cls_name in names:
            if cls_name not in probs:
                raise ValueError(
                    f"Prediction for {pred['input_path']!r} is missing probability for class {cls_name!r}."
                )
            val = float(probs[cls_name])
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"Invalid probability {val!r} for class {cls_name!r} in {pred['input_path']!r}."
                )
            row[f"prob_{cls_name}"] = f"{val:.6f}"
        rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def save_prediction_card(
    patch_path: Path,
    prediction: Mapping[str, Any],
    output_path: Path,
    *,
    model_label: str | None = None,
    model_bands: Sequence[str] | None = None,
    top_k: int = 5,
    rgb_scale_dn: float = 2750.0,
    nir_scale_dn: float = 3500.0,
    title: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Render a 3-panel single-patch Sentinel-2 prediction card as a PNG figure.

    Panels display: (1) True-Color RGB (``B04/B03/B02``), (2) NIR False-Color
    (``B08/B04/B03``), and (3) a horizontal bar chart of the top-``k`` predicted
    class probabilities derived from ``prediction["probabilities"]``.

    When ``model_bands`` is supplied and omits ``"B08"``, panel 2 is explicitly
    annotated as a GeoTIFF diagnostic not used by the RGB-only model.

    Args:
        patch_path: Path to the 13-band ``(64, 64)`` EuroSAT GeoTIFF patch.
        prediction: Single-patch prediction dictionary containing ``pred_label``,
            ``confidence``, and full ``probabilities`` mapping.
        output_path: Destination ``.png`` path.
        model_label: Optional human-readable model description for the figure header.
        model_bands: Optional sequence of Sentinel-2 band names consumed by the model.
        top_k: Number of top classes to plot (``1 <= top_k <= len(probabilities)``).
        rgb_scale_dn: Linear reflectance DN divisor for True-Color RGB display.
        nir_scale_dn: Linear reflectance DN divisor for NIR False-Color display.
        title: Optional figure title override.
        overwrite: When ``False``, raises ``FileExistsError`` if ``output_path`` exists.

    Returns:
        Written ``Path``.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is ``False``.
        FileNotFoundError: If ``patch_path`` does not exist.
        ValueError: If probabilities, ``top_k``, or GeoTIFF dimensions are invalid.
    """
    out_path = _check_overwrite(output_path, overwrite=overwrite)
    _validate_positive_int(top_k, "top_k")

    raw_probs = prediction.get("probabilities")
    if not isinstance(raw_probs, Mapping) or not raw_probs:
        raise ValueError("prediction must contain a non-empty 'probabilities' mapping.")
    prob_items: list[tuple[str, float]] = []
    for cls_name, val in raw_probs.items():
        p = float(val)
        if not math.isfinite(p) or p < 0.0:
            raise ValueError(f"Invalid probability {val!r} for class {cls_name!r}.")
        prob_items.append((str(cls_name), p))
    if top_k > len(prob_items):
        raise ValueError(
            f"top_k ({top_k}) cannot exceed number of classes in probabilities ({len(prob_items)})."
        )

    prob_items.sort(key=lambda pair: (-pair[1], pair[0]))
    top_items = prob_items[:top_k]

    p_path = Path(patch_path)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        rgb = read_band_composite(
            p_path, RGB_BANDS, scale_dn=rgb_scale_dn, expected_spatial_shape=EUROSAT_PATCH_SHAPE
        )
        nir = read_band_composite(
            p_path,
            NIR_FALSE_COLOR_BANDS,
            scale_dn=nir_scale_dn,
            expected_spatial_shape=EUROSAT_PATCH_SHAPE,
        )

    fig = Figure(figsize=(13.8, 4.9), dpi=150)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.55])

    ax_rgb = fig.add_subplot(gs[0, 0])
    ax_rgb.imshow(rgb)
    ax_rgb.set_xticks([])
    ax_rgb.set_yticks([])
    ax_rgb.set_title(
        f"True-Color RGB\n(B04/B03/B02, 0\u2013{rgb_scale_dn:g} DN)",
        fontsize=9.8,
        pad=8,
    )

    ax_nir = fig.add_subplot(gs[0, 1])
    ax_nir.imshow(nir)
    ax_nir.set_xticks([])
    ax_nir.set_yticks([])
    nir_bands_used = model_bands is None or "B08" in tuple(str(b) for b in model_bands)
    nir_note = "" if nir_bands_used else "\n[GeoTIFF diagnostic; B08 not used by model]"
    ax_nir.set_title(
        f"NIR False-Color (B08/B04/B03, 0\u2013{nir_scale_dn:g} DN){nir_note}",
        fontsize=9.0 if not nir_bands_used else 9.8,
        pad=8,
    )

    ax_bar = fig.add_subplot(gs[0, 2])
    labels = [cls_name for cls_name, _ in reversed(top_items)]
    pcts = [prob * 100.0 for _, prob in reversed(top_items)]
    colors = ["#999999"] * (len(labels) - 1) + ["#0072B2"]
    y_pos = np.arange(len(labels))
    bars = ax_bar.barh(y_pos, pcts, color=colors, edgecolor="#333333", linewidth=0.6, height=0.62)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=9.2)
    ax_bar.set_xlim(0.0, 118.0)
    ax_bar.set_xticks([0, 20, 40, 60, 80, 100])
    ax_bar.set_xlabel("Predicted Probability (%)", fontsize=9.5)
    ax_bar.set_title(f"Top-{top_k} Class Probabilities", fontsize=9.8, pad=8)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35, color="#888888")
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    for bar, pct in zip(bars, pcts):
        ax_bar.text(
            pct + 1.8,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.1f}%",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#222222",
        )

    pred_label = str(prediction.get("pred_label", top_items[0][0]))
    conf_pct = float(prediction.get("confidence", top_items[0][1])) * 100.0
    header = title or f"{p_path.name}  |  Predicted: {pred_label} ({conf_pct:.1f}%)"
    subtitle_parts: list[str] = []
    if model_label:
        subtitle_parts.append(f"Model: {model_label}")
    if model_bands is not None:
        subtitle_parts.append(f"Bands used: {len(model_bands)} ({', '.join(model_bands)})")
    if subtitle_parts:
        header = f"{header}\n{'  |  '.join(subtitle_parts)}"
    fig.suptitle(header, fontsize=11.0, fontweight="bold")

    fig.text(
        0.5,
        0.015,
        f"{COPERNICUS_ATTRIBUTION}  |  Linear stretches: RGB 0\u2013{rgb_scale_dn:g} DN, NIR 0\u2013{nir_scale_dn:g} DN",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.055, 0.99, 0.87), w_pad=2.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def _format_stdout_table(payload: Mapping[str, Any], *, max_rows: int = 50) -> str:
    preds = payload["predictions"]
    lines = [
        f"Checkpoint : {payload['checkpoint']}",
        f"Model      : {payload['model_family']} / {payload['model_type']} "
        f"({len(payload['bands'])} bands, device={payload['device']})",
        f"Inputs     : {payload['num_inputs']}",
        "",
        f"{'Input':<46} {'Prediction':<22} {'Conf.':>7}  Top-k",
        "-" * 108,
    ]
    shown = preds[:max_rows]
    for item in shown:
        name = str(item["input_path"])
        if len(name) > 45:
            name = "..." + name[-42:]
        top_str = ", ".join(f"{t['label']} ({t['prob']:.3f})" for t in item["top_k"])
        lines.append(
            f"{name:<46} {item['pred_label']:<22} {item['confidence']:>7.3f}  {top_str}"
        )
    if len(preds) > max_rows:
        lines.append(f"... ({len(preds) - max_rows} additional predictions omitted from stdout)")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m earthvision.predict``."""
    parser = argparse.ArgumentParser(
        description="Run frozen-checkpoint land-cover classification on EuroSAT 13-band GeoTIFFs.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to frozen checkpoint ('best.pt' for CNN or 'model.pkl' for baseline).",
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more 13-band GeoTIFF files or directories containing '.tif'/'.tiff' patches.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute device for CNN checkpoints (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for inference (default: 64).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top classes included per prediction in stdout/JSON (default: 3).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full predictions and provenance as JSON.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to write predictions and full probabilities as CSV.",
    )
    parser.add_argument(
        "--save-figure",
        type=Path,
        default=None,
        help="Optional PNG path for a 3-panel prediction card (single-patch input only).",
    )
    parser.add_argument(
        "--figure-top-k",
        type=int,
        default=5,
        help="Number of top classes plotted on the prediction card bar chart (default: 5).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m earthvision.predict``."""
    parser = build_parser()
    args = parser.parse_args(argv)

    _validate_positive_int(args.batch_size, "batch_size")
    _validate_positive_int(args.top_k, "top_k")
    _validate_positive_int(args.figure_top_k, "figure_top_k")

    patch_paths = discover_tif_paths(args.inputs)
    if args.save_figure is not None and len(patch_paths) != 1:
        raise ValueError(
            f"--save-figure requires exactly 1 input GeoTIFF, got {len(patch_paths)}."
        )

    for target in (args.output_json, args.output_csv, args.save_figure):
        if target is not None:
            _check_overwrite(target, overwrite=args.overwrite)

    payload = predict_paths(
        patch_paths,
        args.checkpoint,
        device=args.device,
        batch_size=args.batch_size,
        top_k=args.top_k,
    )

    if args.save_figure is not None and args.figure_top_k > len(payload["class_names"]):
        raise ValueError(
            f"figure_top_k ({args.figure_top_k}) cannot exceed number of classes "
            f"({len(payload['class_names'])})."
        )

    if args.output_json is not None:
        save_predictions_json(payload, args.output_json, overwrite=args.overwrite)
    if args.output_csv is not None:
        save_predictions_csv(
            payload["predictions"],
            payload["class_names"],
            args.output_csv,
            overwrite=args.overwrite,
        )
    if args.save_figure is not None:
        model_label = f"{payload['model_type']} ({payload['model_family']})"
        save_prediction_card(
            patch_paths[0],
            payload["predictions"][0],
            args.save_figure,
            model_label=model_label,
            model_bands=payload["bands"],
            top_k=args.figure_top_k,
            overwrite=args.overwrite,
        )

    print(_format_stdout_table(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
