"""Read-only comparison and representative-sample figures from frozen evaluation artifacts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

from earthvision.evaluate import load_predictions_csv
from earthvision.preprocessing import (
    COPERNICUS_ATTRIBUTION,
    EUROSAT_PATCH_SHAPE,
    NIR_FALSE_COLOR_BANDS,
    read_band_composite,
)
from earthvision.splits import CLASS_NAMES, RGB_BANDS

_STRATIFIED_SPLIT_NAME = "stratified_random_v1.csv"
_SPATIAL_SPLIT_NAME = "spatial_utm25km_v1.csv"

# Okabe-Ito colorblind-safe palette
_COLOR_BLUE = "#0072B2"
_COLOR_ORANGE = "#E69F00"
_COLOR_VERMILION = "#D55E00"
_COLOR_GREEN = "#009E73"


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _check_overwrite(path: Path, *, overwrite: bool) -> Path:
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output figure already exists: {out_path}. Pass overwrite=True / --overwrite to replace it."
        )
    return out_path


def _lookup_group(
    groups: Sequence[Mapping[str, Any]],
    *,
    model_family: str,
    model_type: str,
    band_set: str,
    split_name: str,
) -> Mapping[str, Any]:
    matches = [
        g for g in groups
        if g.get("model_family") == model_family
        and g.get("model_type") == model_type
        and g.get("band_set") == band_set
        and Path(str(g.get("split_csv", ""))).name == split_name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 summary group for ({model_family}, {model_type}, {band_set}, "
            f"{split_name}), found {len(matches)}."
        )
    return matches[0]


def _lookup_comparison(
    comparisons: Sequence[Mapping[str, Any]],
    *,
    model_family: str,
    split_name: str,
) -> Mapping[str, Any]:
    matches = [
        c for c in comparisons
        if c.get("model_family") == model_family
        and Path(str(c.get("split_csv", ""))).name == split_name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 comparison entry for ({model_family}, {split_name}), "
            f"found {len(matches)}."
        )
    return matches[0]


def _format_seed_note(seeds: Sequence[int] | None, n_fallback: int) -> str:
    if seeds:
        uniq = sorted({int(s) for s in seeds})
        if len(uniq) == 1:
            return f"(seed {uniq[0]})"
        if uniq == list(range(uniq[0], uniq[-1] + 1)):
            return f"({len(uniq)} seeds: {uniq[0]}\u2013{uniq[-1]})"
        return f"({len(uniq)} seeds)"
    return "(1 seed)" if n_fallback == 1 else f"({n_fallback} seeds)"


def _format_group_seed_summary(group: Mapping[str, Any], n_fallback: int) -> str:
    raw_seeds = group.get("seeds")
    if isinstance(raw_seeds, Sequence) and not isinstance(raw_seeds, (str, bytes)) and raw_seeds:
        return _format_seed_note(raw_seeds, n_fallback)
    return _format_seed_note(None, n_fallback)


def _metric_mean_std(group: Mapping[str, Any], metric_key: str) -> tuple[float, float | None, int]:
    metric = group["metrics"][metric_key]
    n = int(metric["n"])
    mean = float(metric["mean"])
    raw_std = metric.get("std")
    std = float(raw_std) if (n > 1 and raw_std is not None) else None
    if not math.isfinite(mean):
        raise ValueError(f"Non-finite mean for {group.get('group_id')} {metric_key}: {mean}.")
    if std is not None and not math.isfinite(std):
        raise ValueError(f"Non-finite std for {group.get('group_id')} {metric_key}: {std}.")
    return mean, std, n


def plot_model_comparison(
    summary: Mapping[str, Any],
    output_path: Path,
    *,
    y_min: float = 0.65,
    y_max: float = 1.02,
    overwrite: bool = False,
) -> Path:
    """Plot held-out test Accuracy and Macro F1 across RF/CNN and RGB/MS on both splits.

    Uses a deliberately labeled truncated y-axis (default ``0.65–1.02``) so multi-seed
    ``± 1 SD`` error bars and CNN RGB vs MS differences remain legible.

    Args:
        summary: Parsed dictionary loaded from ``results/test_summary.json``.
        output_path: Destination ``.png`` path.
        y_min: Lower y-axis limit (must satisfy ``0.0 <= y_min < y_max <= 1.1``).
        y_max: Upper y-axis limit.
        overwrite: When ``False``, raises ``FileExistsError`` if ``output_path`` exists.

    Returns:
        Written ``Path``.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is ``False``.
        ValueError: If y-limits are invalid or required summary groups are missing/duplicated.
    """
    out_path = _check_overwrite(output_path, overwrite=overwrite)
    if (
        isinstance(y_min, bool)
        or isinstance(y_max, bool)
        or not math.isfinite(float(y_min))
        or not math.isfinite(float(y_max))
        or not (0.0 <= float(y_min) < float(y_max) <= 1.1)
    ):
        raise ValueError(f"Invalid y-axis bounds: y_min={y_min!r}, y_max={y_max!r}.")

    groups = summary.get("groups")
    if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes)):
        raise ValueError("summary must contain a 'groups' list.")

    panel_specs = [
        ("Stratified Random Split", _STRATIFIED_SPLIT_NAME),
        ("Spatial 25 km Split", _SPATIAL_SPLIT_NAME),
    ]
    arm_specs = [
        ("RF\nRGB", "baseline", "rf", "rgb"),
        ("RF\nMS (13)", "baseline", "rf", "ms"),
        ("CNN\nRGB", "cnn", "eurosat_cnn", "rgb"),
        ("CNN\nMS (13)", "cnn", "eurosat_cnn", "ms"),
    ]

    fig = Figure(figsize=(13.6, 5.8), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharey=True)

    bar_w = 0.36
    x = np.arange(len(arm_specs))
    multi_seed_notes: list[str] = []
    single_seed_labels: set[str] = set()

    for ax, (panel_title, split_name) in zip(axes, panel_specs):
        acc_means: list[float] = []
        acc_stds: list[float | None] = []
        f1_means: list[float] = []
        f1_stds: list[float | None] = []
        tick_labels: list[str] = []
        num_samples: int | None = None

        for label, family, model_type, band_set in arm_specs:
            grp = _lookup_group(
                groups,
                model_family=family,
                model_type=model_type,
                band_set=band_set,
                split_name=split_name,
            )
            num_samples = int(grp["num_samples"])
            a_mean, a_std, a_n = _metric_mean_std(grp, "accuracy")
            f_mean, f_std, _ = _metric_mean_std(grp, "macro_f1")
            acc_means.append(a_mean)
            acc_stds.append(a_std)
            f1_means.append(f_mean)
            f1_stds.append(f_std)
            seed_note = _format_group_seed_summary(grp, a_n)
            tick_label_seed = f"({a_n} seeds)" if a_n > 1 else seed_note
            tick_labels.append(f"{label}\n{tick_label_seed}")
            if a_n > 1:
                if seed_note not in multi_seed_notes:
                    multi_seed_notes.append(seed_note)
            else:
                single_seed_labels.add(seed_note)

        bars_acc = ax.bar(
            x - bar_w / 2.0,
            acc_means,
            width=bar_w,
            color=_COLOR_BLUE,
            edgecolor="#222222",
            linewidth=0.6,
            label="Accuracy",
        )
        bars_f1 = ax.bar(
            x + bar_w / 2.0,
            f1_means,
            width=bar_w,
            color=_COLOR_ORANGE,
            edgecolor="#222222",
            linewidth=0.6,
            label="Macro F1",
        )

        # Draw error bars and caps ONLY on multi-seed bars (no misleading caps on single-seed bars).
        for bar, mean, std in zip(bars_acc, acc_means, acc_stds):
            cx = bar.get_x() + bar.get_width() / 2.0
            err = 0.0
            if std is not None:
                err = std
                ax.errorbar(
                    [cx],
                    [mean],
                    yerr=[std],
                    fmt="none",
                    ecolor="#222222",
                    elinewidth=1.0,
                    capsize=3.5,
                    zorder=4,
                )
            ax.text(
                cx,
                mean + err + 0.006,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=0,
                color="#111111",
            )
        for bar, mean, std in zip(bars_f1, f1_means, f1_stds):
            cx = bar.get_x() + bar.get_width() / 2.0
            err = 0.0
            if std is not None:
                err = std
                ax.errorbar(
                    [cx],
                    [mean],
                    yerr=[std],
                    fmt="none",
                    ecolor="#222222",
                    elinewidth=1.0,
                    capsize=3.5,
                    zorder=4,
                )
            ax.text(
                cx,
                mean + err + 0.006,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=0,
                color="#111111",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=8.8)
        ax.set_ylim(float(y_min), float(y_max))
        ax.set_title(f"{panel_title} (N={num_samples:,})", fontsize=11.0, pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#888888")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel(
        f"Held-Out Test Score (truncated axis: {float(y_min):.2f}\u2013{float(y_max):.2f})",
        fontsize=9.8,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=2, frameon=False, fontsize=9.8)
    fig.suptitle(
        "EuroSAT Land-Cover Classification: Held-Out Test Performance (RGB vs 13-Band MS)",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )
    footnote_parts = [f"Note: Truncated y-axis ({float(y_min):.2f}\u2013{float(y_max):.2f})."]
    if multi_seed_notes:
        footnote_parts.append(
            f"Error bars show \u00b11 SD for multi-seed arms {' / '.join(multi_seed_notes)}."
        )
    if single_seed_labels:
        footnote_parts.append(
            f"Single-seed arms {' / '.join(sorted(single_seed_labels))} have no error bars."
        )
    fig.text(
        0.5,
        0.015,
        " ".join(footnote_parts),
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.045, 0.99, 0.85), w_pad=2.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def plot_per_class_f1_delta(
    summary: Mapping[str, Any],
    output_path: Path,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    overwrite: bool = False,
) -> Path:
    """Plot paired CNN MS minus RGB per-class F1 deltas (percentage points) on both splits.

    Args:
        summary: Parsed dictionary loaded from ``results/test_summary.json``.
        output_path: Destination ``.png`` path.
        class_names: Expected land-cover class names.
        overwrite: When ``False``, raises ``FileExistsError`` if ``output_path`` exists.

    Returns:
        Written ``Path``.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is ``False``.
        ValueError: If required CNN comparison entries or class keys are missing.
    """
    out_path = _check_overwrite(output_path, overwrite=overwrite)
    comparisons = summary.get("comparisons")
    if not isinstance(comparisons, Sequence) or isinstance(comparisons, (str, bytes)):
        raise ValueError("summary must contain a 'comparisons' list.")

    strat_comp = _lookup_comparison(comparisons, model_family="cnn", split_name=_STRATIFIED_SPLIT_NAME)
    spat_comp = _lookup_comparison(comparisons, model_family="cnn", split_name=_SPATIAL_SPLIT_NAME)
    strat_map = strat_comp["per_class_f1_delta_ms_minus_rgb"]
    spat_map = spat_comp["per_class_f1_delta_ms_minus_rgb"]

    groups_by_id: dict[str, Mapping[str, Any]] = {}
    raw_groups = summary.get("groups")
    if isinstance(raw_groups, Sequence) and not isinstance(raw_groups, (str, bytes)):
        for g in raw_groups:
            if isinstance(g, Mapping) and "group_id" in g:
                groups_by_id[str(g["group_id"])] = g

    def _comp_label(base: str, comp: Mapping[str, Any]) -> str:
        ms_gid = str(comp.get("ms_group_id", ""))
        rgb_gid = str(comp.get("rgb_group_id", ""))
        ms_grp = groups_by_id.get(ms_gid)
        rgb_grp = groups_by_id.get(rgb_gid)
        if ms_grp is not None and rgb_grp is not None:
            ms_seeds = ms_grp.get("seeds")
            rgb_seeds = rgb_grp.get("seeds")
            if ms_seeds == rgb_seeds and isinstance(ms_seeds, Sequence) and not isinstance(ms_seeds, (str, bytes)) and ms_seeds:
                if len(ms_seeds) == 1:
                    return f"{base} (seed {int(ms_seeds[0])})"
                return f"{base} ({len(ms_seeds)}-seed mean)"
        return base

    strat_label = _comp_label("Stratified Random", strat_comp)
    spat_label = _comp_label("Spatial 25 km", spat_comp)

    names = [str(c) for c in class_names]
    for cls_name in names:
        if cls_name not in strat_map or cls_name not in spat_map:
            raise ValueError(f"Missing per-class F1 delta for class {cls_name!r}.")

    # Sort ascending so largest Spatial gain renders at the top of the horizontal bar chart
    ordered = sorted(names, key=lambda c: (float(spat_map[c]), float(strat_map[c]), c))
    strat_pp = np.array([float(strat_map[c]) * 100.0 for c in ordered], dtype=np.float64)
    spat_pp = np.array([float(spat_map[c]) * 100.0 for c in ordered], dtype=np.float64)

    fig = Figure(figsize=(11.2, 6.8), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    y = np.arange(len(ordered))
    bar_h = 0.36
    bars_strat = ax.barh(
        y - bar_h / 2.0,
        strat_pp,
        height=bar_h,
        color=_COLOR_BLUE,
        edgecolor="#222222",
        linewidth=0.5,
        label=strat_label,
    )
    bars_spat = ax.barh(
        y + bar_h / 2.0,
        spat_pp,
        height=bar_h,
        color=_COLOR_VERMILION,
        edgecolor="#222222",
        linewidth=0.5,
        label=spat_label,
    )

    ax.axvline(0.0, color="#222222", linewidth=1.0, zorder=3)

    min_val = min(float(strat_pp.min()), float(spat_pp.min()), 0.0)
    max_val = max(float(strat_pp.max()), float(spat_pp.max()), 0.0)
    ax.set_xlim(min(min_val - 2.6, -2.8), max_val + 2.6)

    for bar, val in zip(bars_strat, strat_pp):
        offset = 0.22 if val >= 0.0 else -0.22
        ha = "left" if val >= 0.0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.2f} pp",
            va="center",
            ha=ha,
            fontsize=7.6,
            color="#222222",
        )
    for bar, val in zip(bars_spat, spat_pp):
        offset = 0.22 if val >= 0.0 else -0.22
        ha = "left" if val >= 0.0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.2f} pp",
            va="center",
            ha=ha,
            fontsize=7.6,
            color="#222222",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(ordered, fontsize=9.5)
    ax.set_xlabel("Per-Class F1 Delta: 13-Band MS \u2212 RGB (percentage points)", fontsize=10.0)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#888888")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9.2)

    fig.suptitle(
        "CNN Spectral Gain by Land-Cover Class (Held-Out Test Set)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.015,
        "Positive values indicate 13-band MS outperformed RGB (B04/B03/B02); "
        "negative values indicate RGB slightly exceeded MS. Sorted by Spatial 25 km delta.",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.04, 0.99, 0.92))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def plot_representative_predictions(
    predictions_csv: Path,
    data_dir: Path,
    output_path: Path,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    scale_dn: float = 2750.0,
    title: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Plot a 2x5 grid with one deterministic median-confidence correct test patch per class.

    Within each class, correct predictions are sorted by ``(pred_confidence, sample_id)``
    and index ``len(correct) // 2`` is selected (no cherry-picking of ``1.000`` samples).

    Args:
        predictions_csv: Path to a frozen ``<split>_predictions.csv`` file.
        data_dir: Root directory containing the 13-band EuroSAT GeoTIFF patches.
        output_path: Destination ``.png`` path.
        class_names: Ordered class names (10 classes for the default 2x5 EuroSAT grid).
        scale_dn: Linear reflectance DN divisor for True-Color RGB display.
        title: Optional figure title override.
        overwrite: When ``False``, raises ``FileExistsError`` if ``output_path`` exists.

    Returns:
        Written ``Path``.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is ``False``.
        FileNotFoundError: If ``predictions_csv``, ``data_dir``, or any GeoTIFF is missing.
        ValueError: If any class has zero correct predictions or inputs fail validation.
    """
    out_path = _check_overwrite(output_path, overwrite=overwrite)
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {root}")

    rows = load_predictions_csv(Path(predictions_csv), class_names=class_names)
    selected: list[dict[str, Any]] = []
    for cls_name in class_names:
        correct = [
            r for r in rows
            if r["true_label"] == cls_name and r["true_idx"] == r["pred_idx"]
        ]
        if not correct:
            raise ValueError(
                f"Cannot select representative sample for class {cls_name!r}: "
                f"0 correct predictions found in {predictions_csv}."
            )
        correct.sort(key=lambda r: (r["pred_confidence"], r["sample_id"]))
        selected.append(correct[len(correct) // 2])

    ncols = 5
    nrows = math.ceil(len(selected) / ncols)
    fig = Figure(figsize=(3.4 * ncols, 4.35 * nrows + 1.4), dpi=150)
    FigureCanvasAgg(fig)

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for idx in range(nrows * ncols):
            ax = fig.add_subplot(nrows, ncols, idx + 1)
            if idx >= len(selected):
                ax.axis("off")
                continue
            item = selected[idx]
            rgb = read_band_composite(
                root / item["rel_path"],
                RGB_BANDS,
                scale_dn=scale_dn,
                expected_spatial_shape=EUROSAT_PATCH_SHAPE,
            )
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"{item['true_label']}\n{item['sample_id']}\np = {item['pred_confidence']:.3f}",
                fontsize=8.2,
                pad=7,
            )

    header = title or "Representative Held-Out Test Predictions (CNN 13-Band MS, Stratified, seed 42)"
    fig.suptitle(
        f"{header}\nDeterministic median-confidence correct patch per class | "
        f"True-color RGB (B04/B03/B02, 0\u2013{scale_dn:g} DN)",
        fontsize=11.5,
        y=0.965,
    )
    fig.text(
        0.5,
        0.015,
        COPERNICUS_ATTRIBUTION,
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#444444",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.825, bottom=0.05, hspace=0.40, wspace=0.10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def plot_rgb_vs_ms_disagreements(
    rgb_predictions_csv: Path,
    ms_predictions_csv: Path,
    data_dir: Path,
    output_path: Path,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    num_examples: int = 6,
    max_per_class: int = 2,
    rgb_scale_dn: float = 2750.0,
    nir_scale_dn: float = 3500.0,
    title: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Plot paired RGB and NIR False-Color views where MS succeeded and RGB failed.

    Joins both prediction CSVs strictly on ``sample_id`` (verifying identical sample sets
    and ground-truth labels), computes exact 2x2 bidirectional counts, and displays top
    MS-right / RGB-wrong patches ranked by ``prob_ms_true - prob_rgb_true`` with a
    per-class cap (backfilled if needed to reach ``num_examples``).

    Args:
        rgb_predictions_csv: Path to RGB model ``<split>_predictions.csv``.
        ms_predictions_csv: Path to 13-band MS model ``<split>_predictions.csv``.
        data_dir: Root directory containing the 13-band EuroSAT GeoTIFF patches.
        output_path: Destination ``.png`` path.
        class_names: Ordered class names validating both CSV files.
        num_examples: Maximum number of disagreement patch pairs to plot (``>= 1``).
        max_per_class: Soft cap per true class for visual diversity before backfill (``>= 1``).
        rgb_scale_dn: Linear reflectance DN divisor for True-Color RGB display.
        nir_scale_dn: Linear reflectance DN divisor for NIR False-Color display.
        title: Optional figure title override.
        overwrite: When ``False``, raises ``FileExistsError`` if ``output_path`` exists.

    Returns:
        Written ``Path``.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is ``False``.
        FileNotFoundError: If CSVs, ``data_dir``, or any GeoTIFF is missing.
        ValueError: If CSV sample sets/labels mismatch or there are zero MS-right/RGB-wrong samples.
    """
    out_path = _check_overwrite(output_path, overwrite=overwrite)
    _validate_positive_int(num_examples, "num_examples")
    _validate_positive_int(max_per_class, "max_per_class")

    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {root}")

    rgb_rows = load_predictions_csv(Path(rgb_predictions_csv), class_names=class_names)
    ms_rows = load_predictions_csv(Path(ms_predictions_csv), class_names=class_names)

    rgb_by_id = {r["sample_id"]: r for r in rgb_rows}
    ms_by_id = {r["sample_id"]: r for r in ms_rows}
    if set(rgb_by_id.keys()) != set(ms_by_id.keys()):
        raise ValueError(
            "RGB and MS prediction CSVs must contain identical sample_id sets "
            f"({len(rgb_by_id)} vs {len(ms_by_id)} samples)."
        )

    both_correct = 0
    ms_only_correct = 0
    rgb_only_correct = 0
    both_wrong = 0
    candidates: list[dict[str, Any]] = []

    for sample_id in sorted(rgb_by_id.keys()):
        r_rgb = rgb_by_id[sample_id]
        r_ms = ms_by_id[sample_id]
        if (
            r_rgb["rel_path"] != r_ms["rel_path"]
            or r_rgb["true_label"] != r_ms["true_label"]
            or r_rgb["true_idx"] != r_ms["true_idx"]
        ):
            raise ValueError(
                f"Metadata mismatch between RGB and MS CSVs for sample {sample_id!r}."
            )
        rgb_ok = r_rgb["true_idx"] == r_rgb["pred_idx"]
        ms_ok = r_ms["true_idx"] == r_ms["pred_idx"]
        if rgb_ok and ms_ok:
            both_correct += 1
        elif ms_ok and not rgb_ok:
            ms_only_correct += 1
            candidates.append(
                {
                    "sample_id": sample_id,
                    "rel_path": r_rgb["rel_path"],
                    "true_label": r_rgb["true_label"],
                    "rgb_pred": r_rgb["pred_label"],
                    "rgb_conf": r_rgb["pred_confidence"],
                    "ms_pred": r_ms["pred_label"],
                    "ms_conf": r_ms["pred_confidence"],
                    "margin": r_ms["true_prob"] - r_rgb["true_prob"],
                }
            )
        elif rgb_ok and not ms_ok:
            rgb_only_correct += 1
        else:
            both_wrong += 1

    if ms_only_correct == 0:
        raise ValueError("No MS-correct / RGB-wrong disagreement samples found to plot.")

    candidates.sort(key=lambda item: (-item["margin"], item["sample_id"]))
    selected: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    per_class_counts: dict[str, int] = {}

    for item in candidates:
        cls_name = item["true_label"]
        count = per_class_counts.get(cls_name, 0)
        if len(selected) < num_examples and count < max_per_class:
            selected.append(item)
            per_class_counts[cls_name] = count + 1
        else:
            overflow.append(item)

    if len(selected) < min(num_examples, len(candidates)):
        for item in overflow:
            if len(selected) >= num_examples:
                break
            selected.append(item)

    total_n = len(rgb_by_id)
    ncols_ex = 1 if len(selected) == 1 else 2
    nrows_ex = math.ceil(len(selected) / ncols_ex)

    fig = Figure(figsize=(7.2 * ncols_ex, 3.65 * nrows_ex + 1.45), dpi=150)
    FigureCanvasAgg(fig)
    outer_gs = fig.add_gridspec(
        nrows_ex,
        ncols_ex,
        left=0.025,
        right=0.975,
        top=0.86,
        bottom=0.055,
        wspace=0.14,
        hspace=0.45,
    )

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for idx, item in enumerate(selected):
            row = idx // ncols_ex
            col = idx % ncols_ex
            sub_gs = outer_gs[row, col].subgridspec(1, 2, wspace=0.05)

            rgb = read_band_composite(
                root / item["rel_path"],
                RGB_BANDS,
                scale_dn=rgb_scale_dn,
                expected_spatial_shape=EUROSAT_PATCH_SHAPE,
            )
            nir = read_band_composite(
                root / item["rel_path"],
                NIR_FALSE_COLOR_BANDS,
                scale_dn=nir_scale_dn,
                expected_spatial_shape=EUROSAT_PATCH_SHAPE,
            )

            ax_rgb = fig.add_subplot(sub_gs[0, 0])
            ax_rgb.imshow(rgb)
            ax_rgb.set_xticks([])
            ax_rgb.set_yticks([])
            ax_rgb.set_xlabel("RGB (B04/B03/B02)", fontsize=8.0, labelpad=3)

            ax_nir = fig.add_subplot(sub_gs[0, 1])
            ax_nir.imshow(nir)
            ax_nir.set_xticks([])
            ax_nir.set_yticks([])
            ax_nir.set_xlabel("NIR False-Color (B08/B04/B03)", fontsize=8.0, labelpad=3)

            header_ax = fig.add_subplot(outer_gs[row, col], frameon=False)
            header_ax.set_xticks([])
            header_ax.set_yticks([])
            header_ax.set_title(
                f"{item['sample_id']}  \u2014  True: {item['true_label']}\n"
                f"RGB: {item['rgb_pred']} (p={item['rgb_conf']:.2f})   |   "
                f"MS: {item['ms_pred']} (p={item['ms_conf']:.2f})",
                fontsize=8.6,
                pad=8,
            )

    header = title or "Spatial 25 km Test Disagreements: Selected MS-Correct / RGB-Wrong Examples"
    subtitle = (
        f"All N={total_n:,} samples: MS right & RGB wrong = {ms_only_correct:,}  |  "
        f"RGB right & MS wrong = {rgb_only_correct:,}  |  "
        f"Both right = {both_correct:,}  |  Both wrong = {both_wrong:,}\n"
        f"Ranked by (MS true-class prob \u2212 RGB true-class prob), capped at {max_per_class}/class"
    )
    fig.suptitle(f"{header}\n{subtitle}", fontsize=10.5, y=0.97)
    fig.text(
        0.5,
        0.014,
        f"{COPERNICUS_ATTRIBUTION}  |  Linear stretches: RGB 0\u2013{rgb_scale_dn:g} DN, NIR 0\u2013{nir_scale_dn:g} DN",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color="#444444",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def _load_split_spatial_meta(split_csv: Path) -> dict[str, dict[str, Any]]:
    path = Path(split_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {path}")
    required = {"sample_id", "label", "crs", "centroid_x", "centroid_y", "spatial_group"}
    meta: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"Split CSV {path} is missing required columns: {missing}.")
        for row in reader:
            sid = str(row["sample_id"])
            if sid in meta:
                raise ValueError(f"Duplicate sample_id {sid!r} in split CSV {path}.")
            meta[sid] = {
                "label": str(row["label"]),
                "crs": str(row["crs"]),
                "centroid_x": float(row["centroid_x"]),
                "centroid_y": float(row["centroid_y"]),
                "spatial_group": str(row["spatial_group"]),
            }
    if not meta:
        raise ValueError(f"Split CSV {path} contains no rows.")
    return meta


def plot_hero_crop_vs_river(
    rgb_predictions_csv: Path,
    ms_predictions_csv: Path,
    split_csv: Path,
    data_dir: Path,
    output_path: Path,
    *,
    sample_id: str = "PermanentCrop/PermanentCrop_1940",
    rgb_scale_dn: float = 2750.0,
    nir_scale_dn: float = 3500.0,
    overwrite: bool = False,
) -> Path:
    """Plot a 2-panel hero image comparing RGB and NIR False-Color views of one patch.

    Args:
        rgb_predictions_csv: Path to the RGB model's ``test_predictions.csv``.
        ms_predictions_csv: Path to the 13-band MS model's ``test_predictions.csv``.
        split_csv: Path to the spatial split CSV containing ``spatial_group``.
        data_dir: Root directory containing the 13-band EuroSAT GeoTIFF patches.
        output_path: Destination ``.png`` path.
        sample_id: Target patch identifier present in all three CSV files.
        rgb_scale_dn: Linear reflectance DN divisor for True-Color RGB display.
        nir_scale_dn: Linear reflectance DN divisor for NIR False-Color display.
        overwrite: When ``False``, raises ``FileExistsError`` if ``output_path`` exists.

    Returns:
        Written ``Path``.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is ``False``.
        FileNotFoundError: If any input CSV, ``data_dir``, or the GeoTIFF patch is missing.
        ValueError: If ``sample_id`` is missing or true labels disagree across CSVs.
    """
    out_path = _check_overwrite(output_path, overwrite=overwrite)
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {root}")

    rgb_rows = {r["sample_id"]: r for r in load_predictions_csv(Path(rgb_predictions_csv))}
    ms_rows = {r["sample_id"]: r for r in load_predictions_csv(Path(ms_predictions_csv))}
    split_meta = _load_split_spatial_meta(split_csv)

    for label, mapping in (("RGB CSV", rgb_rows), ("MS CSV", ms_rows), ("split CSV", split_meta)):
        if sample_id not in mapping:
            raise ValueError(f"sample_id {sample_id!r} not found in {label}.")

    r_rgb = rgb_rows[sample_id]
    r_ms = ms_rows[sample_id]
    s_meta = split_meta[sample_id]
    if r_rgb["true_label"] != r_ms["true_label"] or r_rgb["true_label"] != s_meta["label"]:
        raise ValueError(
            f"True label mismatch for {sample_id!r}: split={s_meta['label']!r}, "
            f"rgb={r_rgb['true_label']!r}, ms={r_ms['true_label']!r}."
        )

    patch_path = root / r_rgb["rel_path"]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        rgb = read_band_composite(
            patch_path, RGB_BANDS, scale_dn=rgb_scale_dn, expected_spatial_shape=EUROSAT_PATCH_SHAPE
        )
        nir = read_band_composite(
            patch_path,
            NIR_FALSE_COLOR_BANDS,
            scale_dn=nir_scale_dn,
            expected_spatial_shape=EUROSAT_PATCH_SHAPE,
        )

    rgb_ok = r_rgb["pred_label"] == r_rgb["true_label"]
    ms_ok = r_ms["pred_label"] == r_ms["true_label"]
    block_id = s_meta["spatial_group"]

    fig = Figure(figsize=(10.2, 5.2), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)

    axes[0].imshow(rgb)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].set_title(
        f"True-Color RGB (B04/B03/B02)\n"
        f"RGB CNN: {r_rgb['pred_label']} ({r_rgb['pred_confidence'] * 100.0:.1f}%) "
        f"\u2014 {'CORRECT' if rgb_ok else 'WRONG'}",
        fontsize=10.2,
        fontweight="bold",
        color=_COLOR_GREEN if rgb_ok else _COLOR_VERMILION,
        pad=10,
    )

    axes[1].imshow(nir)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    axes[1].set_title(
        f"NIR False-Color (B08/B04/B03)\n"
        f"13-Band CNN: {r_ms['pred_label']} ({r_ms['pred_confidence'] * 100.0:.1f}%) "
        f"\u2014 {'CORRECT' if ms_ok else 'WRONG'}",
        fontsize=10.2,
        fontweight="bold",
        color=_COLOR_GREEN if ms_ok else _COLOR_VERMILION,
        pad=10,
    )

    fig.suptitle(
        f"{Path(r_rgb['rel_path']).name}  (block {block_id})  \u2014  True class: {r_rgb['true_label']}",
        fontsize=11.6,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.018,
        f"{COPERNICUS_ATTRIBUTION}  |  Stretch: RGB 0\u2013{rgb_scale_dn:g} DN, "
        f"NIR 0\u2013{nir_scale_dn:g} DN  |  NIR shown for visual contrast",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#444444",
    )
    fig.subplots_adjust(left=0.04, right=0.96, top=0.80, bottom=0.075, wspace=0.10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def plot_spatial_block_error_map(
    split_csv: Path,
    rgb_prediction_csvs: Sequence[Path],
    ms_prediction_csvs: Sequence[Path],
    output_path: Path,
    *,
    highlight_block: str = "EPSG:32633_26_181",
    overwrite: bool = False,
) -> Path:
    """Plot a 2-panel WGS 84 map of unseen 25 km test blocks colored by CNN error rate.

    Args:
        split_csv: Path to the spatial split CSV with ``sample_id``, ``crs``,
            ``centroid_x``, ``centroid_y``, and ``spatial_group``.
        rgb_prediction_csvs: Non-empty sequence of RGB spatial ``test_predictions.csv`` paths.
        ms_prediction_csvs: Non-empty sequence of MS spatial ``test_predictions.csv`` paths
            matching ``len(rgb_prediction_csvs)``.
        output_path: Destination ``.png`` path.
        highlight_block: Optional ``spatial_group`` ID to call out on both panels.
        overwrite: When ``False``, raises ``FileExistsError`` if ``output_path`` exists.

    Returns:
        Written ``Path``.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is ``False``.
        FileNotFoundError: If any input CSV is missing.
        ValueError: If CSV sequences are empty/mismatched or ``sample_id`` sets disagree.
    """
    out_path = _check_overwrite(output_path, overwrite=overwrite)
    if (
        isinstance(rgb_prediction_csvs, (str, bytes))
        or isinstance(ms_prediction_csvs, (str, bytes))
        or not rgb_prediction_csvs
        or len(rgb_prediction_csvs) != len(ms_prediction_csvs)
    ):
        raise ValueError(
            "rgb_prediction_csvs and ms_prediction_csvs must be non-empty sequences of equal length."
        )

    split_meta = _load_split_spatial_meta(split_csv)
    rgb_runs = [{r["sample_id"]: r for r in load_predictions_csv(Path(p))} for p in rgb_prediction_csvs]
    ms_runs = [{r["sample_id"]: r for r in load_predictions_csv(Path(p))} for p in ms_prediction_csvs]

    ref_ids = set(rgb_runs[0].keys())
    for run in [*rgb_runs[1:], *ms_runs]:
        if set(run.keys()) != ref_ids:
            raise ValueError("All prediction CSVs must contain identical sample_id sets.")

    ids = sorted(ref_ids)
    for sid in ids:
        if sid not in split_meta:
            raise ValueError(f"sample_id {sid!r} not found in {split_csv}.")

    # Transform native UTM centroids to WGS 84 lon/lat grouped by CRS.
    by_crs: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for idx, sid in enumerate(ids):
        m = split_meta[sid]
        by_crs[m["crs"]].append((idx, m["centroid_x"], m["centroid_y"]))

    lons = np.empty(len(ids), dtype=np.float64)
    lats = np.empty(len(ids), dtype=np.float64)
    for crs_str, entries in by_crs.items():
        xs = [e[1] for e in entries]
        ys = [e[2] for e in entries]
        tlon, tlat = warp_transform(crs_str, "EPSG:4326", xs, ys)
        for (idx, _, _), lo, la in zip(entries, tlon, tlat):
            lons[idx] = float(lo)
            lats[idx] = float(la)

    block_indices: dict[str, list[int]] = defaultdict(list)
    for idx, sid in enumerate(ids):
        block_indices[split_meta[sid]["spatial_group"]].append(idx)

    rgb_err_sample = np.mean(
        [
            np.array([0.0 if run[sid]["pred_idx"] == run[sid]["true_idx"] else 1.0 for sid in ids])
            for run in rgb_runs
        ],
        axis=0,
    )
    ms_err_sample = np.mean(
        [
            np.array([0.0 if run[sid]["pred_idx"] == run[sid]["true_idx"] else 1.0 for sid in ids])
            for run in ms_runs
        ],
        axis=0,
    )

    blocks = sorted(block_indices.keys())
    b_lon = np.array([float(lons[block_indices[b]].mean()) for b in blocks])
    b_lat = np.array([float(lats[block_indices[b]].mean()) for b in blocks])
    b_n = np.array([len(block_indices[b]) for b in blocks], dtype=np.int64)
    b_rgb_err = np.array([100.0 * float(rgb_err_sample[block_indices[b]].mean()) for b in blocks])
    b_ms_err = np.array([100.0 * float(ms_err_sample[block_indices[b]].mean()) for b in blocks])

    vmax = max(60.0, float(math.ceil(max(b_rgb_err.max(), b_ms_err.max()) / 10.0) * 10.0))
    sizes = 18.0 + 2.2 * b_n
    n_seeds = len(rgb_runs)
    seed_note = f"{n_seeds}-seed mean" if n_seeds > 1 else "single seed"

    fig = Figure(figsize=(13.8, 6.0), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)

    panel_specs = [
        (axes[0], b_rgb_err, f"RGB CNN ({seed_note})\nOverall error: {100.0 * rgb_err_sample.mean():.1f}%"),
        (axes[1], b_ms_err, f"13-Band MS CNN ({seed_note})\nOverall error: {100.0 * ms_err_sample.mean():.1f}%"),
    ]
    sc_last = None
    for ax, err_vals, panel_title in panel_specs:
        # Plot lowest-error blocks first so high-error blocks are always visible on top.
        order = np.argsort(err_vals)
        sc_last = ax.scatter(
            b_lon[order],
            b_lat[order],
            c=err_vals[order],
            s=sizes[order],
            cmap="YlOrRd",
            vmin=0.0,
            vmax=vmax,
            alpha=0.88,
            edgecolors="#333333",
            linewidths=0.45,
        )
        if highlight_block in block_indices:
            h_idx = blocks.index(highlight_block)
            ax.scatter(
                [b_lon[h_idx]],
                [b_lat[h_idx]],
                s=[sizes[h_idx] + 35.0],
                facecolors="none",
                edgecolors="#000000",
                linewidths=1.4,
                zorder=5,
            )
            ax.annotate(
                f"{highlight_block}\n(n={int(b_n[h_idx])}, err={err_vals[h_idx]:.1f}%)",
                xy=(b_lon[h_idx], b_lat[h_idx]),
                xytext=(b_lon[h_idx] + 6.5, b_lat[h_idx] + 9.0),
                fontsize=7.8,
                fontweight="bold",
                ha="left",
                va="bottom",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#333333", "alpha": 0.92},
                arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.0, "shrinkA": 2, "shrinkB": 5},
                zorder=6,
            )
        ax.set_title(panel_title, fontsize=10.4, pad=8)
        ax.set_xlabel("Longitude (\u00b0E, WGS 84)", fontsize=9.4)
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Latitude (\u00b0N, WGS 84)", fontsize=9.4)
    size_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#CCCCCC",
            markeredgecolor="#333333",
            markersize=math.sqrt(18.0 + 2.2 * n_val),
            label=f"n = {n_val}",
        )
        for n_val in (5, 25, 100)
    ]
    axes[0].legend(
        handles=size_handles,
        title="Patches / block",
        loc="upper left",
        fontsize=8.0,
        title_fontsize=8.2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
    )

    fig.subplots_adjust(left=0.06, right=0.89, top=0.81, bottom=0.14, wspace=0.10)
    cbar_ax = fig.add_axes([0.91, 0.14, 0.018, 0.67])
    cbar = fig.colorbar(sc_last, cax=cbar_ax)
    cbar.set_label("Mean Block Error Rate (%)", fontsize=9.4)

    fig.suptitle(
        f"Unseen 25 km Test Blocks ({len(blocks)} blocks, N={len(ids):,} patches): Error Rate by Location",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.02,
        "Dot size scales with patch count per block; color shows mean classification error rate across seeds. "
        "Highlighted block drives most RGB PermanentCrop \u2192 River errors.",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#444444",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def plot_band_ablation_spatial(
    summary: Mapping[str, Any],
    output_path: Path,
    *,
    y_min: float = 0.88,
    y_max: float = 1.00,
    overwrite: bool = False,
) -> Path:
    """Plot spatial 25 km CNN band-ablation Accuracy and Macro F1 across band subsets.

    Compares ``RGB (3)``, ``RGB + NIR (4)``, ``No Atmos (10)``, and ``All MS (13)``
    on ``spatial_utm25km_v1.csv`` with multi-seed mean bars and ``± 1 SD`` error bars.

    Args:
        summary: Parsed dictionary loaded from ``results/test_summary.json``.
        output_path: Destination ``.png`` path.
        y_min: Lower y-axis limit (must satisfy ``0.0 <= y_min < y_max <= 1.1``).
        y_max: Upper y-axis limit.
        overwrite: When ``False``, raises ``FileExistsError`` if ``output_path`` exists.

    Returns:
        Written ``Path``.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is ``False``.
        ValueError: If y-limits are invalid or required spatial CNN groups are missing.
    """
    out_path = _check_overwrite(output_path, overwrite=overwrite)
    if (
        isinstance(y_min, bool)
        or isinstance(y_max, bool)
        or not math.isfinite(float(y_min))
        or not math.isfinite(float(y_max))
        or not (0.0 <= float(y_min) < float(y_max) <= 1.1)
    ):
        raise ValueError(f"Invalid y-axis bounds: y_min={y_min!r}, y_max={y_max!r}.")

    groups = summary.get("groups")
    if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes)):
        raise ValueError("summary must contain a 'groups' list.")

    arm_specs = [
        ("RGB\n(3 bands)\nB04, B03, B02", "rgb"),
        ("RGB + NIR\n(4 bands)\n+ B08", "4b"),
        ("No Atmos\n(10 bands)\nexcl. B01, B09, B10", "10b"),
        ("All MS\n(13 bands)\nB01–B12, B8A", "ms"),
    ]

    acc_means: list[float] = []
    acc_stds: list[float | None] = []
    f1_means: list[float] = []
    f1_stds: list[float | None] = []
    labels: list[str] = []
    seed_notes: list[str] = []
    num_samples: int | None = None

    for label, band_set in arm_specs:
        grp = _lookup_group(
            groups,
            model_family="cnn",
            model_type="eurosat_cnn",
            band_set=band_set,
            split_name=_SPATIAL_SPLIT_NAME,
        )
        grp_samples = int(grp["num_samples"])
        if num_samples is None:
            num_samples = grp_samples
        elif grp_samples != num_samples:
            raise ValueError(
                f"Mismatched num_samples across band-ablation groups: expected {num_samples}, "
                f"got {grp_samples} for {grp.get('group_id')}."
            )
        a_mean, a_std, a_n = _metric_mean_std(grp, "accuracy")
        f_mean, f_std, _ = _metric_mean_std(grp, "macro_f1")
        acc_means.append(a_mean)
        acc_stds.append(a_std)
        f1_means.append(f_mean)
        f1_stds.append(f_std)
        labels.append(label)
        note = _format_group_seed_summary(grp, a_n)
        if note not in seed_notes:
            seed_notes.append(note)

    fig = Figure(figsize=(8.6, 5.2), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.subplots(1, 1)

    x = np.arange(len(arm_specs))
    bar_w = 0.34
    bars_acc = ax.bar(
        x - bar_w / 2.0,
        acc_means,
        width=bar_w,
        color=_COLOR_BLUE,
        edgecolor="#222222",
        linewidth=0.6,
        label="Accuracy",
    )
    bars_f1 = ax.bar(
        x + bar_w / 2.0,
        f1_means,
        width=bar_w,
        color=_COLOR_ORANGE,
        edgecolor="#222222",
        linewidth=0.6,
        label="Macro F1",
    )

    for bars, means, stds in ((bars_acc, acc_means, acc_stds), (bars_f1, f1_means, f1_stds)):
        for bar, mean, std in zip(bars, means, stds):
            cx = bar.get_x() + bar.get_width() / 2.0
            err = 0.0
            if std is not None:
                err = std
                ax.errorbar(
                    [cx],
                    [mean],
                    yerr=[std],
                    fmt="none",
                    ecolor="#222222",
                    elinewidth=1.0,
                    capsize=3.5,
                    zorder=4,
                )
            ax.text(
                cx,
                mean + err + 0.0025,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(float(y_min), float(y_max))
    ax.set_ylabel(f"Test Score (truncated axis: {y_min:.2f}\u2013{y_max:.2f})", fontsize=9.2)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, fontsize=8.8)

    seed_summary = ", ".join(seed_notes)
    fig.suptitle(
        f"Band Ablation on Unseen 25 km Blocks (EuroSAT CNN, N = {num_samples:,})",
        fontsize=11.8,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.015,
        f"Mean \u00b1 1 sample SD {seed_summary}. All arms share identical architecture, training settings, and spatial split.",
        ha="center",
        fontsize=7.8,
        color="#444444",
    )
    fig.subplots_adjust(left=0.10, right=0.97, top=0.87, bottom=0.20)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def generate_report_figures(
    summary_path: Path,
    runs_dir: Path,
    data_dir: Path,
    output_dir: Path,
    *,
    representative_run_id: str = "cnn_ms_stratified_seed42",
    rgb_spatial_run_id: str = "cnn_rgb_spatial_seed42",
    ms_spatial_run_id: str = "cnn_ms_spatial_seed42",
    include_hero_and_map: bool = False,
    include_ablation: bool = False,
    split_csv: Path | None = None,
    spatial_seeds: Sequence[int] = (42, 43, 44),
    overwrite: bool = False,
) -> dict[str, Path]:
    """Generate frozen-results comparison, sample-prediction, and optional extra figures.

    Validates all required input files and checks ``overwrite`` against all target
    output paths before writing any figure.

    Args:
        summary_path: Path to ``results/test_summary.json``.
        runs_dir: Path to ``results/runs`` containing the frozen CNN run directories.
        data_dir: Root directory containing the 13-band EuroSAT GeoTIFF patches.
        output_dir: Destination directory for the generated PNG figures.
        representative_run_id: Run directory under ``runs_dir`` for representative samples.
        rgb_spatial_run_id: Run directory under ``runs_dir`` for spatial RGB predictions.
        ms_spatial_run_id: Run directory under ``runs_dir`` for spatial MS predictions.
        include_hero_and_map: When ``True``, also render ``hero_crop_vs_river.png`` and
            ``spatial_block_error_map.png`` (requires ``split_csv``).
        include_ablation: When ``True``, also render ``band_ablation_spatial.png``
            (requires ``4b`` and ``10b`` spatial CNN groups in ``summary_path``).
        split_csv: Optional path to the spatial split CSV used when ``include_hero_and_map=True``.
        spatial_seeds: Seed sequence used for ``spatial_block_error_map.png``.
        overwrite: When ``False``, raises ``FileExistsError`` if any output PNG exists.

    Returns:
        Dictionary mapping figure key to its written ``Path``.

    Raises:
        FileNotFoundError: If any required input file or directory is missing.
        FileExistsError: If any output PNG exists and ``overwrite`` is ``False``.
        ValueError: If summary JSON or predictions CSVs fail validation.
    """
    summary_file = Path(summary_path)
    runs_root = Path(runs_dir)
    data_root = Path(data_dir)
    out_root = Path(output_dir)

    rep_csv = runs_root / representative_run_id / "test_predictions.csv"
    rgb_spatial_csv = runs_root / rgb_spatial_run_id / "test_predictions.csv"
    ms_spatial_csv = runs_root / ms_spatial_run_id / "test_predictions.csv"

    for req_file in (summary_file, rep_csv, rgb_spatial_csv, ms_spatial_csv):
        if not req_file.is_file():
            raise FileNotFoundError(f"Required input file not found: {req_file}")
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {data_root}")

    outputs = {
        "model_comparison": out_root / "model_comparison_test.png",
        "per_class_f1_delta": out_root / "per_class_f1_delta_test.png",
        "representative_predictions": out_root / "representative_predictions_test.png",
        "rgb_vs_ms_disagreements": out_root / "rgb_vs_ms_disagreements_test.png",
    }
    if include_hero_and_map:
        if split_csv is None:
            raise ValueError("split_csv must be provided when include_hero_and_map=True.")
        split_file = Path(split_csv)
        if not split_file.is_file():
            raise FileNotFoundError(f"Split CSV not found: {split_file}")
        rgb_seed_csvs = [runs_root / f"cnn_rgb_spatial_seed{s}" / "test_predictions.csv" for s in spatial_seeds]
        ms_seed_csvs = [runs_root / f"cnn_ms_spatial_seed{s}" / "test_predictions.csv" for s in spatial_seeds]
        for req in (*rgb_seed_csvs, *ms_seed_csvs):
            if not req.is_file():
                raise FileNotFoundError(f"Required spatial prediction CSV not found: {req}")
        outputs["hero_crop_vs_river"] = out_root / "hero_crop_vs_river.png"
        outputs["spatial_block_error_map"] = out_root / "spatial_block_error_map.png"
    if include_ablation:
        outputs["band_ablation_spatial"] = out_root / "band_ablation_spatial.png"

    for out_file in outputs.values():
        _check_overwrite(out_file, overwrite=overwrite)

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    plot_model_comparison(summary, outputs["model_comparison"], overwrite=overwrite)
    plot_per_class_f1_delta(summary, outputs["per_class_f1_delta"], overwrite=overwrite)
    plot_representative_predictions(
        rep_csv,
        data_root,
        outputs["representative_predictions"],
        overwrite=overwrite,
    )
    plot_rgb_vs_ms_disagreements(
        rgb_spatial_csv,
        ms_spatial_csv,
        data_root,
        outputs["rgb_vs_ms_disagreements"],
        overwrite=overwrite,
    )
    if include_hero_and_map:
        plot_hero_crop_vs_river(
            rgb_spatial_csv,
            ms_spatial_csv,
            Path(split_csv),  # type: ignore[arg-type]
            data_root,
            outputs["hero_crop_vs_river"],
            overwrite=overwrite,
        )
        plot_spatial_block_error_map(
            Path(split_csv),  # type: ignore[arg-type]
            [runs_root / f"cnn_rgb_spatial_seed{s}" / "test_predictions.csv" for s in spatial_seeds],
            [runs_root / f"cnn_ms_spatial_seed{s}" / "test_predictions.csv" for s in spatial_seeds],
            outputs["spatial_block_error_map"],
            overwrite=overwrite,
        )
    if include_ablation:
        plot_band_ablation_spatial(
            summary,
            outputs["band_ablation_spatial"],
            overwrite=overwrite,
        )
    return outputs


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m earthvision.visualize``."""
    parser = argparse.ArgumentParser(
        description="Generate RGB vs multispectral comparison figures from frozen test results.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/test_summary.json"),
        help="Path to aggregated test summary JSON (default: results/test_summary.json).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("results/runs"),
        help="Path to runs directory containing test_predictions.csv files (default: results/runs).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/EuroSAT_MS"),
        help="Path to EuroSAT multispectral GeoTIFF directory (default: data/raw/EuroSAT_MS).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/figures"),
        help="Destination directory for generated PNG figures (default: results/figures).",
    )
    parser.add_argument(
        "--representative-run-id",
        type=str,
        default="cnn_ms_stratified_seed42",
        help="Run ID under --runs-dir for representative test samples (default: cnn_ms_stratified_seed42).",
    )
    parser.add_argument(
        "--rgb-spatial-run-id",
        type=str,
        default="cnn_rgb_spatial_seed42",
        help="Run ID under --runs-dir for spatial RGB disagreement CSV (default: cnn_rgb_spatial_seed42).",
    )
    parser.add_argument(
        "--ms-spatial-run-id",
        type=str,
        default="cnn_ms_spatial_seed42",
        help="Run ID under --runs-dir for spatial MS disagreement CSV (default: cnn_ms_spatial_seed42).",
    )
    parser.add_argument(
        "--include-hero-and-map",
        action="store_true",
        help="Also generate hero_crop_vs_river.png and spatial_block_error_map.png.",
    )
    parser.add_argument(
        "--include-ablation",
        action="store_true",
        help="Also generate band_ablation_spatial.png (requires 4b and 10b spatial CNN groups).",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=Path("data/splits/spatial_utm25km_v1.csv"),
        help="Path to spatial split CSV used with --include-hero-and-map.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing figure files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m earthvision.visualize``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    outputs = generate_report_figures(
        args.summary,
        args.runs_dir,
        args.data_dir,
        args.output_dir,
        representative_run_id=args.representative_run_id,
        rgb_spatial_run_id=args.rgb_spatial_run_id,
        ms_spatial_run_id=args.ms_spatial_run_id,
        include_hero_and_map=args.include_hero_and_map,
        include_ablation=args.include_ablation,
        split_csv=args.split_csv if args.include_hero_and_map else None,
        overwrite=args.overwrite,
    )
    for key, out_path in outputs.items():
        print(f"Wrote {key}: {out_path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
