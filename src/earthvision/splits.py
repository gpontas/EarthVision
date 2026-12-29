"""Split generation, validation, and leakage-guarded loading for EuroSAT."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Literal, Sequence

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import KDTree

logger = logging.getLogger(__name__)

ALL_BANDS: tuple[str, ...] = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B09",
    "B10",
    "B11",
    "B12",
    "B8A",
)
BAND_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(ALL_BANDS)}
RGB_BANDS: tuple[str, ...] = ("B04", "B03", "B02")

CLASS_NAMES: tuple[str, ...] = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")
SPLIT_CSV_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "rel_path",
    "label",
    "label_idx",
    "split",
    "crs",
    "centroid_x",
    "centroid_y",
    "spatial_group",
)

_WGS84_A_M = 6378137.0
_WGS84_E2 = 6.69437999014e-3
PROXIMITY_THRESHOLDS_M: tuple[float, float, float] = (640.0, 1000.0, 5000.0)


@dataclass(frozen=True)
class SampleRecord:
    """Metadata and split assignment for a single EuroSAT patch.

    Attributes:
        sample_id: Unique patch identifier (POSIX relative stem, e.g. ``AnnualCrop/AnnualCrop_1``).
        rel_path: POSIX relative path from dataset root to the ``.tif`` patch.
        label: Class folder name from ``CLASS_NAMES``.
        label_idx: Integer class index in ``0..len(CLASS_NAMES)-1``.
        split: Split assignment (``"train"``, ``"val"``, ``"test"``, or ``"unassigned"`` before splitting).
        crs: Coordinate reference system string (e.g. ``"EPSG:32635"``).
        centroid_x: Patch centroid x coordinate in native CRS units (meters for UTM).
        centroid_y: Patch centroid y coordinate in native CRS units (meters for UTM).
        spatial_group: Spatial grid block identifier derived from CRS and centroid coordinates.
    """

    sample_id: str
    rel_path: str
    label: str
    label_idx: int
    split: str
    crs: str
    centroid_x: float
    centroid_y: float
    spatial_group: str


def resolve_band_indices(bands: Sequence[str]) -> tuple[int, ...]:
    """Validate requested Sentinel-2 band names and map them to 0-based GeoTIFF channel indices.

    Args:
        bands: Non-empty sequence of distinct band names from ``ALL_BANDS`` (e.g. ``("B04", "B03", "B02")``).

    Returns:
        Tuple of 0-based integer channel indices in the exact order requested.

    Raises:
        ValueError: If ``bands`` is a string, empty, contains unknown names, or has duplicates.
    """
    if isinstance(bands, (str, bytes)):
        raise ValueError("bands must be a sequence of band names, not a string or bytes.")
    band_list = list(bands)
    if not band_list:
        raise ValueError("bands must not be empty.")
    unknown = [b for b in band_list if b not in BAND_TO_INDEX]
    if unknown:
        raise ValueError(f"Unknown band name(s): {unknown}. Expected a subset of {ALL_BANDS}.")
    if len(set(band_list)) != len(band_list):
        raise ValueError(f"Duplicate band names are not allowed: {band_list}.")
    return tuple(BAND_TO_INDEX[b] for b in band_list)


def _read_patch_record(args: tuple[Path, str, Path, float]) -> SampleRecord:
    data_root, label, fpath, block_size_m = args
    rel_path = fpath.relative_to(data_root).as_posix()
    sample_id = fpath.relative_to(data_root).with_suffix("").as_posix()
    with rasterio.open(fpath) as src:
        if src.count != len(ALL_BANDS):
            raise ValueError(
                f"Expected {len(ALL_BANDS)} bands in {fpath}, found {src.count}."
            )
        if src.crs is None:
            raise ValueError(f"Missing CRS in georeferenced file {fpath}.")
        crs_str = str(src.crs)
        bounds = src.bounds
        cx = (bounds.left + bounds.right) / 2.0
        cy = (bounds.bottom + bounds.top) / 2.0
    gx = math.floor(cx / block_size_m)
    gy = math.floor(cy / block_size_m)
    spatial_group = f"{crs_str}_{gx}_{gy}"
    return SampleRecord(
        sample_id=sample_id,
        rel_path=rel_path,
        label=label,
        label_idx=CLASS_TO_IDX[label],
        split="unassigned",
        crs=crs_str,
        centroid_x=float(cx),
        centroid_y=float(cy),
        spatial_group=spatial_group,
    )


def discover_eurosat_records(
    data_root: Path,
    block_size_m: float = 25_000.0,
    max_workers: int = 8,
) -> list[SampleRecord]:
    """Scan a EuroSAT multispectral directory and extract patch metadata.

    Args:
        data_root: Directory containing one subfolder per class in ``CLASS_NAMES``.
        block_size_m: Spatial grid block width in native CRS units (meters for UTM), must be > 0.
        max_workers: Number of threads used to read GeoTIFF headers, must be >= 1.

    Returns:
        List of ``SampleRecord`` objects sorted deterministically by POSIX ``rel_path``.

    Raises:
        FileNotFoundError: If ``data_root`` or any expected class folder is missing.
        ValueError: If parameters are invalid, a class folder has no ``.tif`` files,
            a patch lacks CRS metadata, or a patch does not have 13 bands.
    """
    data_root = Path(data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {data_root}")
    if block_size_m <= 0:
        raise ValueError(f"block_size_m must be positive, got {block_size_m}.")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}.")

    tasks: list[tuple[Path, str, Path, float]] = []
    for label in CLASS_NAMES:
        cls_dir = data_root / label
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        tifs = sorted(cls_dir.glob("*.tif"), key=lambda p: p.as_posix())
        if not tifs:
            raise ValueError(f"No .tif files found in class directory: {cls_dir}")
        for fpath in tifs:
            tasks.append((data_root, label, fpath, block_size_m))

    tasks.sort(key=lambda t: t[2].relative_to(data_root).as_posix())
    logger.info("Reading spatial metadata for %d GeoTIFF patches under %s", len(tasks), data_root)

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                records = list(executor.map(_read_patch_record, tasks))
        else:
            records = [_read_patch_record(t) for t in tasks]

    records.sort(key=lambda r: r.rel_path)
    return records


def _with_split(record: SampleRecord, split: str) -> SampleRecord:
    return SampleRecord(
        sample_id=record.sample_id,
        rel_path=record.rel_path,
        label=record.label,
        label_idx=record.label_idx,
        split=split,
        crs=record.crs,
        centroid_x=record.centroid_x,
        centroid_y=record.centroid_y,
        spatial_group=record.spatial_group,
    )


def _check_input_records_unique(records: Sequence[SampleRecord]) -> list[SampleRecord]:
    if not records:
        raise ValueError("records must not be empty.")
    sorted_records = sorted(records, key=lambda r: r.rel_path)
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for r in sorted_records:
        if r.label not in CLASS_TO_IDX or r.label_idx != CLASS_TO_IDX[r.label]:
            raise ValueError(f"Invalid label/label_idx pair in record {r.sample_id}: {r.label!r}/{r.label_idx}.")
        if r.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id: {r.sample_id}")
        if r.rel_path in seen_paths:
            raise ValueError(f"Duplicate rel_path: {r.rel_path}")
        seen_ids.add(r.sample_id)
        seen_paths.add(r.rel_path)
    return sorted_records


def make_stratified_random_split(
    records: Sequence[SampleRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> list[SampleRecord]:
    """Create a deterministic stratified random train/val/test split.

    Args:
        records: Non-empty sequence of unique ``SampleRecord`` items.
        train_ratio: Fraction assigned to training split (0 < ratio < 1).
        val_ratio: Fraction assigned to validation split (0 < ratio < 1).
        test_ratio: Fraction assigned to test split (0 < ratio < 1).
        seed: Random seed passed to ``train_test_split``.

    Returns:
        New list of ``SampleRecord`` objects sorted by ``rel_path`` with assigned splits.

    Raises:
        ValueError: If records are invalid/duplicated or ratios do not sum to 1.0.
    """
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios must be strictly positive.")
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}."
        )

    ordered = _check_input_records_unique(records)
    indices = np.arange(len(ordered))
    labels = np.array([r.label_idx for r in ordered], dtype=np.int64)

    train_idx, holdout_idx = train_test_split(
        indices,
        train_size=train_ratio,
        stratify=labels,
        random_state=seed,
    )
    holdout_labels = labels[holdout_idx]
    val_share_of_holdout = val_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        holdout_idx,
        train_size=val_share_of_holdout,
        stratify=holdout_labels,
        random_state=seed,
    )

    assignments: dict[int, str] = {}
    for i in train_idx:
        assignments[int(i)] = "train"
    for i in val_idx:
        assignments[int(i)] = "val"
    for i in test_idx:
        assignments[int(i)] = "test"

    result = [_with_split(r, assignments[idx]) for idx, r in enumerate(ordered)]
    validate_split_records(result, require_disjoint_groups=False)
    return result


def make_spatial_group_split(
    records: Sequence[SampleRecord],
    n_outer_splits: int = 20,
    train_folds: Sequence[int] = tuple(range(14)),
    holdout_splits: int = 2,
    seed: int = 42,
    class_ratio_tolerance: float = 0.05,
) -> list[SampleRecord]:
    """Create a two-stage spatially grouped train/val/test split with zero group overlap.

    Stage 1 partitions spatial groups into ``n_outer_splits`` folds via
    ``StratifiedGroupKFold``, assigning ``train_folds`` to ``"train"`` and the remaining
    folds to a holdout pool. Stage 2 partitions the holdout groups into ``"val"`` and
    ``"test"`` via a second ``StratifiedGroupKFold(n_splits=2)`` so val/test class balance
    is explicitly optimized.

    Args:
        records: Non-empty sequence of unique ``SampleRecord`` items with non-empty ``spatial_group``.
        n_outer_splits: Number of outer folds (must be >= 3).
        train_folds: Fold indices in ``0..n_outer_splits-1`` assigned to ``"train"``.
        holdout_splits: Number of folds for splitting holdout into ``"val"`` and ``"test"`` (must be 2).
        seed: Random seed passed to ``StratifiedGroupKFold(..., shuffle=True)``.
        class_ratio_tolerance: Maximum allowed absolute deviation per class from expected split fractions.

    Returns:
        New list of ``SampleRecord`` objects sorted by ``rel_path`` with assigned splits.

    Raises:
        ValueError: If parameters are invalid, any spatial group overlaps across splits,
            any class is missing from a split, or any class share violates ``class_ratio_tolerance``.
    """
    if n_outer_splits < 3:
        raise ValueError(f"n_outer_splits must be >= 3, got {n_outer_splits}.")
    if holdout_splits != 2:
        raise ValueError(f"holdout_splits must be 2 for val/test splitting, got {holdout_splits}.")
    if class_ratio_tolerance <= 0.0:
        raise ValueError(f"class_ratio_tolerance must be positive, got {class_ratio_tolerance}.")

    train_fold_set = set(train_folds)
    if len(train_fold_set) != len(train_folds):
        raise ValueError(f"Duplicate fold indices in train_folds: {train_folds}.")
    if not train_fold_set or not train_fold_set.issubset(range(n_outer_splits)):
        raise ValueError(f"train_folds must be a non-empty subset of 0..{n_outer_splits - 1}.")
    if n_outer_splits - len(train_fold_set) < 2:
        raise ValueError("At least 2 outer folds must remain for val/test holdout.")

    ordered = _check_input_records_unique(records)
    if any(not r.spatial_group for r in ordered):
        raise ValueError("Every record must have a non-empty spatial_group.")

    indices = np.arange(len(ordered))
    labels = np.array([r.label_idx for r in ordered], dtype=np.int64)
    groups = np.array([r.spatial_group for r in ordered])

    outer_cv = StratifiedGroupKFold(n_splits=n_outer_splits, shuffle=True, random_state=seed)
    outer_fold_ids = np.full(len(ordered), -1, dtype=np.int64)
    for fold_idx, (_, val_part) in enumerate(outer_cv.split(indices, labels, groups)):
        outer_fold_ids[val_part] = fold_idx

    train_mask = np.isin(outer_fold_ids, list(train_fold_set))
    holdout_indices = indices[~train_mask]
    holdout_labels = labels[~train_mask]
    holdout_groups = groups[~train_mask]

    inner_cv = StratifiedGroupKFold(n_splits=holdout_splits, shuffle=True, random_state=seed)
    inner_splits = list(inner_cv.split(holdout_indices, holdout_labels, holdout_groups))
    val_rel_idx, test_rel_idx = inner_splits[0][1], inner_splits[1][1]

    assignments: dict[int, str] = {}
    for i in indices[train_mask]:
        assignments[int(i)] = "train"
    for rel_i in val_rel_idx:
        assignments[int(holdout_indices[rel_i])] = "val"
    for rel_i in test_rel_idx:
        assignments[int(holdout_indices[rel_i])] = "test"

    result = [_with_split(r, assignments[idx]) for idx, r in enumerate(ordered)]
    summary = validate_split_records(result, require_disjoint_groups=True)

    expected_train = len(train_fold_set) / float(n_outer_splits)
    expected_holdout = (1.0 - expected_train) / 2.0
    expected_by_split = {
        "train": expected_train,
        "val": expected_holdout,
        "test": expected_holdout,
    }
    present_classes = sorted({r.label for r in result})
    for cls_name in present_classes:
        for split_name in VALID_SPLITS:
            count = summary["class_counts_by_split"][split_name].get(cls_name, 0)
            if count == 0:
                raise ValueError(f"Class {cls_name!r} has 0 samples in {split_name!r} split.")
            ratio = summary["class_ratios_by_split"][split_name][cls_name]
            expected = expected_by_split[split_name]
            if abs(ratio - expected) > class_ratio_tolerance:
                raise ValueError(
                    f"Class {cls_name!r} ratio in {split_name!r} ({ratio:.4f}) deviates from "
                    f"expected {expected:.4f} by more than {class_ratio_tolerance:.4f}."
                )

    return result


def validate_split_records(
    records: Sequence[SampleRecord],
    *,
    require_disjoint_groups: bool = False,
) -> dict[str, Any]:
    """Verify integrity of a complete split assignment and return summary statistics.

    Args:
        records: Complete sequence of ``SampleRecord`` rows across train, val, and test.
        require_disjoint_groups: If True, raise ``ValueError`` if any ``spatial_group``
            appears in more than one split.

    Returns:
        Dictionary containing total count, per-split counts, class counts/ratios per split,
        and distinct spatial-group counts per split.

    Raises:
        ValueError: If records are empty, duplicated, contain invalid splits/labels,
            leave any split empty, or violate ``require_disjoint_groups``.
    """
    if not records:
        raise ValueError("Split records must not be empty.")

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    split_counts: Counter[str] = Counter()
    class_counts: dict[str, Counter[str]] = {s: Counter() for s in VALID_SPLITS}
    groups_by_split: dict[str, set[str]] = {s: set() for s in VALID_SPLITS}
    total_per_class: Counter[str] = Counter()

    for r in records:
        if r.split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {r.split!r} for sample {r.sample_id}.")
        if r.label not in CLASS_TO_IDX or r.label_idx != CLASS_TO_IDX[r.label]:
            raise ValueError(f"Invalid label/label_idx in {r.sample_id}: {r.label!r}/{r.label_idx}.")
        if r.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id across split file: {r.sample_id}")
        if r.rel_path in seen_paths:
            raise ValueError(f"Duplicate rel_path across split file: {r.rel_path}")
        seen_ids.add(r.sample_id)
        seen_paths.add(r.rel_path)

        split_counts[r.split] += 1
        class_counts[r.split][r.label] += 1
        total_per_class[r.label] += 1
        if r.spatial_group:
            groups_by_split[r.split].add(r.spatial_group)
        elif require_disjoint_groups:
            raise ValueError(f"Empty spatial_group in {r.sample_id} when disjoint groups required.")

    for s in VALID_SPLITS:
        if split_counts[s] == 0:
            raise ValueError(f"Split {s!r} is empty.")

    if require_disjoint_groups:
        for i, s1 in enumerate(VALID_SPLITS):
            for s2 in VALID_SPLITS[i + 1 :]:
                overlap = groups_by_split[s1] & groups_by_split[s2]
                if overlap:
                    sample_overlap = sorted(overlap)[:5]
                    raise ValueError(
                        f"Spatial group overlap between {s1!r} and {s2!r}: {len(overlap)} groups "
                        f"(e.g. {sample_overlap})."
                    )

    class_counts_dict = {
        s: {cls_name: int(class_counts[s][cls_name]) for cls_name in CLASS_NAMES if total_per_class[cls_name] > 0}
        for s in VALID_SPLITS
    }
    class_ratios_dict = {
        s: {
            cls_name: round(class_counts[s][cls_name] / total_per_class[cls_name], 6)
            for cls_name in CLASS_NAMES
            if total_per_class[cls_name] > 0
        }
        for s in VALID_SPLITS
    }

    return {
        "total": len(records),
        "split_counts": {s: int(split_counts[s]) for s in VALID_SPLITS},
        "class_counts_by_split": class_counts_dict,
        "class_ratios_by_split": class_ratios_dict,
        "group_counts_by_split": {s: len(groups_by_split[s]) for s in VALID_SPLITS},
    }


def save_split_csv(records: Sequence[SampleRecord], path: Path) -> None:
    """Write split records to a deterministic UTF-8 LF CSV file.

    Centroids are formatted to two decimal places (0.01 m in UTM coordinates).

    Args:
        records: Complete sequence of ``SampleRecord`` rows to serialize.
        path: Output CSV path (parent directories are created if absent).

    Returns:
        None.

    Raises:
        OSError: If the output file cannot be opened or written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: r.rel_path)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(SPLIT_CSV_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for r in ordered:
            writer.writerow(
                {
                    "sample_id": r.sample_id,
                    "rel_path": r.rel_path,
                    "label": r.label,
                    "label_idx": r.label_idx,
                    "split": r.split,
                    "crs": r.crs,
                    "centroid_x": f"{r.centroid_x:.2f}",
                    "centroid_y": f"{r.centroid_y:.2f}",
                    "spatial_group": r.spatial_group,
                }
            )


def load_split_records(
    split_csv: Path,
    split: Literal["train", "val", "test"],
    *,
    allow_test: bool = False,
    validate: bool = True,
    require_disjoint_groups: bool = False,
) -> list[SampleRecord]:
    """Load records for a single split from a frozen split CSV with test-split protection.

    Args:
        split_csv: Path to the frozen split CSV file.
        split: Target split name (``"train"``, ``"val"``, or ``"test"``).
        allow_test: Must be explicitly ``True`` when requesting ``split="test"``.
        validate: If ``True``, validates whole-CSV disjointness and class/label integrity.
        require_disjoint_groups: Passed to ``validate_split_records`` when ``validate=True``.

    Returns:
        List of ``SampleRecord`` objects belonging to ``split``, sorted by ``rel_path``.

    Raises:
        ValueError: If ``split`` is invalid, ``split == "test"`` without ``allow_test=True``,
            CSV columns do not match ``SPLIT_CSV_COLUMNS``, or validation fails.
        FileNotFoundError: If ``split_csv`` does not exist.
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}. Expected one of {VALID_SPLITS}.")
    if split == "test" and not allow_test:
        raise ValueError(
            "Test split access requires explicit allow_test=True (final evaluation only)."
        )

    split_csv = Path(split_csv)
    if not split_csv.is_file():
        raise FileNotFoundError(f"Split CSV file not found: {split_csv}")

    all_records: list[SampleRecord] = []
    with split_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != SPLIT_CSV_COLUMNS:
            raise ValueError(
                f"Unexpected columns in {split_csv}: {reader.fieldnames}; expected {list(SPLIT_CSV_COLUMNS)}."
            )
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Malformed CSV row in {split_csv}: {row}")
            all_records.append(
                SampleRecord(
                    sample_id=row["sample_id"],
                    rel_path=row["rel_path"],
                    label=row["label"],
                    label_idx=int(row["label_idx"]),
                    split=row["split"],
                    crs=row["crs"],
                    centroid_x=float(row["centroid_x"]),
                    centroid_y=float(row["centroid_y"]),
                    spatial_group=row["spatial_group"],
                )
            )

    if validate:
        validate_split_records(all_records, require_disjoint_groups=require_disjoint_groups)

    return sorted((r for r in all_records if r.split == split), key=lambda r: r.rel_path)


def _lonlat_to_ecef(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    lon = np.deg2rad(lon_deg)
    lat = np.deg2rad(lat_deg)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    nu = _WGS84_A_M / np.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    x = nu * cos_lat * np.cos(lon)
    y = nu * cos_lat * np.sin(lon)
    z = nu * (1.0 - _WGS84_E2) * sin_lat
    return np.stack((x, y, z), axis=1)


def compute_cross_split_proximity(records: Sequence[SampleRecord]) -> dict[str, Any]:
    """Compute 3D WGS 84 ECEF nearest-neighbor distances from val/test to train patches.

    Args:
        records: Complete split sequence containing ``"train"``, ``"val"``, and ``"test"`` rows
            with valid ``crs``, ``centroid_x``, and ``centroid_y`` coordinates.

    Returns:
        Dictionary with ``val_to_train`` and ``test_to_train`` distance summaries (in meters)
        plus counts and percentages within ``PROXIMITY_THRESHOLDS_M`` (640 m, 1000 m, 5000 m).

    Raises:
        ValueError: If any split (``"train"``, ``"val"``, or ``"test"``) has zero records.
    """
    by_crs: dict[str, list[tuple[int, SampleRecord]]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_crs[r.crs].append((idx, r))

    coords_ecef = np.empty((len(records), 3), dtype=np.float64)
    for crs_str, rows in by_crs.items():
        xs = [r.centroid_x for _, r in rows]
        ys = [r.centroid_y for _, r in rows]
        lons, lats = warp_transform(crs_str, "EPSG:4326", xs, ys)
        ecef = _lonlat_to_ecef(np.asarray(lons, dtype=np.float64), np.asarray(lats, dtype=np.float64))
        for (idx, _), vec in zip(rows, ecef):
            coords_ecef[idx] = vec

    train_idx = [i for i, r in enumerate(records) if r.split == "train"]
    if not train_idx:
        raise ValueError("Cannot compute cross-split proximity without train records.")
    train_tree = KDTree(coords_ecef[train_idx])

    t640, t1000, t5000 = PROXIMITY_THRESHOLDS_M
    results: dict[str, Any] = {}
    for target_split in ("val", "test"):
        target_idx = [i for i, r in enumerate(records) if r.split == target_split]
        if not target_idx:
            raise ValueError(f"Cannot compute cross-split proximity without {target_split!r} records.")
        dists_2d, _ = train_tree.query(coords_ecef[target_idx], k=1)
        dists = dists_2d[:, 0]
        n = len(dists)
        u640 = int(np.sum(dists < t640))
        u1000 = int(np.sum(dists < t1000))
        u5000 = int(np.sum(dists < t5000))
        results[f"{target_split}_to_train"] = {
            "count": n,
            "min_m": round(float(np.min(dists)), 2),
            "p05_m": round(float(np.percentile(dists, 5)), 2),
            "median_m": round(float(np.median(dists)), 2),
            "under_640m": u640,
            "under_640m_pct": round(100.0 * u640 / n, 2),
            "under_1000m": u1000,
            "under_1000m_pct": round(100.0 * u1000 / n, 2),
            "under_5000m": u5000,
            "under_5000m_pct": round(100.0 * u5000 / n, 2),
        }
    return results


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def generate_splits_from_config(config_path: Path) -> Path:
    """Generate frozen stratified-random and spatial-group splits from a JSON config.

    Args:
        config_path: Path to JSON split configuration file.

    Returns:
        Path to the written metadata JSON file.

    Raises:
        FileNotFoundError: If ``config_path`` or configured ``data_root`` does not exist.
        KeyError: If required keys are missing from the JSON config.
        ValueError: If split generation or validation fails.
    """
    config_path = Path(config_path)
    cfg = json.loads(config_path.read_text(encoding="utf-8"))

    data_root = Path(cfg["data_root"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])

    spatial_cfg = cfg["spatial_group"]
    block_size_m = float(spatial_cfg["block_size_m"])
    records = discover_eurosat_records(data_root=data_root, block_size_m=block_size_m)

    rand_cfg = cfg["stratified_random"]
    rand_records = make_stratified_random_split(
        records,
        train_ratio=float(rand_cfg["train_ratio"]),
        val_ratio=float(rand_cfg["val_ratio"]),
        test_ratio=float(rand_cfg["test_ratio"]),
        seed=seed,
    )
    rand_csv = output_dir / rand_cfg["filename"]
    save_split_csv(rand_records, rand_csv)
    rand_summary = validate_split_records(rand_records, require_disjoint_groups=False)
    rand_prox = compute_cross_split_proximity(rand_records)

    spatial_records = make_spatial_group_split(
        records,
        n_outer_splits=int(spatial_cfg["n_outer_splits"]),
        train_folds=tuple(int(x) for x in spatial_cfg["train_folds"]),
        holdout_splits=int(spatial_cfg["holdout_splits"]),
        seed=seed,
        class_ratio_tolerance=float(spatial_cfg["class_ratio_tolerance"]),
    )
    spatial_csv = output_dir / spatial_cfg["filename"]
    save_split_csv(spatial_records, spatial_csv)
    spatial_summary = validate_split_records(spatial_records, require_disjoint_groups=True)
    spatial_prox = compute_cross_split_proximity(spatial_records)

    metadata = {
        "config": cfg,
        "config_path": config_path.as_posix(),
        "command": f"python -m earthvision.splits --config {config_path.as_posix()}",
        "git_commit": _get_git_commit(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "library_versions": {
            "numpy": np.__version__,
            "rasterio": rasterio.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "csv_columns": list(SPLIT_CSV_COLUMNS),
        "splits": {
            "stratified_random": {
                "file": rand_csv.as_posix(),
                "summary": rand_summary,
                "cross_split_proximity": rand_prox,
            },
            "spatial_utm25km": {
                "file": spatial_csv.as_posix(),
                "summary": spatial_summary,
                "cross_split_proximity": spatial_prox,
            },
        },
    }

    meta_path = output_dir / cfg.get("metadata_filename", "splits_metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    logger.info("Saved splits and metadata to %s", output_dir)
    return meta_path


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point to create frozen train/val/test split CSVs and metadata.

    Args:
        argv: Optional sequence of CLI arguments (defaults to ``sys.argv[1:]``).

    Returns:
        None.

    Raises:
        SystemExit: On invalid CLI arguments.
        FileNotFoundError: If ``--config`` or configured ``data_root`` does not exist.
        ValueError: If split generation or validation fails.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Generate frozen EuroSAT train/val/test splits.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the split generation JSON configuration file.",
    )
    args = parser.parse_args(argv)
    meta_path = generate_splits_from_config(args.config)
    print(f"Wrote split metadata to {meta_path}")


if __name__ == "__main__":
    main()
