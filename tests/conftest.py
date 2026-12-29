"""Shared pytest fixtures and synthetic GeoTIFF helpers for EarthVision tests."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine, from_origin

from earthvision.splits import ALL_BANDS, CLASS_NAMES, CLASS_TO_IDX, SampleRecord


def write_synthetic_geotiff(
    path: Path,
    data: np.ndarray,
    *,
    crs: str | None = "EPSG:32632",
    transform: Affine | None = None,
) -> Path:
    """Write a synthetic ``(C, H, W)`` GeoTIFF file for unit tests."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if data.ndim != 3:
        raise ValueError(f"Expected (C, H, W) array, got shape {data.shape}.")
    count, height, width = data.shape
    if transform is None:
        transform = from_origin(500_000.0, 5_000_000.0, 10.0, 10.0)

    profile: dict[str, object] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": data.dtype,
        "transform": transform,
    }
    if crs is not None:
        profile["crs"] = crs

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path


@pytest.fixture
def geotiff_writer() -> Callable[..., Path]:
    """Return a helper that writes synthetic ``(C, H, W)`` GeoTIFF patches."""
    return write_synthetic_geotiff


@pytest.fixture
def make_banded_patch_array() -> Callable[[int, int, int, int], np.ndarray]:
    """Return a factory creating deterministic ``(C, H, W)`` uint16 arrays with band-specific values."""

    def _factory(
        num_bands: int = len(ALL_BANDS),
        height: int = 8,
        width: int = 8,
        offset: int = 0,
    ) -> np.ndarray:
        bands = np.arange(num_bands, dtype=np.uint16)[:, None, None] * np.uint16(1000)
        rows = np.arange(height, dtype=np.uint16)[None, :, None] * np.uint16(20)
        cols = np.arange(width, dtype=np.uint16)[None, None, :]
        return (bands + rows + cols + np.uint16(offset)).astype(np.uint16)

    return _factory


def _build_synthetic_record(
    sample_idx: int,
    label: str,
    *,
    split: str = "unassigned",
    crs: str = "EPSG:32632",
    centroid_x: float = 500_040.0,
    centroid_y: float = 4_999_960.0,
    spatial_group: str | None = None,
) -> SampleRecord:
    """Create a deterministic ``SampleRecord`` for unit tests."""
    stem = f"{label}/{label}_{sample_idx}"
    group = spatial_group if spatial_group is not None else f"{crs}_{sample_idx}"
    return SampleRecord(
        sample_id=stem,
        rel_path=f"{stem}.tif",
        label=label,
        label_idx=CLASS_TO_IDX[label],
        split=split,
        crs=crs,
        centroid_x=centroid_x,
        centroid_y=centroid_y,
        spatial_group=group,
    )


@pytest.fixture
def record_factory() -> Callable[..., SampleRecord]:
    """Return a factory creating deterministic ``SampleRecord`` objects."""
    return _build_synthetic_record


@pytest.fixture
def class_dirs_creator() -> Callable[[Path], None]:
    """Return a helper creating all 10 EuroSAT class directories under a root path."""

    def _create(data_root: Path) -> None:
        for cls_name in CLASS_NAMES:
            (data_root / cls_name).mkdir(parents=True, exist_ok=True)

    return _create
