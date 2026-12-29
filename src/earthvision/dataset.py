"""PyTorch Dataset for EuroSAT multispectral GeoTIFF patches."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import repeat
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from earthvision.preprocessing import BandStandardizer, read_patch_bands
from earthvision.splits import (
    ALL_BANDS,
    CLASS_NAMES,
    CLASS_TO_IDX,
    RGB_BANDS,
    SampleRecord,
    load_split_records,
    resolve_band_indices,
)

__all__ = [
    "ALL_BANDS",
    "CLASS_NAMES",
    "CLASS_TO_IDX",
    "EuroSATDataset",
    "RGB_BANDS",
    "SampleRecord",
    "load_split_records",
    "resolve_band_indices",
]


class EuroSATDataset(Dataset[tuple[torch.Tensor, int]]):
    """Picklable PyTorch dataset reading selected spectral bands from EuroSAT GeoTIFFs.

    Never selects splits or fits normalization statistics internally; split records and a
    train-fitted ``BandStandardizer`` must be passed in explicitly.
    """

    def __init__(
        self,
        records: Sequence[SampleRecord],
        data_root: Path,
        bands: Sequence[str],
        standardizer: BandStandardizer | None = None,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        *,
        preload: bool = False,
        preload_workers: int = 1,
    ) -> None:
        """Initialize the dataset with pre-resolved split records and optional preprocessing.

        Args:
            records: Non-empty sequence of ``SampleRecord`` objects (typically from ``load_split_records``).
            data_root: Root directory containing the GeoTIFF patches referenced by ``records``.
            bands: Non-empty sequence of distinct band names from ``ALL_BANDS`` (e.g. ``RGB_BANDS`` or ``ALL_BANDS``).
            standardizer: Optional train-fitted ``BandStandardizer`` whose ``bands`` must match ``bands``.
            transform: Optional callable taking and returning a ``(C, H, W)`` ``float32`` tensor.
            preload: If ``True``, reads all patches once into a contiguous NumPy cache in their
                native GeoTIFF dtype (still returning fresh ``float32`` tensors per sample).
            preload_workers: Number of worker threads used when ``preload=True`` (``>= 1``).

        Raises:
            ValueError: If ``records`` is empty, ``bands`` is invalid, ``standardizer.bands != tuple(bands)``,
                ``preload``/``preload_workers`` are invalid, or preloaded patches differ in shape/dtype.
            FileNotFoundError: If ``data_root`` or any patch file (when preloading) does not exist.
        """
        if not records:
            raise ValueError("records must not be empty.")
        if not isinstance(preload, bool):
            raise ValueError(f"preload must be a bool, got {preload!r}.")
        if isinstance(preload_workers, bool) or not isinstance(preload_workers, int) or preload_workers < 1:
            raise ValueError(
                f"preload_workers must be a positive integer, got {preload_workers!r}."
            )

        data_root_path = Path(data_root)
        if not data_root_path.is_dir():
            raise FileNotFoundError(f"Dataset root directory does not exist: {data_root_path}")

        band_indices = resolve_band_indices(bands)
        self.bands: tuple[str, ...] = tuple(bands)
        self._rasterio_indices: tuple[int, ...] = tuple(i + 1 for i in band_indices)
        self.records: tuple[SampleRecord, ...] = tuple(records)
        self.data_root: Path = data_root_path
        self.standardizer = standardizer
        self.transform = transform
        self.preload = preload
        self.preload_workers = preload_workers
        self._cache: np.ndarray | None = None

        if self.standardizer is not None and self.standardizer.bands != self.bands:
            raise ValueError(
                f"Standardizer bands {self.standardizer.bands} do not match dataset bands {self.bands}."
            )

        os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
        if self.preload:
            self._cache = self._preload_patches()

    def _preload_patches(self) -> np.ndarray:
        """Read all patches into a single contiguous array preserving native GeoTIFF dtype."""
        paths = [self.data_root / r.rel_path for r in self.records]
        cache: np.ndarray | None = None
        first_shape: tuple[int, ...] | None = None
        first_dtype: np.dtype[Any] | None = None

        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            executor_ctx = (
                nullcontext(None)
                if self.preload_workers == 1
                else ThreadPoolExecutor(max_workers=self.preload_workers)
            )
            with executor_ctx as executor:
                patch_iter = (
                    (read_patch_bands(fpath, self._rasterio_indices) for fpath in paths)
                    if executor is None
                    else executor.map(read_patch_bands, paths, repeat(self._rasterio_indices))
                )
                for idx, arr in enumerate(patch_iter):
                    if cache is None:
                        first_shape = arr.shape
                        first_dtype = arr.dtype
                        cache = np.empty((len(self.records), *first_shape), dtype=first_dtype)
                    else:
                        if arr.shape != first_shape or arr.dtype != first_dtype:
                            raise ValueError(
                                f"Inconsistent preloaded patch {paths[idx]}: expected shape={first_shape}, "
                                f"dtype={first_dtype}; got shape={arr.shape}, dtype={arr.dtype}."
                            )
                    cache[idx] = arr

        assert cache is not None
        return cache

    def __len__(self) -> int:
        """Return number of patches in this split."""
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load one patch as a ``(C, H, W)`` ``float32`` tensor and its integer class index.

        Args:
            index: Sample index in ``0..len(self)-1``.

        Returns:
            Tuple ``(tensor, label_idx)`` where ``tensor`` has shape ``(C, H, W)`` and dtype
            ``torch.float32``, and ``label_idx`` is an integer class index.

        Raises:
            FileNotFoundError: If the patch file is missing.
            ValueError: If the GeoTIFF does not have 13 bands or contains non-finite values.
        """
        record = self.records[index]
        fpath = self.data_root / record.rel_path
        if self._cache is not None:
            arr_f32 = np.array(self._cache[index], dtype=np.float32, copy=True)
        else:
            arr = read_patch_bands(fpath, self._rasterio_indices)  # (C, H, W)
            arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)

        if self.standardizer is not None:
            arr_f32 = self.standardizer.transform(arr_f32)

        tensor = torch.from_numpy(np.ascontiguousarray(arr_f32, dtype=np.float32))
        if self.transform is not None:
            tensor = self.transform(tensor)

        if tensor.ndim != 3 or tensor.shape[0] != len(self.bands):
            raise ValueError(
                f"Expected output tensor shape ({len(self.bands)}, H, W), got {tuple(tensor.shape)}."
            )
        if tensor.dtype != torch.float32:
            raise ValueError(f"Expected float32 tensor, got {tensor.dtype}.")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Output tensor contains non-finite values for {fpath}.")

        return tensor, int(record.label_idx)
