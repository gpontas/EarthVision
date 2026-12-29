"""Preprocessing, train-only band standardization, dihedral augmentation, and seeding."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import repeat
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import rasterio
import torch

from earthvision.splits import ALL_BANDS, SampleRecord, resolve_band_indices

COPERNICUS_ATTRIBUTION: str = "Contains modified Copernicus Sentinel data [2015\u20132017]"
NIR_FALSE_COLOR_BANDS: tuple[str, ...] = ("B08", "B04", "B03")
EUROSAT_PATCH_SHAPE: tuple[int, int] = (64, 64)


def _validate_max_workers(max_workers: int) -> int:
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError(f"max_workers must be a positive integer, got {max_workers!r}.")
    return max_workers


def read_patch_bands(fpath: Path, rasterio_indices: Sequence[int]) -> np.ndarray:
    """Read selected bands from a 13-band EuroSAT GeoTIFF patch with strict validation.

    Args:
        fpath: Path to the ``.tif`` patch file.
        rasterio_indices: Non-empty 1-based band indices in ``1..13`` specifying channels to read.

    Returns:
        3D NumPy array of shape ``(len(rasterio_indices), H, W)`` in the file's native numeric dtype.

    Raises:
        FileNotFoundError: If ``fpath`` does not exist.
        ValueError: If ``rasterio_indices`` is empty/invalid, the GeoTIFF does not have 13 bands,
            the read array shape does not match ``(C, H, W)``, or any pixel value is non-finite.
    """
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    raw_indices = list(rasterio_indices)
    if not raw_indices:
        raise ValueError("rasterio_indices must not be empty.")
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in raw_indices):
        raise ValueError(f"rasterio_indices must contain integers, got {raw_indices!r}.")
    indices_tuple = tuple(int(i) for i in raw_indices)
    if any(i < 1 or i > len(ALL_BANDS) for i in indices_tuple):
        raise ValueError(
            f"rasterio_indices must be within 1..{len(ALL_BANDS)}, got {indices_tuple}."
        )

    patch_path = Path(fpath)
    if not patch_path.is_file():
        raise FileNotFoundError(f"Missing GeoTIFF patch: {patch_path}")

    with rasterio.open(patch_path) as src:
        if src.count != len(ALL_BANDS):
            raise ValueError(
                f"Expected {len(ALL_BANDS)} bands in {patch_path}, found {src.count}."
            )
        arr = src.read(indices_tuple)

    if arr.ndim != 3 or arr.shape[0] != len(indices_tuple):
        raise ValueError(
            f"Expected shape ({len(indices_tuple)}, H, W) from {patch_path}, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite pixel values found in {patch_path}.")
    return arr


def read_band_composite(
    patch_path: Path,
    bands: Sequence[str],
    *,
    scale_dn: float = 2750.0,
    expected_spatial_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Read three Sentinel-2 bands and linearly stretch them for display as an ``(H, W, 3)`` array.

    Args:
        patch_path: Path to a 13-band EuroSAT Sentinel-2 GeoTIFF patch.
        bands: Sequence of exactly 3 Sentinel-2 band names (e.g. ``("B04", "B03", "B02")``
            or ``("B08", "B04", "B03")``).
        scale_dn: Positive linear reflectance DN divisor mapped to display intensity ``1.0``.
        expected_spatial_shape: Optional ``(H, W)`` shape constraint; if provided, raises
            ``ValueError`` when the patch spatial dimensions do not match.

    Returns:
        Contiguous ``float32`` array of shape ``(H, W, 3)`` clipped to ``[0.0, 1.0]``.

    Raises:
        FileNotFoundError: If ``patch_path`` does not exist.
        ValueError: If ``bands`` is not 3 valid band names, ``scale_dn`` is invalid, the
            GeoTIFF fails 13-band/finite validation, or ``expected_spatial_shape`` mismatches.
    """
    if isinstance(bands, (str, bytes)):
        raise ValueError("bands must be a sequence of 3 band names, not a string.")
    band_tuple = tuple(str(b) for b in bands)
    if len(band_tuple) != 3:
        raise ValueError(f"bands must contain exactly 3 band names, got {len(band_tuple)}.")

    if isinstance(scale_dn, bool) or not isinstance(scale_dn, (int, float)):
        raise ValueError(f"scale_dn must be numeric, got {scale_dn!r}.")
    scale = float(scale_dn)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale_dn must be finite and > 0, got {scale_dn!r}.")

    rasterio_indices = tuple(i + 1 for i in resolve_band_indices(band_tuple))
    arr = read_patch_bands(patch_path, rasterio_indices)
    if expected_spatial_shape is not None and arr.shape[1:] != expected_spatial_shape:
        raise ValueError(
            f"Expected spatial shape {expected_spatial_shape} for {patch_path}, "
            f"got {tuple(arr.shape[1:])}."
        )
    rgb = np.clip(arr.astype(np.float32) / scale, 0.0, 1.0).transpose(1, 2, 0)
    return np.ascontiguousarray(rgb, dtype=np.float32)


@dataclass
class BandStandardizer:
    """Per-band zero-mean unit-variance normalizer for ``(C, H, W)`` patches.

    Attributes:
        bands: Tuple of Sentinel-2 band names matching the channel order.
        mean: 1D float32 array of per-band means with shape ``(C,)``.
        std: 1D float32 array of per-band population standard deviations with shape ``(C,)``.
        eps: Minimum std threshold below which a band is treated as constant (scaled by 1.0).
        split_source: Optional identifier of the training split file used to fit statistics.
    """

    bands: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    eps: float = 1e-6
    split_source: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.bands, (str, bytes)):
            raise ValueError("bands must be a tuple/sequence of band names, not a string.")
        self.bands = tuple(self.bands)
        resolve_band_indices(self.bands)
        if not np.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"eps must be finite and positive, got {self.eps}.")

        self.mean = np.ascontiguousarray(self.mean, dtype=np.float32)
        self.std = np.ascontiguousarray(self.std, dtype=np.float32)
        expected_shape = (len(self.bands),)
        if self.mean.shape != expected_shape or self.std.shape != expected_shape:
            raise ValueError(
                f"mean/std shape mismatch: expected {expected_shape}, "
                f"got mean={self.mean.shape}, std={self.std.shape}."
            )
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.std)):
            raise ValueError("mean and std must contain only finite values.")
        if np.any(self.std < 0.0):
            raise ValueError("std values must be non-negative.")

    @property
    def scale(self) -> np.ndarray:
        """Safe per-band divisor of shape ``(C,)`` (replaces std < eps with 1.0)."""
        return np.where(self.std < self.eps, 1.0, self.std).astype(np.float32)

    def _validate_chw_array(self, x: np.ndarray) -> None:
        if not isinstance(x, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(x).__name__}.")
        if x.ndim != 3:
            raise ValueError(f"Expected 3D (C, H, W) array, got shape {x.shape}.")
        if x.shape[0] != len(self.bands):
            raise ValueError(
                f"Channel count mismatch: expected {len(self.bands)} ({self.bands}), got {x.shape[0]}."
            )

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardize a ``(C, H, W)`` array using the fitted per-band mean and scale.

        Args:
            x: Input array of shape ``(C, H, W)`` in reflectance DN units (numeric dtype).

        Returns:
            Contiguous ``float32`` array of shape ``(C, H, W)`` (dimensionless z-scores).
            Constant bands map to ``0.0``.

        Raises:
            TypeError: If ``x`` is not a ``numpy.ndarray``.
            ValueError: If ``x`` is not 3D ``(C, H, W)``, channels mismatch, or output is non-finite.
        """
        self._validate_chw_array(x)
        x_f32 = x.astype(np.float32, copy=False)
        out = (x_f32 - self.mean[:, None, None]) / self.scale[:, None, None]
        if not np.all(np.isfinite(out)):
            raise ValueError("Standardized array contains non-finite values.")
        return np.ascontiguousarray(out, dtype=np.float32)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """Invert standardization on a ``(C, H, W)`` array back to reflectance DN units.

        Args:
            x: Standardized array of shape ``(C, H, W)`` (dimensionless z-scores).

        Returns:
            Contiguous ``float32`` array of shape ``(C, H, W)`` in original reflectance DN units.

        Raises:
            TypeError: If ``x`` is not a ``numpy.ndarray``.
            ValueError: If ``x`` is not 3D ``(C, H, W)`` or channel count mismatches ``bands``.
        """
        self._validate_chw_array(x)
        x_f32 = x.astype(np.float32, copy=False)
        out = x_f32 * self.scale[:, None, None] + self.mean[:, None, None]
        return np.ascontiguousarray(out, dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters to a JSON-compatible dictionary.

        Returns:
            Dictionary containing ``bands``, ``mean`` (DN), ``std`` (DN), ``eps``, and ``split_source``.
        """
        return {
            "bands": list(self.bands),
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
            "eps": float(self.eps),
            "split_source": self.split_source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BandStandardizer:
        """Reconstruct a ``BandStandardizer`` from a serialized dictionary.

        Args:
            data: Mapping containing ``bands``, ``mean``, ``std``, and optional ``eps`` / ``split_source``.

        Returns:
            Validated ``BandStandardizer`` instance.

        Raises:
            KeyError: If required keys are missing.
            ValueError: If parameter shapes, dtypes, or values are invalid.
        """
        return cls(
            bands=tuple(data["bands"]),
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
            eps=float(data.get("eps", 1e-6)),
            split_source=data.get("split_source"),
        )

    def save_json(self, path: Path) -> None:
        """Write standardizer parameters to a UTF-8 LF JSON file.

        Args:
            path: Output JSON file path (parent directories created if absent).

        Returns:
            None.

        Raises:
            OSError: If the JSON file cannot be written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load_json(cls, path: Path) -> BandStandardizer:
        """Load a ``BandStandardizer`` from a JSON file.

        Args:
            path: Input JSON file path written by ``save_json``.

        Returns:
            Validated ``BandStandardizer`` instance.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            json.JSONDecodeError: If ``path`` is not valid JSON.
            ValueError: If deserialized parameters fail validation.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def _patch_mean_m2(fpath: Path, rasterio_indices: tuple[int, ...]) -> tuple[int, np.ndarray, np.ndarray]:
    """Compute pixel count, per-band mean, and M2 in float64 for a single patch."""
    arr = read_patch_bands(fpath, rasterio_indices)
    flat = arr.astype(np.float64).reshape(len(rasterio_indices), -1)
    batch_count = flat.shape[1]
    batch_mean = flat.mean(axis=1)
    batch_m2 = np.sum((flat - batch_mean[:, None]) ** 2, axis=1)
    return batch_count, batch_mean, batch_m2


def _extract_single_patch_feature(
    fpath: Path,
    rasterio_indices: tuple[int, ...],
    feature_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    arr = read_patch_bands(fpath, rasterio_indices)
    feat = np.asarray(feature_fn(arr), dtype=np.float32)
    if feat.ndim != 1 or feat.size == 0:
        raise ValueError(
            f"feature_fn must return a non-empty 1D array for {fpath}, got shape {feat.shape}."
        )
    if not np.all(np.isfinite(feat)):
        raise ValueError(f"Non-finite feature values returned for {fpath}.")
    return np.ascontiguousarray(feat, dtype=np.float32)


def fit_band_standardizer(
    records: Sequence[SampleRecord],
    data_root: Path,
    bands: Sequence[str],
    *,
    eps: float = 1e-6,
    split_source: str | None = None,
    max_workers: int = 1,
) -> BandStandardizer:
    """Fit per-band mean and population std from training split patches only.

    Uses Chan's parallel batched ``float64`` mean/M2 update across patches for numerical
    stability on large reflectance offsets, combining patch summaries in deterministic record order.

    Args:
        records: Non-empty sequence of ``SampleRecord`` objects; every record must have ``split == "train"``.
        data_root: Root directory containing the GeoTIFF patches referenced by ``records``.
        bands: Sequence of band names from ``ALL_BANDS`` specifying channel order.
        eps: Threshold below which std is treated as constant (no division by zero).
        split_source: Optional split identifier/path stored for provenance.
        max_workers: Number of worker threads for concurrent patch reading (``>= 1``).

    Returns:
        Fitted ``BandStandardizer`` whose ``mean`` and ``std`` are ``float32`` arrays of shape
        ``(len(bands),)`` in input pixel DN units.

    Raises:
        ValueError: If ``records`` is empty, any record is not in ``"train"``, ``bands`` is invalid,
            ``max_workers < 1``, a file does not have 13 bands, or pixels contain non-finite values.
        FileNotFoundError: If ``data_root`` or any patch file does not exist.
    """
    _validate_max_workers(max_workers)
    if not records:
        raise ValueError("Cannot fit BandStandardizer on empty records.")
    non_train = [r.sample_id for r in records if r.split != "train"]
    if non_train:
        raise ValueError(
            f"BandStandardizer must be fitted on training split only; found non-train records "
            f"(e.g. {non_train[:3]})."
        )

    data_root = Path(data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {data_root}")

    band_tuple = tuple(bands)
    indices = resolve_band_indices(band_tuple)
    rasterio_indices = tuple(i + 1 for i in indices)
    n_bands = len(band_tuple)
    paths = [data_root / r.rel_path for r in records]

    count = 0
    mean = np.zeros(n_bands, dtype=np.float64)
    m2 = np.zeros(n_bands, dtype=np.float64)

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        executor_ctx = (
            nullcontext(None)
            if max_workers == 1
            else ThreadPoolExecutor(max_workers=max_workers)
        )
        with executor_ctx as executor:
            stats_iter = (
                (_patch_mean_m2(fpath, rasterio_indices) for fpath in paths)
                if executor is None
                else executor.map(_patch_mean_m2, paths, repeat(rasterio_indices))
            )
            for batch_count, batch_mean, batch_m2 in stats_iter:
                if count == 0:
                    count = batch_count
                    mean = batch_mean
                    m2 = batch_m2
                else:
                    new_count = count + batch_count
                    delta = batch_mean - mean
                    mean = mean + delta * (batch_count / new_count)
                    m2 = m2 + batch_m2 + (delta * delta) * (count * batch_count / new_count)
                    count = new_count

    std = np.sqrt(np.maximum(0.0, m2 / count))
    return BandStandardizer(
        bands=band_tuple,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        eps=eps,
        split_source=split_source,
    )


def extract_dataset_features(
    records: Sequence[SampleRecord],
    data_root: Path,
    bands: Sequence[str],
    feature_fn: Callable[[np.ndarray], np.ndarray],
    *,
    max_workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Read selected bands from GeoTIFF patches and extract a 1D feature vector per patch.

    Args:
        records: Non-empty sequence of ``SampleRecord`` objects.
        data_root: Root directory containing the GeoTIFF patches referenced by ``records``.
        bands: Sequence of band names from ``ALL_BANDS`` specifying channel order.
        feature_fn: Callable taking a ``(C, H, W)`` patch array in raw DN units and returning
            a finite 1D feature vector of consistent length across patches.
        max_workers: Number of worker threads for concurrent patch reading/extraction (``>= 1``).

    Returns:
        Tuple ``(X, y)`` in exact ``records`` order where ``X`` has shape ``(N, D)`` and dtype
        ``float32``, and ``y`` has shape ``(N,)`` and dtype ``int64`` (class indices).

    Raises:
        ValueError: If ``records`` is empty, ``bands`` or ``max_workers`` is invalid, a GeoTIFF
            does not have 13 bands, pixels are non-finite, or extracted feature lengths differ.
        TypeError: If ``feature_fn`` is not callable.
        FileNotFoundError: If ``data_root`` or any patch file does not exist.
    """
    _validate_max_workers(max_workers)
    if not records:
        raise ValueError("records must not be empty.")
    if not callable(feature_fn):
        raise TypeError("feature_fn must be callable.")

    data_root = Path(data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {data_root}")

    indices = resolve_band_indices(tuple(bands))
    rasterio_indices = tuple(i + 1 for i in indices)
    paths = [data_root / r.rel_path for r in records]

    features: list[np.ndarray] = []
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        executor_ctx = (
            nullcontext(None)
            if max_workers == 1
            else ThreadPoolExecutor(max_workers=max_workers)
        )
        with executor_ctx as executor:
            feat_iter = (
                (_extract_single_patch_feature(fpath, rasterio_indices, feature_fn) for fpath in paths)
                if executor is None
                else executor.map(
                    _extract_single_patch_feature,
                    paths,
                    repeat(rasterio_indices),
                    repeat(feature_fn),
                )
            )
            for feat in feat_iter:
                if features and feat.shape != features[0].shape:
                    raise ValueError(
                        f"Inconsistent feature length: expected {features[0].shape}, got {feat.shape}."
                    )
                features.append(feat)

    x_matrix = np.ascontiguousarray(np.vstack(features), dtype=np.float32)
    y_vec = np.asarray([int(r.label_idx) for r in records], dtype=np.int64)
    return x_matrix, y_vec


class RandomDihedralTransform:
    """Apply random dihedral (D4) flips and 90-degree rotations to a ``(C, H, W)`` tensor.

    Preserves spectral values, shape, dtype, and channel order (no color jitter).
    """

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        """Transform a ``(C, H, W)`` tensor with random H-flip, V-flip, and 90-degree rotation.

        Args:
            tensor: Input tensor of shape ``(C, H, W)``.

        Returns:
            Contiguous ``torch.Tensor`` of the same shape and dtype.

        Raises:
            TypeError: If ``tensor`` is not a ``torch.Tensor``.
            ValueError: If ``tensor.ndim != 3``.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(tensor).__name__}.")
        if tensor.ndim != 3:
            raise ValueError(f"Expected 3D (C, H, W) tensor, got shape {tuple(tensor.shape)}.")

        out = tensor
        if bool(torch.rand(()).item() < 0.5):
            out = torch.flip(out, dims=(2,))
        if bool(torch.rand(()).item() < 0.5):
            out = torch.flip(out, dims=(1,))
        k = int(torch.randint(0, 4, ()).item())
        if k != 0:
            out = torch.rot90(out, k=k, dims=(1, 2))
        return out.contiguous()


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python ``random``, NumPy, and PyTorch RNGs for reproducible runs.

    Args:
        seed: Integer random seed.
        deterministic: If ``True``, enables PyTorch deterministic algorithms (and disables cuDNN benchmark).

    Returns:
        None.

    Raises:
        RuntimeError: If deterministic algorithm mode is unsupported for an operation when enabled.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False


class _WorkerInitFn:
    """Picklable DataLoader worker initializer for Windows spawn compatibility."""

    def __call__(self, worker_id: int) -> None:
        os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
        worker_seed = torch.initial_seed() % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)


def make_worker_init_fn() -> Callable[[int], None]:
    """Return a picklable DataLoader ``worker_init_fn`` derived from ``torch.initial_seed()``.

    Using ``torch.initial_seed()`` ensures PyTorch's seeded ``DataLoader`` generator advances
    worker RNG states deterministically across epochs even when ``persistent_workers=False``.

    Returns:
        Picklable callable taking ``worker_id: int``.
    """
    return _WorkerInitFn()


def make_torch_generator(seed: int) -> torch.Generator:
    """Create a seeded CPU ``torch.Generator`` for ``DataLoader`` shuffling and workers.

    Args:
        seed: Integer random seed.

    Returns:
        Seeded ``torch.Generator``.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
