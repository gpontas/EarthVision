"""Classical baseline and CNN models for EarthVision."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

from earthvision.splits import resolve_band_indices

PATCH_STAT_NAMES: tuple[str, ...] = ("mean", "std", "p10", "p50", "p90")
ALLOWED_CNN_PARAM_KEYS: frozenset[str] = frozenset({"channels", "convs_per_stage", "dropout"})


def baseline_feature_names(bands: Sequence[str]) -> tuple[str, ...]:
    """Return ordered feature names matching ``extract_patch_band_stats`` for ``bands``.

    Args:
        bands: Non-empty sequence of distinct Sentinel-2 band names from ``ALL_BANDS``.

    Returns:
        Tuple of ``5 * len(bands)`` feature names ordered band-major
        (``(<band>_mean, <band>_std, <band>_p10, <band>_p50, <band>_p90, ...)``).

    Raises:
        ValueError: If ``bands`` is empty, not a sequence of band names, or invalid.
    """
    resolve_band_indices(bands)
    return tuple(f"{band}_{stat}" for band in bands for stat in PATCH_STAT_NAMES)


def extract_patch_band_stats(arr: np.ndarray) -> np.ndarray:
    """Compute per-band summary statistics (mean, std, p10, p50, p90) from a ``(C, H, W)`` patch.

    Args:
        arr: Numeric 3D patch array of shape ``(C, H, W)`` in reflectance DN units
            (``C >= 1``, ``H >= 1``, ``W >= 1``).

    Returns:
        Contiguous 1D ``float32`` feature vector of shape ``(5 * C,)`` ordered as
        ``[mean, std, p10, p50, p90]`` per band in input DN units.

    Raises:
        TypeError: If ``arr`` is not a numeric ``numpy.ndarray``.
        ValueError: If ``arr`` is not 3D with positive spatial/channel dimensions or contains
            non-finite pixel values or produces non-finite statistics.
    """
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(arr).__name__}.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"Expected numeric dtype array, got {arr.dtype}.")
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (C, H, W) array, got shape {arr.shape}.")
    channels, height, width = arr.shape
    if channels < 1 or height < 1 or width < 1:
        raise ValueError(f"Array dimensions must all be >= 1, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input patch array contains non-finite values.")

    flat = arr.astype(np.float64, copy=False).reshape(channels, height * width)
    mean = flat.mean(axis=1)
    std = flat.std(axis=1, ddof=0)
    q10, q50, q90 = np.percentile(flat, [10.0, 50.0, 90.0], axis=1)

    stacked = np.stack((mean, std, q10, q50, q90), axis=1).reshape(-1)
    out = np.ascontiguousarray(stacked, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("Computed patch statistics contain non-finite values.")
    return out


def build_baseline_pipeline(
    model_type: str,
    params: Mapping[str, Any] | None = None,
    *,
    seed: int = 42,
) -> Pipeline:
    """Build a configured scikit-learn baseline classification ``Pipeline``.

    Args:
        model_type: Baseline estimator identifier: ``"rf"`` (``RandomForestClassifier``,
            unscaled features) or ``"logreg"`` (``StandardScaler`` + ``LogisticRegression``).
        params: Optional keyword arguments merged on top of estimator defaults. Must not set
            ``"random_state"`` (controlled exclusively by ``seed``).
        seed: Random seed passed as ``random_state`` to the estimator.

    Returns:
        Unfitted ``sklearn.pipeline.Pipeline``.

    Raises:
        TypeError: If ``params`` is provided and is not a mapping.
        ValueError: If ``seed`` is invalid, ``"random_state"`` appears in ``params``,
            or ``model_type`` is unsupported.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    if params is None:
        user_params: dict[str, Any] = {}
    elif isinstance(params, Mapping):
        user_params = dict(params)
    else:
        raise TypeError(f"params must be a mapping or None, got {type(params).__name__}.")

    if "random_state" in user_params:
        raise ValueError("Do not specify 'random_state' in params; pass top-level 'seed' instead.")

    if model_type == "rf":
        merged = {"n_estimators": 200, "n_jobs": 1, **user_params, "random_state": seed}
        return Pipeline([("clf", RandomForestClassifier(**merged))])
    if model_type == "logreg":
        merged = {"max_iter": 1000, **user_params, "random_state": seed}
        return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(**merged))])

    raise ValueError(f"Unsupported baseline model_type: {model_type!r}. Expected 'rf' or 'logreg'.")


def _require_int_ge(value: Any, name: str, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}.")
    return int(value)


def _conv_bn_relu(in_ch: int, out_ch: int, *, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class EuroSATCNN(nn.Module):
    """Compact strided CNN for Sentinel-2 image-level land-cover classification."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 10,
        channels: Sequence[int] = (32, 64, 128, 256),
        convs_per_stage: int = 2,
        dropout: float = 0.2,
    ) -> None:
        """Initialize the strided convolutional network.

        Args:
            in_channels: Number of input spectral bands (e.g. ``3`` for RGB or ``13`` for MS).
            num_classes: Number of target land-cover classes (``>= 2``).
            channels: Non-empty sequence of stage output channel widths (``>= 1`` stage).
            convs_per_stage: Number of ``3x3`` conv-BN-ReLU layers per stage (first uses ``stride=2``).
            dropout: Dropout probability in ``[0.0, 1.0)`` before the linear classifier.

        Raises:
            ValueError: If any architectural hyperparameter is out of bounds or invalid.
        """
        super().__init__()
        self.in_channels = _require_int_ge(in_channels, "in_channels", 1)
        self.num_classes = _require_int_ge(num_classes, "num_classes", 2)
        self.convs_per_stage = _require_int_ge(convs_per_stage, "convs_per_stage", 1)

        if isinstance(channels, (str, bytes)) or not isinstance(channels, Sequence) or not channels:
            raise ValueError("channels must be a non-empty sequence of positive integers.")
        self.channels = tuple(_require_int_ge(c, "channels element", 1) for c in channels)

        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise ValueError(f"dropout must be a float in [0.0, 1.0), got {dropout!r}.")
        dropout_f = float(dropout)
        if not math.isfinite(dropout_f) or dropout_f < 0.0 or dropout_f >= 1.0:
            raise ValueError(f"dropout must be finite and in [0.0, 1.0), got {dropout!r}.")
        self.dropout_rate = dropout_f

        layers: list[nn.Module] = []
        c_in = self.in_channels
        for c_out in self.channels:
            layers.append(_conv_bn_relu(c_in, c_out, stride=2))
            for _ in range(self.convs_per_stage - 1):
                layers.append(_conv_bn_relu(c_out, c_out, stride=1))
            c_in = c_out

        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.classifier = nn.Linear(self.channels[-1], self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized class logits from a ``(B, C, H, W)`` float tensor.

        Args:
            x: Batch tensor of shape ``(B, in_channels, H, W)`` and dtype ``torch.float32``.

        Returns:
            Logits tensor of shape ``(B, num_classes)`` and dtype ``torch.float32``.

        Raises:
            ValueError: If ``x`` is not 4D or ``x.shape[1] != self.in_channels``.
        """
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}.")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}."
            )
        feats = self.features(x)
        pooled = feats.mean(dim=(2, 3))
        return self.classifier(self.dropout(pooled))

    def model_kwargs(self) -> dict[str, Any]:
        """Return pure Python constructor arguments for self-contained checkpoints."""
        return {
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "channels": list(self.channels),
            "convs_per_stage": self.convs_per_stage,
            "dropout": self.dropout_rate,
        }


def build_cnn(
    in_channels: int,
    num_classes: int = 10,
    params: Mapping[str, Any] | None = None,
) -> EuroSATCNN:
    """Construct an ``EuroSATCNN`` from optional configuration overrides.

    Args:
        in_channels: Number of spectral input channels (``>= 1``).
        num_classes: Number of target classes (``>= 2``).
        params: Optional mapping allowing ``"channels"``, ``"convs_per_stage"``, and ``"dropout"``.

    Returns:
        Initialized ``EuroSATCNN`` module.

    Raises:
        TypeError: If ``params`` is provided and is not a mapping.
        ValueError: If unknown keys appear in ``params`` or any hyperparameter is invalid.
    """
    if params is None:
        user_params: dict[str, Any] = {}
    elif isinstance(params, Mapping):
        user_params = dict(params)
    else:
        raise TypeError(f"params must be a mapping or None, got {type(params).__name__}.")

    extra = sorted(set(user_params.keys()) - ALLOWED_CNN_PARAM_KEYS)
    if extra:
        raise ValueError(f"Unknown keys in CNN params: {extra}.")

    merged: dict[str, Any] = {
        "channels": [32, 64, 128, 256],
        "convs_per_stage": 2,
        "dropout": 0.2,
        **user_params,
    }
    return EuroSATCNN(
        in_channels=in_channels,
        num_classes=num_classes,
        channels=merged["channels"],
        convs_per_stage=merged["convs_per_stage"],
        dropout=merged["dropout"],
    )
