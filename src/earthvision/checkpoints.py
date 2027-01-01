"""Validated checkpoint loading for EarthVision CNN (.pt) and baseline (.pkl) models."""

from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any, Mapping

import numpy as np
import torch

from earthvision.models import EuroSATCNN, baseline_feature_names
from earthvision.preprocessing import BandStandardizer
from earthvision.splits import CLASS_NAMES, resolve_band_indices
from earthvision.utils import resolve_device


def load_checkpoint(
    checkpoint_path: Path,
    *,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Load and validate a self-contained EarthVision checkpoint (``.pt`` or ``.pkl``).

    Security note: ``.pkl`` baseline checkpoints are deserialized with Python ``pickle``;
    only load trusted local checkpoint files. ``.pt`` CNN checkpoints are strictly
    loaded with ``torch.load(..., weights_only=True)``.

    Args:
        checkpoint_path: Path to ``best.pt`` (CNN) or ``model.pkl`` (classical baseline).
        device: Target compute device for ``.pt`` models (``"auto"``, ``"cpu"``, ``"cuda"``,
            ``torch.device``, or ``None`` for CPU).

    Returns:
        Validated dictionary containing the checkpoint metadata and reconstructed model/pipeline
        (plus train-fitted ``BandStandardizer`` and ``device`` for CNN checkpoints).

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        RuntimeError: If CUDA is explicitly requested while unavailable.
        ValueError: If suffix, payload structure, band order, class mapping, or standardizer
            invariants fail validation.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    suffix = ckpt_path.suffix.lower()
    if suffix == ".pt":
        target_device = resolve_device(device)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping inside {ckpt_path}, got {type(raw).__name__}.")
        if raw.get("model_family") != "cnn":
            raise ValueError(
                f"Expected model_family='cnn' in {ckpt_path}, got {raw.get('model_family')!r}."
            )
        if raw.get("model_type") != "eurosat_cnn":
            raise ValueError(
                f"Expected model_type='eurosat_cnn' in {ckpt_path}, got {raw.get('model_type')!r}."
            )
        required_keys = {
            "model_family",
            "model_type",
            "config",
            "model_kwargs",
            "model_state_dict",
            "bands",
            "class_names",
            "standardizer",
            "epoch",
            "seed",
            "split_csv",
        }
        missing = sorted(required_keys - set(raw.keys()))
        if missing:
            raise ValueError(f"CNN checkpoint {ckpt_path} is missing required keys: {missing}.")
        if not isinstance(raw["model_kwargs"], Mapping):
            raise ValueError(
                f"CNN checkpoint {ckpt_path} 'model_kwargs' must be a mapping, "
                f"got {type(raw['model_kwargs']).__name__}."
            )

        class_names = tuple(str(c) for c in raw["class_names"])
        if class_names != CLASS_NAMES:
            raise ValueError(
                f"Checkpoint class_names {class_names} do not match expected {CLASS_NAMES}."
            )
        bands = tuple(str(b) for b in raw["bands"])
        resolve_band_indices(bands)

        standardizer = BandStandardizer.from_dict(raw["standardizer"])
        if standardizer.bands != bands:
            raise ValueError(
                f"Checkpoint standardizer bands {standardizer.bands} do not match {bands}."
            )

        model_kwargs = dict(raw["model_kwargs"])
        if int(model_kwargs.get("in_channels", -1)) != len(bands):
            raise ValueError(
                f"Checkpoint model in_channels={model_kwargs.get('in_channels')} != len(bands)={len(bands)}."
            )
        if int(model_kwargs.get("num_classes", -1)) != len(class_names):
            raise ValueError(
                f"Checkpoint model num_classes={model_kwargs.get('num_classes')} != {len(class_names)}."
            )

        model = EuroSATCNN(**model_kwargs)
        model.load_state_dict(raw["model_state_dict"])
        model = model.to(target_device)
        model.eval()

        return {
            **dict(raw),
            "checkpoint_path": ckpt_path,
            "bands": bands,
            "class_names": class_names,
            "standardizer": standardizer,
            "model": model,
            "device": target_device,
        }

    if suffix == ".pkl":
        with ckpt_path.open("rb") as f:
            raw = pickle.load(f)
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping inside {ckpt_path}, got {type(raw).__name__}.")
        if raw.get("model_family") != "baseline":
            raise ValueError(
                f"Expected model_family='baseline' in {ckpt_path}, got {raw.get('model_family')!r}."
            )
        required_keys = {
            "model_family",
            "model_type",
            "config",
            "pipeline",
            "bands",
            "feature_names",
            "class_names",
            "seed",
            "split_csv",
        }
        missing = sorted(required_keys - set(raw.keys()))
        if missing:
            raise ValueError(f"Baseline checkpoint {ckpt_path} is missing required keys: {missing}.")

        class_names = tuple(str(c) for c in raw["class_names"])
        if class_names != CLASS_NAMES:
            raise ValueError(
                f"Checkpoint class_names {class_names} do not match expected {CLASS_NAMES}."
            )
        bands = tuple(str(b) for b in raw["bands"])
        resolve_band_indices(bands)
        expected_feat_names = baseline_feature_names(bands)
        actual_feat_names = tuple(str(fn) for fn in raw["feature_names"])
        if actual_feat_names != expected_feat_names:
            raise ValueError(
                f"Checkpoint feature_names do not match expected order for bands {bands}."
            )

        pipeline = raw["pipeline"]
        expected_classes = np.arange(len(class_names), dtype=np.int64)
        if not hasattr(pipeline, "classes_") or not np.array_equal(pipeline.classes_, expected_classes):
            raise ValueError(
                f"Baseline pipeline classes_ do not match expected {expected_classes.tolist()}."
            )

        return {
            **dict(raw),
            "checkpoint_path": ckpt_path,
            "bands": bands,
            "feature_names": actual_feat_names,
            "class_names": class_names,
        }

    raise ValueError(
        f"Unsupported checkpoint suffix {ckpt_path.suffix!r} for {ckpt_path}. Expected '.pt' or '.pkl'."
    )
