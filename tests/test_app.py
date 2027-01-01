"""Unit tests for pure helper functions (and optional AppTest smoke) in app.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest
import torch

from earthvision.models import EuroSATCNN
from earthvision.preprocessing import BandStandardizer
from earthvision.splits import ALL_BANDS, CLASS_NAMES, RGB_BANDS
from tests.conftest import write_synthetic_geotiff

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app as demo_app  # noqa: E402

_HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None


def _make_tiny_ckpt(bands: tuple[str, ...]) -> dict[str, object]:
    model = EuroSATCNN(
        in_channels=len(bands),
        num_classes=len(CLASS_NAMES),
        channels=(8,),
        convs_per_stage=1,
        dropout=0.0,
    )
    model.eval()
    return {
        "model_family": "cnn",
        "model_type": "eurosat_cnn",
        "model": model,
        "bands": bands,
        "class_names": CLASS_NAMES,
        "standardizer": BandStandardizer(
            bands=bands,
            mean=np.full(len(bands), 1000.0, dtype=np.float32),
            std=np.full(len(bands), 500.0, dtype=np.float32),
            split_source="synthetic",
        ),
        "device": torch.device("cpu"),
    }


def test_resolve_demo_checkpoints_prefers_demo_dir_and_falls_back(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo"
    ckpts_root = tmp_path / "ckpts"
    assert demo_app.resolve_demo_checkpoints(demo_dir, ckpts_root) == (None, None)

    fallback_rgb = ckpts_root / "cnn_rgb_spatial_seed42" / "best.pt"
    fallback_rgb.parent.mkdir(parents=True)
    fallback_rgb.write_bytes(b"rgb")
    assert demo_app.resolve_demo_checkpoints(demo_dir, ckpts_root) == (fallback_rgb, None)

    demo_rgb = demo_dir / demo_app.RGB_CHECKPOINT_NAME
    demo_ms = demo_dir / demo_app.MS_CHECKPOINT_NAME
    demo_dir.mkdir(parents=True)
    demo_rgb.write_bytes(b"demo_rgb")
    demo_ms.write_bytes(b"demo_ms")
    assert demo_app.resolve_demo_checkpoints(demo_dir, ckpts_root) == (demo_rgb, demo_ms)


def test_discover_sample_patches_and_filename_hint(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo"
    data_root = tmp_path / "raw"
    samples_dir = demo_dir / "sample_patches"
    samples_dir.mkdir(parents=True)
    (samples_dir / "River_1012.tif").write_bytes(b"1")
    (samples_dir / "PermanentCrop_1940.tif").write_bytes(b"2")
    (samples_dir / "README.txt").write_text("ignore\n", encoding="utf-8")

    found = demo_app.discover_sample_patches(demo_dir, data_root)
    assert [p.name for p in found] == ["PermanentCrop_1940.tif", "River_1012.tif"]

    # Fallback to curated raw EuroSAT paths when demo sample folder is absent.
    fallback_patch = data_root / "Forest" / "Forest_321.tif"
    fallback_patch.parent.mkdir(parents=True)
    fallback_patch.write_bytes(b"3")
    assert demo_app.discover_sample_patches(tmp_path / "missing_demo", data_root) == [fallback_patch]

    assert demo_app.infer_filename_class(Path("PermanentCrop_1940.tif")) == "PermanentCrop"
    assert demo_app.infer_filename_class(Path("mystery_patch.tif")) is None


def test_load_patch_views_and_compare_models_on_patch(tmp_path: Path) -> None:
    patch_path = tmp_path / "PermanentCrop_1940.tif"
    arr = np.full((13, 64, 64), 1200, dtype=np.uint16)
    write_synthetic_geotiff(patch_path, arr)

    rgb, nir = demo_app.load_patch_views(patch_path)
    assert rgb.shape == (64, 64, 3)
    assert nir.shape == (64, 64, 3)
    assert rgb.dtype == np.float32
    assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 1.0

    res = demo_app.compare_models_on_patch(
        patch_path,
        _make_tiny_ckpt(RGB_BANDS),
        _make_tiny_ckpt(ALL_BANDS),
        top_k=3,
    )
    assert res["filename_class"] == "PermanentCrop"
    assert isinstance(res["agree"], bool)
    assert len(res["rgb"]["top_k"]) == 3
    assert len(res["ms"]["top_k"]) == 3


def test_safe_extract_zip_blocks_path_traversal(tmp_path: Path) -> None:
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "nope")

    with pytest.raises(ValueError, match="Unsafe zip member"):
        demo_app._safe_extract_zip(evil_zip, tmp_path / "out")


def test_download_release_assets_enforces_https_and_atomic_checksum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    with pytest.raises(ValueError, match="https://"):
        demo_app.download_release_assets(tmp_path / "bad_scheme", base_url="http://example.com")

    def _fake_urlopen(url: str, timeout: float = 60.0) -> io.BytesIO:
        assert timeout > 0
        return io.BytesIO(b"corrupted-payload")

    monkeypatch.setattr(demo_app.urllib.request, "urlopen", _fake_urlopen)
    demo_dir = tmp_path / "dl"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        demo_app.download_release_assets(demo_dir)
    assert not (demo_dir / demo_app.RGB_CHECKPOINT_NAME).exists()
    assert list(demo_dir.glob("*.part")) == []


@pytest.mark.skipif(not _HAS_STREAMLIT, reason="streamlit optional dependency not installed")
def test_streamlit_apptest_renders_without_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("EARTHVISION_DEMO_DIR", str(tmp_path / "empty_demo"))
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
