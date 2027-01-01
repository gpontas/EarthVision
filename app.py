"""Interactive Streamlit demo comparing RGB and 13-band EuroSAT CNN predictions."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping
import urllib.request
import zipfile

import numpy as np
import rasterio

from earthvision.checkpoints import load_checkpoint
from earthvision.predict import predict_patch
from earthvision.preprocessing import (
    COPERNICUS_ATTRIBUTION,
    EUROSAT_PATCH_SHAPE,
    NIR_FALSE_COLOR_BANDS,
    read_band_composite,
)
from earthvision.splits import CLASS_NAMES, RGB_BANDS

RELEASE_BASE_URL = "https://github.com/gpontas/EarthVision/releases/download/v1.0.0"
RGB_CHECKPOINT_NAME = "cnn_rgb_spatial_seed42_best.pt"
MS_CHECKPOINT_NAME = "cnn_ms_spatial_seed42_best.pt"
SAMPLE_ARCHIVE_NAME = "sample_patches.zip"
RELEASE_ASSETS: tuple[str, ...] = (RGB_CHECKPOINT_NAME, MS_CHECKPOINT_NAME, SAMPLE_ARCHIVE_NAME)
RELEASE_ASSET_SHA256: dict[str, str] = {
    RGB_CHECKPOINT_NAME: "5235cae57fc79c694249ea86b1c567db39e5cf4635253cc4a000c415a1e34bf3",
    MS_CHECKPOINT_NAME: "7b2e77760b160be39457263f421bb89bf462698d84c35e58837720b802c6a76b",
    SAMPLE_ARCHIVE_NAME: "90116109166878bc638020d8d018d4ebc51a8730d31e97709eb4a0295f161623",
}
CURATED_SAMPLES: tuple[str, ...] = (
    "PermanentCrop_1940.tif",
    "River_1012.tif",
    "AnnualCrop_1627.tif",
    "Residential_2589.tif",
    "Forest_321.tif",
)
DEFAULT_DEMO_DIR = Path("demo_v1")
DEFAULT_CHECKPOINTS_ROOT = Path("checkpoints")
DEFAULT_DATA_ROOT = Path("data/raw/EuroSAT_MS")


def resolve_demo_checkpoints(
    demo_dir: Path,
    checkpoints_root: Path = DEFAULT_CHECKPOINTS_ROOT,
) -> tuple[Path | None, Path | None]:
    """Locate the RGB and 13-band spatial seed-42 checkpoints for the demo.

    Checks ``demo_dir`` for release-named ``.pt`` files first, then falls back
    to local training outputs under ``checkpoints_root``.

    Args:
        demo_dir: Directory containing downloaded ``v1.0.0`` release assets.
        checkpoints_root: Root directory containing local training checkpoints.

    Returns:
        Tuple ``(rgb_checkpoint_path, ms_checkpoint_path)``; entries are ``None``
        when not found on disk.
    """
    demo_path = Path(demo_dir)
    ckpt_root = Path(checkpoints_root)

    rgb_candidates = (
        demo_path / RGB_CHECKPOINT_NAME,
        ckpt_root / "cnn_rgb_spatial_seed42" / "best.pt",
    )
    ms_candidates = (
        demo_path / MS_CHECKPOINT_NAME,
        ckpt_root / "cnn_ms_spatial_seed42" / "best.pt",
    )
    rgb_path = next((p for p in rgb_candidates if p.is_file()), None)
    ms_path = next((p for p in ms_candidates if p.is_file()), None)
    return rgb_path, ms_path


def discover_sample_patches(
    demo_dir: Path,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> list[Path]:
    """Discover sample Sentinel-2 GeoTIFF patches for the interactive picker.

    Prefers GeoTIFF files inside ``demo_dir / "sample_patches"`` (placing
    ``PermanentCrop_1940.tif`` first when present). Falls back to the curated
    subset under ``data_root`` if the extracted sample folder is absent.

    Args:
        demo_dir: Directory containing extracted ``v1.0.0`` release assets.
        data_root: Root directory of a local EuroSAT_MS dataset.

    Returns:
        Ordered list of existing GeoTIFF patch paths.
    """
    samples_dir = Path(demo_dir) / "sample_patches"
    if samples_dir.is_dir():
        found = [
            p
            for p in samples_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
        ]
        if found:
            found.sort(key=lambda p: (0 if p.name == CURATED_SAMPLES[0] else 1, p.name))
            return found

    raw_root = Path(data_root)
    curated_paths: list[Path] = []
    for filename in CURATED_SAMPLES:
        cls_name = filename.split("_", 1)[0]
        candidate = raw_root / cls_name / filename
        if candidate.is_file():
            curated_paths.append(candidate)
    return curated_paths


def infer_filename_class(patch_path: Path) -> str | None:
    """Infer a EuroSAT class hint from a patch filename prefix when recognized.

    Args:
        patch_path: Path to a GeoTIFF file (for example ``PermanentCrop_1940.tif``).

    Returns:
        Matching class name from ``CLASS_NAMES``, or ``None`` if unrecognized.
    """
    prefix = Path(patch_path).stem.split("_", 1)[0]
    return prefix if prefix in CLASS_NAMES else None


def load_patch_views(
    patch_path: Path,
    *,
    rgb_scale_dn: float = 2750.0,
    nir_scale_dn: float = 3500.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Load true-color RGB and NIR false-color preview arrays for a Sentinel-2 patch.

    Args:
        patch_path: Path to a 13-band ``64 x 64`` EuroSAT GeoTIFF patch.
        rgb_scale_dn: Linear reflectance divisor for the RGB composite.
        nir_scale_dn: Linear reflectance divisor for the NIR false-color composite.

    Returns:
        Tuple ``(rgb, nir)`` of ``float32`` arrays shaped ``(64, 64, 3)`` in ``[0, 1]``.

    Raises:
        FileNotFoundError: If ``patch_path`` does not exist.
        ValueError: If band count, spatial shape, or scale parameters are invalid.
    """
    resolved = Path(patch_path)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        rgb = read_band_composite(
            resolved,
            RGB_BANDS,
            scale_dn=rgb_scale_dn,
            expected_spatial_shape=EUROSAT_PATCH_SHAPE,
        )
        nir = read_band_composite(
            resolved,
            NIR_FALSE_COLOR_BANDS,
            scale_dn=nir_scale_dn,
            expected_spatial_shape=EUROSAT_PATCH_SHAPE,
        )
    return rgb, nir


def compare_models_on_patch(
    patch_path: Path,
    rgb_ckpt: Mapping[str, Any],
    ms_ckpt: Mapping[str, Any],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run both RGB and 13-band multispectral checkpoints on one GeoTIFF patch.

    Args:
        patch_path: Path to a 13-band ``64 x 64`` EuroSAT GeoTIFF patch.
        rgb_ckpt: Loaded RGB checkpoint dictionary from ``load_checkpoint``.
        ms_ckpt: Loaded 13-band checkpoint dictionary from ``load_checkpoint``.
        top_k: Number of top classes to include in each prediction payload.

    Returns:
        Dictionary with ``rgb``, ``ms``, ``agree`` (bool), and ``filename_class``.
    """
    rgb_pred = predict_patch(patch_path, rgb_ckpt, top_k=top_k)
    ms_pred = predict_patch(patch_path, ms_ckpt, top_k=top_k)
    return {
        "rgb": rgb_pred,
        "ms": ms_pred,
        "agree": bool(rgb_pred["pred_label"] == ms_pred["pred_label"]),
        "filename_class": infer_filename_class(patch_path),
    }


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    resolved_target = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest = (resolved_target / member.filename).resolve()
            if not dest.is_relative_to(resolved_target):
                raise ValueError(f"Unsafe zip member path detected: {member.filename!r}.")
        zf.extractall(resolved_target)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_release_assets(
    demo_dir: Path,
    *,
    base_url: str = RELEASE_BASE_URL,
    timeout_s: float = 60.0,
    verify_checksums: bool = True,
) -> Path:
    """Download the ``v1.0.0`` checkpoints and sample patches into ``demo_dir``.

    Downloads atomically via a temporary file in ``demo_dir`` and verifies
    SHA-256 digests against ``RELEASE_ASSET_SHA256`` so interrupted or corrupted
    downloads never leave broken files on disk.

    Args:
        demo_dir: Destination directory for downloaded release assets.
        base_url: HTTPS release asset base URL without trailing slash.
        timeout_s: Network socket timeout in seconds per asset.
        verify_checksums: When ``True``, verify SHA-256 digests against ``RELEASE_ASSET_SHA256``.

    Returns:
        Resolved destination directory path.

    Raises:
        OSError: If a download fails or the archive cannot be written.
        ValueError: If ``base_url`` is not HTTPS, a checksum fails, or the archive is unsafe.
    """
    if not base_url.startswith("https://"):
        raise ValueError(f"Release base_url must use https://, got {base_url!r}.")

    target_dir = Path(demo_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    for asset_name in RELEASE_ASSETS:
        dest = target_dir / asset_name
        if dest.is_file():
            if not verify_checksums or _sha256_file(dest) == RELEASE_ASSET_SHA256[asset_name]:
                continue
        url = f"{base_url.rstrip('/')}/{asset_name}"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target_dir, prefix=f".{asset_name}.", suffix=".part", delete=False
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                with urllib.request.urlopen(url, timeout=timeout_s) as resp:
                    shutil.copyfileobj(resp, tmp_file)
            if verify_checksums:
                actual = _sha256_file(tmp_path)
                expected = RELEASE_ASSET_SHA256[asset_name]
                if actual != expected:
                    raise ValueError(
                        f"SHA-256 mismatch for {asset_name}: expected {expected}, got {actual}."
                    )
            os.replace(tmp_path, dest)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    _safe_extract_zip(target_dir / SAMPLE_ARCHIVE_NAME, target_dir)
    return target_dir


def _render_top_k_probs_figure(pred: Mapping[str, Any], *, title: str, color: str) -> Any:
    from matplotlib.figure import Figure

    top_items = list(pred["top_k"])
    labels = [str(item["label"]) for item in reversed(top_items)]
    probs = [float(item["prob"]) * 100.0 for item in reversed(top_items)]

    fig = Figure(figsize=(4.8, 2.3), dpi=130)
    ax = fig.subplots(1, 1)
    y = np.arange(len(labels))
    bars = ax.barh(y, probs, color=color, edgecolor="#222222", linewidth=0.5, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0.0, 108.0)
    ax.set_xlabel("Confidence (%)", fontsize=8.5)
    ax.set_title(title, fontsize=9.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    for bar, p in zip(bars, probs):
        ax.text(p + 1.5, bar.get_y() + bar.get_height() / 2.0, f"{p:.1f}%", va="center", fontsize=8.0)
    fig.tight_layout()
    return fig


def run_app() -> None:
    """Render the interactive local Streamlit demo (imports ``streamlit`` lazily).

    Intended for local single-user execution (``streamlit run app.py``); the
    sidebar allows pointing to a local asset directory.
    """
    import streamlit as st

    @st.cache_resource(show_spinner="Loading EuroSAT CNN checkpoints...")
    def _load_models(rgb_path_str: str, ms_path_str: str) -> tuple[dict[str, Any], dict[str, Any]]:
        return (
            load_checkpoint(Path(rgb_path_str), device="cpu"),
            load_checkpoint(Path(ms_path_str), device="cpu"),
        )

    st.set_page_config(
        page_title="EarthVision — RGB vs 13-Band Sentinel-2",
        layout="wide",
    )
    st.title("EarthVision: RGB vs 13-Band Sentinel-2")
    st.caption(
        "Whole-patch land-cover classification on EuroSAT (not segmentation). "
        "Comparing two from-scratch CNNs trained on the same 25 km spatial split (seed 42)."
    )

    default_dir = os.environ.get("EARTHVISION_DEMO_DIR", str(DEFAULT_DEMO_DIR))
    with st.sidebar:
        st.header("Assets & Input")
        demo_dir = Path(st.text_input("Demo asset directory", value=default_dir))
        rgb_path, ms_path = resolve_demo_checkpoints(demo_dir)
        sample_paths = discover_sample_patches(demo_dir)

        if rgb_path is None or ms_path is None or not sample_paths:
            st.warning(
                "Pretrained checkpoints or sample patches were not found locally. "
                "Download them from the v1.0.0 release below."
            )
            if st.button("Download v1.0.0 release assets"):
                try:
                    with st.spinner("Downloading ~9.9 MB from GitHub release v1.0.0..."):
                        download_release_assets(demo_dir)
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(
                        f"Download failed ({exc}). If the repository is private, run:\n\n"
                        f"`gh release download v1.0.0 --repo gpontas/EarthVision --dir {demo_dir}`\n"
                        f"`python -m zipfile -e {demo_dir / SAMPLE_ARCHIVE_NAME} {demo_dir}`"
                    )

        selected_sample: Path | None = None
        if sample_paths:
            selected_sample = st.selectbox(
                "Sample Sentinel-2 patch",
                options=sample_paths,
                format_func=lambda p: p.name,
            )

        uploaded = st.file_uploader(
            "Or upload a 13-band 64×64 EuroSAT GeoTIFF",
            type=["tif", "tiff"],
        )

    if rgb_path is None or ms_path is None:
        st.info("Download or point to the `v1.0.0` spatial CNN checkpoints in the sidebar to run predictions.")
        st.stop()
        return

    if uploaded is None and selected_sample is None:
        st.info("Select a sample patch or upload a 13-band 64×64 GeoTIFF in the sidebar.")
        st.stop()
        return

    rgb_ckpt, ms_ckpt = _load_models(str(rgb_path), str(ms_path))

    def _display_comparison(target_patch: Path, display_name: str, *, allow_filename_hint: bool) -> None:
        try:
            rgb_view, nir_view = load_patch_views(target_patch)
            comparison = compare_models_on_patch(target_patch, rgb_ckpt, ms_ckpt, top_k=5)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read or classify `{display_name}`: {exc}")
            return

        hint = comparison["filename_class"] if allow_filename_hint else None
        header_line = f"**Patch:** `{display_name}`"
        if hint is not None:
            header_line += f"  |  **Filename class hint:** `{hint}`"
        st.markdown(header_line)

        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(rgb_view, caption="True-color RGB (B04 / B03 / B02, 0–2750 DN)", width=340, clamp=True)
        with img_col2:
            st.image(
                nir_view,
                caption="NIR false-color (B08 / B04 / B03, 0–3500 DN — visual contrast only)",
                width=340,
                clamp=True,
            )

        pred_col1, pred_col2 = st.columns(2)
        for col, key, label, color in (
            (pred_col1, "rgb", "RGB CNN (3 bands)", "#D55E00"),
            (pred_col2, "ms", "Multispectral CNN (13 bands)", "#0072B2"),
        ):
            pred = comparison[key]
            conf_pct = float(pred["confidence"]) * 100.0
            delta_text = None
            if hint is not None:
                delta_text = "Matches filename hint" if pred["pred_label"] == hint else "Differs from filename hint"
            with col:
                st.metric(label=label, value=f"{pred['pred_label']} ({conf_pct:.1f}%)", delta=delta_text)
                fig = _render_top_k_probs_figure(pred, title=f"{label} — Top 5", color=color)
                st.pyplot(fig, width="stretch")

        st.divider()
        st.caption(f"{COPERNICUS_ATTRIBUTION}. Dataset: EuroSAT (Helber et al., 2019, MIT).")

    if uploaded is not None:
        suffix = Path(uploaded.name).suffix.lower() or ".tif"
        if suffix not in {".tif", ".tiff"}:
            st.error(f"Unsupported file extension `{suffix}`. Please upload a `.tif` or `.tiff` GeoTIFF.")
            return
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_patch = Path(tmp_dir) / f"upload{suffix}"
            tmp_patch.write_bytes(uploaded.getvalue())
            _display_comparison(tmp_patch, uploaded.name, allow_filename_hint=False)
    elif selected_sample is not None:
        _display_comparison(selected_sample, selected_sample.name, allow_filename_hint=True)


if __name__ == "__main__":
    run_app()
