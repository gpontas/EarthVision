"""Unit and data-integration tests for EuroSATDataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from earthvision.dataset import (
    ALL_BANDS,
    CLASS_NAMES,
    CLASS_TO_IDX,
    RGB_BANDS,
    EuroSATDataset,
    load_split_records,
)
from earthvision.preprocessing import (
    BandStandardizer,
    RandomDihedralTransform,
    fit_band_standardizer,
    seed_everything,
)
from earthvision.splits import SampleRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATA_ROOT = REPO_ROOT / "data" / "raw" / "EuroSAT_MS"
STRATIFIED_CSV = REPO_ROOT / "data" / "splits" / "stratified_random_v1.csv"


def _expected_class_to_idx() -> dict[str, int]:
    return {
        "AnnualCrop": 0,
        "Forest": 1,
        "HerbaceousVegetation": 2,
        "Highway": 3,
        "Industrial": 4,
        "Pasture": 5,
        "PermanentCrop": 6,
        "Residential": 7,
        "River": 8,
        "SeaLake": 9,
    }


class TestEuroSATDatasetSynthetic:
    def test_rgb_ms_and_single_band_shapes_dtypes_and_channel_order(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "eurosat"
        raw_arr = make_banded_patch_array(num_bands=13, height=8, width=8)
        rec = record_factory(1, "Forest", split="train")
        geotiff_writer(data_root / rec.rel_path, raw_arr)

        # RGB mode: B04 (idx 3), B03 (idx 2), B02 (idx 1)
        rgb_ds = EuroSATDataset([rec], data_root, bands=RGB_BANDS)
        assert len(rgb_ds) == 1
        rgb_tensor, rgb_label = rgb_ds[0]
        assert rgb_tensor.shape == (3, 8, 8)
        assert rgb_tensor.dtype == torch.float32
        assert rgb_tensor.is_contiguous()
        assert rgb_label == CLASS_TO_IDX["Forest"]
        expected_rgb = torch.from_numpy(raw_arr[[3, 2, 1]].astype(np.float32))
        torch.testing.assert_close(rgb_tensor, expected_rgb, rtol=0.0, atol=0.0)

        # Multispectral mode: all 13 bands with B8A at channel 12
        ms_ds = EuroSATDataset([rec], data_root, bands=ALL_BANDS)
        ms_tensor, ms_label = ms_ds[0]
        assert ms_tensor.shape == (13, 8, 8)
        assert ms_tensor.dtype == torch.float32
        assert ms_tensor.is_contiguous()
        assert ms_label == CLASS_TO_IDX["Forest"]
        assert ALL_BANDS[12] == "B8A"
        torch.testing.assert_close(
            ms_tensor[12],
            torch.from_numpy(raw_arr[12].astype(np.float32)),
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            ms_tensor,
            torch.from_numpy(raw_arr.astype(np.float32)),
            rtol=0.0,
            atol=0.0,
        )

        # Single-band mode: stays 3D (1, 8, 8), never squeezed to 2D
        single_ds = EuroSATDataset([rec], data_root, bands=("B08",))
        single_tensor, single_label = single_ds[0]
        assert single_tensor.shape == (1, 8, 8)
        assert single_tensor.dtype == torch.float32
        assert single_label == CLASS_TO_IDX["Forest"]
        torch.testing.assert_close(
            single_tensor[0],
            torch.from_numpy(raw_arr[7].astype(np.float32)),
            rtol=0.0,
            atol=0.0,
        )

    def test_class_to_idx_stability_and_label_preservation(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        assert CLASS_NAMES == tuple(_expected_class_to_idx().keys())
        assert CLASS_TO_IDX == _expected_class_to_idx()

        data_root = tmp_path / "all_classes"
        arr = make_banded_patch_array(num_bands=13, height=8, width=8)
        records: list[SampleRecord] = []
        for idx, cls_name in enumerate(CLASS_NAMES):
            rec = record_factory(idx + 1, cls_name, split="val")
            geotiff_writer(data_root / rec.rel_path, arr)
            records.append(rec)

        ds = EuroSATDataset(records, data_root, bands=RGB_BANDS)
        assert len(ds) == len(CLASS_NAMES)
        for idx, cls_name in enumerate(CLASS_NAMES):
            tensor, label = ds[idx]
            assert isinstance(label, int)
            assert label == _expected_class_to_idx()[cls_name]
            assert tensor.shape == (3, 8, 8)

    def test_band_mismatch_guard(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "mismatch"
        rec = record_factory(1, "AnnualCrop", split="train")
        geotiff_writer(data_root / rec.rel_path, make_banded_patch_array(num_bands=13))

        bgr_standardizer = fit_band_standardizer([rec], data_root, ("B02", "B03", "B04"))
        ms_standardizer = fit_band_standardizer([rec], data_root, ALL_BANDS)

        with pytest.raises(ValueError, match="do not match dataset bands"):
            EuroSATDataset([rec], data_root, bands=RGB_BANDS, standardizer=bgr_standardizer)

        with pytest.raises(ValueError, match="do not match dataset bands"):
            EuroSATDataset([rec], data_root, bands=RGB_BANDS, standardizer=ms_standardizer)

    def test_strict_13_band_missing_file_and_invalid_input_guards(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "guards"
        data_root.mkdir()
        rec_missing = record_factory(1, "Highway", split="train")

        with pytest.raises(ValueError, match="records must not be empty"):
            EuroSATDataset([], data_root, bands=RGB_BANDS)
        with pytest.raises(FileNotFoundError):
            EuroSATDataset([rec_missing], tmp_path / "does_not_exist", bands=RGB_BANDS)

        ds_missing = EuroSATDataset([rec_missing], data_root, bands=RGB_BANDS)
        with pytest.raises(FileNotFoundError):
            _ = ds_missing[0]

        rec_three_band = record_factory(2, "Highway", split="train")
        geotiff_writer(data_root / rec_three_band.rel_path, make_banded_patch_array(num_bands=3))
        ds_three_band = EuroSATDataset([rec_three_band], data_root, bands=RGB_BANDS)
        with pytest.raises(ValueError, match="Expected 13 bands"):
            _ = ds_three_band[0]

        rec_nan = record_factory(3, "Highway", split="train")
        nan_arr = np.ones((13, 8, 8), dtype=np.float32)
        nan_arr[3, 1, 2] = np.nan
        geotiff_writer(data_root / rec_nan.rel_path, nan_arr)
        ds_nan = EuroSATDataset([rec_nan], data_root, bands=RGB_BANDS)
        with pytest.raises(ValueError, match="Non-finite"):
            _ = ds_nan[0]

    def test_transform_runs_when_supplied_and_skipped_when_none(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "transform_check"
        raw_arr = make_banded_patch_array(num_bands=13, height=8, width=8)
        train_rec = record_factory(1, "Pasture", split="train")
        val_rec = record_factory(2, "Pasture", split="val")
        geotiff_writer(data_root / train_rec.rel_path, raw_arr)
        geotiff_writer(data_root / val_rec.rel_path, raw_arr)

        std = fit_band_standardizer([train_rec], data_root, RGB_BANDS)
        expected_standardized = torch.from_numpy(std.transform(raw_arr[[3, 2, 1]]))

        # Val/test dataset (transform=None) returns unaugmented standardized values deterministically.
        val_ds = EuroSATDataset([val_rec], data_root, bands=RGB_BANDS, standardizer=std, transform=None)
        val_t1, _ = val_ds[0]
        val_t2, _ = val_ds[0]
        torch.testing.assert_close(val_t1, expected_standardized, rtol=0.0, atol=0.0)
        torch.testing.assert_close(val_t2, expected_standardized, rtol=0.0, atol=0.0)

        # Train dataset with RandomDihedralTransform transforms the standardized tensor.
        seed_everything(0)
        train_ds = EuroSATDataset(
            [train_rec],
            data_root,
            bands=RGB_BANDS,
            standardizer=std,
            transform=RandomDihedralTransform(),
        )
        seen_diff = False
        for _ in range(12):
            train_t, _ = train_ds[0]
            assert train_t.shape == (3, 8, 8)
            assert train_t.dtype == torch.float32
            if not torch.equal(train_t, expected_standardized):
                seen_diff = True
                break
        assert seen_diff

        # Bad transform outputs are caught loudly.
        bad_shape_ds = EuroSATDataset(
            [train_rec], data_root, bands=RGB_BANDS, transform=lambda t: t[0]
        )
        with pytest.raises(ValueError, match="Expected output tensor shape"):
            _ = bad_shape_ds[0]

        bad_dtype_ds = EuroSATDataset(
            [train_rec], data_root, bands=RGB_BANDS, transform=lambda t: t.to(torch.float64)
        )
        with pytest.raises(ValueError, match="Expected float32 tensor"):
            _ = bad_dtype_ds[0]

    @pytest.mark.parametrize("dtype", [np.uint16, np.float32])
    @pytest.mark.parametrize("preload_workers", [1, 2])
    def test_preload_matches_unpreloaded_across_dtypes_and_workers(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
        dtype: type[np.number],
        preload_workers: int,
    ) -> None:
        data_root = tmp_path / f"preload_{np.dtype(dtype).name}_{preload_workers}"
        records: list[SampleRecord] = []
        for idx, cls_name in enumerate(("AnnualCrop", "Forest", "SeaLake")):
            rec = record_factory(idx + 1, cls_name, split="train")
            arr = make_banded_patch_array(num_bands=13, height=8, width=8, offset=idx * 37)
            if dtype is np.float32:
                arr = arr.astype(np.float32) + np.float32(0.25)
            geotiff_writer(data_root / rec.rel_path, arr)
            records.append(rec)

        std = fit_band_standardizer(records, data_root, ALL_BANDS)

        for bands, standardizer in ((ALL_BANDS, None), (ALL_BANDS, std)):
            ds_disk = EuroSATDataset(
                records, data_root, bands=bands, standardizer=standardizer, preload=False
            )
            ds_mem = EuroSATDataset(
                records,
                data_root,
                bands=bands,
                standardizer=standardizer,
                preload=True,
                preload_workers=preload_workers,
            )
            assert ds_mem._cache is not None
            assert ds_mem._cache.dtype == np.dtype(dtype)
            assert len(ds_mem) == len(ds_disk) == 3

            for i in range(len(records)):
                t_disk, lbl_disk = ds_disk[i]
                t_mem, lbl_mem = ds_mem[i]
                assert t_mem.dtype == torch.float32
                assert t_mem.is_contiguous()
                assert lbl_mem == lbl_disk
                torch.testing.assert_close(t_mem, t_disk, rtol=0.0, atol=0.0)

    def test_preload_cache_immutability(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "preload_immutable"
        rec = record_factory(1, "River", split="train")
        geotiff_writer(data_root / rec.rel_path, make_banded_patch_array(num_bands=13, offset=15))

        ds = EuroSATDataset([rec], data_root, bands=RGB_BANDS, preload=True)
        out1, lbl1 = ds[0]
        expected = out1.clone()
        assert torch.any(expected != 0.0)

        out1.zero_()
        out2, lbl2 = ds[0]
        assert lbl2 == lbl1
        torch.testing.assert_close(out2, expected, rtol=0.0, atol=0.0)
        assert not torch.equal(out1, out2)

    def test_preload_rejects_mismatched_shapes_and_dtypes(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        # Shape mismatch across preloaded patches.
        shape_root = tmp_path / "preload_shape_mismatch"
        r1 = record_factory(1, "AnnualCrop", split="train")
        r2 = record_factory(2, "Forest", split="train")
        geotiff_writer(shape_root / r1.rel_path, make_banded_patch_array(num_bands=13, height=8, width=8))
        geotiff_writer(shape_root / r2.rel_path, make_banded_patch_array(num_bands=13, height=6, width=6))
        with pytest.raises(ValueError, match="Inconsistent preloaded patch"):
            EuroSATDataset([r1, r2], shape_root, bands=RGB_BANDS, preload=True)

        # Dtype mismatch across preloaded patches.
        dtype_root = tmp_path / "preload_dtype_mismatch"
        d1 = record_factory(1, "AnnualCrop", split="train")
        d2 = record_factory(2, "Forest", split="train")
        geotiff_writer(dtype_root / d1.rel_path, make_banded_patch_array(num_bands=13, height=8, width=8))
        geotiff_writer(
            dtype_root / d2.rel_path,
            make_banded_patch_array(num_bands=13, height=8, width=8).astype(np.float32),
        )
        with pytest.raises(ValueError, match="Inconsistent preloaded patch"):
            EuroSATDataset([d1, d2], dtype_root, bands=RGB_BANDS, preload=True)

    def test_rejects_invalid_preload_and_preload_workers(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "invalid_preload_args"
        rec = record_factory(1, "Pasture", split="train")
        geotiff_writer(data_root / rec.rel_path, make_banded_patch_array(num_bands=13))

        for bad_preload in (1, 0, "true", None):
            with pytest.raises(ValueError, match="preload must be a bool"):
                EuroSATDataset([rec], data_root, bands=RGB_BANDS, preload=bad_preload)  # type: ignore[arg-type]

        for bad_workers in (0, -1, True, False, 1.5):
            with pytest.raises(ValueError, match="preload_workers must be a positive integer"):
                EuroSATDataset(
                    [rec], data_root, bands=RGB_BANDS, preload=False, preload_workers=bad_workers  # type: ignore[arg-type]
                )


def _sample_one_per_class(records: list[SampleRecord]) -> list[SampleRecord]:
    by_class: dict[str, SampleRecord] = {}
    for rec in records:
        if rec.label not in by_class:
            by_class[rec.label] = rec
    missing = [cls_name for cls_name in CLASS_NAMES if cls_name not in by_class]
    assert not missing, f"Missing classes in split: {missing}"
    return [by_class[cls_name] for cls_name in CLASS_NAMES]


@pytest.mark.data
class TestRealEuroSATDataIntegration:
    def test_real_eurosat_patches_rgb_and_ms_across_splits(self) -> None:
        if not REAL_DATA_ROOT.is_dir():
            pytest.skip(f"Real EuroSAT dataset not present at {REAL_DATA_ROOT}")
        if not STRATIFIED_CSV.is_file():
            pytest.skip(f"Split CSV not present at {STRATIFIED_CSV}")

        # Inspect only train and val patches in routine runs; never touch frozen test patches.
        train_recs = _sample_one_per_class(load_split_records(STRATIFIED_CSV, "train"))
        val_recs = _sample_one_per_class(load_split_records(STRATIFIED_CSV, "val"))

        assert len(train_recs) == len(CLASS_NAMES)
        assert len(val_recs) == len(CLASS_NAMES)
        assert {r.label for r in train_recs} == set(CLASS_NAMES)
        assert {r.label for r in val_recs} == set(CLASS_NAMES)

        rgb_std = fit_band_standardizer(train_recs, REAL_DATA_ROOT, RGB_BANDS)
        ms_std = fit_band_standardizer(train_recs, REAL_DATA_ROOT, ALL_BANDS)

        for recs in (train_recs, val_recs):
            rgb_raw_ds = EuroSATDataset(recs, REAL_DATA_ROOT, bands=RGB_BANDS)
            ms_raw_ds = EuroSATDataset(recs, REAL_DATA_ROOT, bands=ALL_BANDS)
            rgb_std_ds = EuroSATDataset(recs, REAL_DATA_ROOT, bands=RGB_BANDS, standardizer=rgb_std)
            ms_std_ds = EuroSATDataset(recs, REAL_DATA_ROOT, bands=ALL_BANDS, standardizer=ms_std)

            seen_labels: list[int] = []
            for i, rec in enumerate(recs):
                rgb_img, rgb_lbl = rgb_raw_ds[i]
                ms_img, ms_lbl = ms_raw_ds[i]
                assert rgb_img.shape == (3, 64, 64)
                assert ms_img.shape == (13, 64, 64)
                assert rgb_img.dtype == torch.float32
                assert ms_img.dtype == torch.float32
                assert bool(torch.isfinite(rgb_img).all())
                assert bool(torch.isfinite(ms_img).all())
                assert rgb_lbl == CLASS_TO_IDX[rec.label]
                assert rgb_lbl == ms_lbl
                seen_labels.append(rgb_lbl)
                torch.testing.assert_close(rgb_img, ms_img[[3, 2, 1]], rtol=0.0, atol=0.0)

                rgb_norm, rgb_norm_lbl = rgb_std_ds[i]
                ms_norm, ms_norm_lbl = ms_std_ds[i]
                assert rgb_norm_lbl == rgb_lbl
                assert ms_norm_lbl == ms_lbl
                assert rgb_norm.shape == (3, 64, 64)
                assert ms_norm.shape == (13, 64, 64)
                assert rgb_norm.dtype == torch.float32
                assert ms_norm.dtype == torch.float32
                assert bool(torch.isfinite(rgb_norm).all())
                assert bool(torch.isfinite(ms_norm).all())

            assert seen_labels == list(range(len(CLASS_NAMES)))
