"""Unit tests for BandStandardizer, leakage guards, dihedral augmentation, and spawn reproducibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from earthvision.dataset import EuroSATDataset
from earthvision.preprocessing import (
    BandStandardizer,
    COPERNICUS_ATTRIBUTION,
    EUROSAT_PATCH_SHAPE,
    NIR_FALSE_COLOR_BANDS,
    RandomDihedralTransform,
    extract_dataset_features,
    fit_band_standardizer,
    make_torch_generator,
    make_worker_init_fn,
    read_band_composite,
    read_patch_bands,
    seed_everything,
)
from earthvision.splits import ALL_BANDS, CLASS_NAMES, RGB_BANDS, SampleRecord


def _run_two_epochs_spawn(
    dataset: EuroSATDataset,
    seed: int,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    seed_everything(seed)
    generator = make_torch_generator(seed)
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=2,
        persistent_workers=False,
        multiprocessing_context="spawn",
        worker_init_fn=make_worker_init_fn(),
        generator=generator,
    )
    epoch1 = [(imgs.clone(), labels.clone()) for imgs, labels in loader]
    epoch2 = [(imgs.clone(), labels.clone()) for imgs, labels in loader]
    return epoch1, epoch2


class TestFitBandStandardizerLeakageAndAccuracy:
    def test_rejects_empty_and_non_train_records(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "data"
        arr = make_banded_patch_array(num_bands=13, height=8, width=8)
        train_rec = record_factory(1, "AnnualCrop", split="train")
        val_rec = record_factory(2, "AnnualCrop", split="val")
        test_rec = record_factory(3, "AnnualCrop", split="test")
        unassigned_rec = record_factory(4, "AnnualCrop", split="unassigned")
        for rec in (train_rec, val_rec, test_rec, unassigned_rec):
            geotiff_writer(data_root / rec.rel_path, arr)

        with pytest.raises(ValueError, match="empty"):
            fit_band_standardizer([], data_root, RGB_BANDS)

        for bad_records in (
            [val_rec],
            [test_rec],
            [unassigned_rec],
            [train_rec, val_rec],
            [train_rec, test_rec],
        ):
            with pytest.raises(ValueError, match="training split only"):
                fit_band_standardizer(bad_records, data_root, RGB_BANDS)

    def test_ignores_extreme_val_and_test_pixel_changes(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "data"
        train_recs = [
            record_factory(1, "AnnualCrop", split="train"),
            record_factory(2, "Forest", split="train"),
        ]
        val_rec = record_factory(3, "AnnualCrop", split="val")
        test_rec = record_factory(4, "Forest", split="test")

        for i, rec in enumerate(train_recs):
            geotiff_writer(
                data_root / rec.rel_path,
                make_banded_patch_array(num_bands=13, height=8, width=8, offset=i * 10),
            )
        geotiff_writer(
            data_root / val_rec.rel_path,
            make_banded_patch_array(num_bands=13, height=8, width=8, offset=20),
        )
        geotiff_writer(
            data_root / test_rec.rel_path,
            make_banded_patch_array(num_bands=13, height=8, width=8, offset=30),
        )

        std_before = fit_band_standardizer(
            train_recs, data_root, ALL_BANDS, split_source="synthetic.csv"
        )

        # Rewrite val and test patches with values orders of magnitude larger.
        extreme = np.full((13, 8, 8), 65_000, dtype=np.uint16)
        geotiff_writer(data_root / val_rec.rel_path, extreme)
        geotiff_writer(data_root / test_rec.rel_path, extreme)

        std_after = fit_band_standardizer(
            train_recs, data_root, ALL_BANDS, split_source="synthetic.csv"
        )

        assert std_before.split_source == "synthetic.csv"
        np.testing.assert_allclose(std_after.mean, std_before.mean, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(std_after.std, std_before.std, rtol=0.0, atol=0.0)

    def test_large_offset_chan_variance_matches_float64_reference(
        self,
        tmp_path: Path,
        geotiff_writer,
        record_factory,
    ) -> None:
        data_root = tmp_path / "large_offset"
        rng = np.random.default_rng(1234)
        patches: list[np.ndarray] = []
        records: list[SampleRecord] = []

        # Baseline near 60_000 with small variations (naive float32 E[X^2]-E[X]^2 loses precision here).
        for idx, patch_shift in enumerate((0, 1, 10, 2)):
            arr = (
                np.uint16(60_000 + patch_shift)
                + rng.integers(0, 4, size=(13, 8, 8), dtype=np.uint16)
            )
            rec = record_factory(idx + 1, "River", split="train")
            geotiff_writer(data_root / rec.rel_path, arr)
            patches.append(arr)
            records.append(rec)

        standardizer = fit_band_standardizer(records, data_root, ALL_BANDS)

        stacked = np.concatenate([p.reshape(13, -1) for p in patches], axis=1).astype(np.float64)
        expected_mean = stacked.mean(axis=1).astype(np.float32)
        expected_std = stacked.std(axis=1, ddof=0).astype(np.float32)

        np.testing.assert_allclose(standardizer.mean, expected_mean, rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(standardizer.std, expected_std, rtol=1e-6, atol=1e-6)

    def test_fit_validation_errors(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        with pytest.raises(FileNotFoundError):
            fit_band_standardizer(
                [record_factory(1, "AnnualCrop", split="train")],
                tmp_path / "missing",
                RGB_BANDS,
            )

        data_root = tmp_path / "bad_data"
        data_root.mkdir()
        rec = record_factory(1, "AnnualCrop", split="train")
        with pytest.raises(FileNotFoundError):
            fit_band_standardizer([rec], data_root, RGB_BANDS)

        geotiff_writer(data_root / rec.rel_path, make_banded_patch_array(num_bands=3))
        with pytest.raises(ValueError, match="Expected 13 bands"):
            fit_band_standardizer([rec], data_root, RGB_BANDS)

        nan_arr = np.ones((13, 8, 8), dtype=np.float32)
        nan_arr[3, 0, 0] = np.nan
        geotiff_writer(data_root / rec.rel_path, nan_arr)
        with pytest.raises(ValueError, match="Non-finite"):
            fit_band_standardizer([rec], data_root, RGB_BANDS)

    def test_max_workers_2_matches_max_workers_1_bit_identical(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "concurrent_fit"
        records: list[SampleRecord] = []
        for idx in range(6):
            rec = record_factory(idx + 1, CLASS_NAMES[idx], split="train")
            arr = make_banded_patch_array(num_bands=13, height=8, width=8, offset=idx * 37 + 5)
            geotiff_writer(data_root / rec.rel_path, arr)
            records.append(rec)

        std_seq = fit_band_standardizer(records, data_root, ALL_BANDS, max_workers=1)
        std_par = fit_band_standardizer(records, data_root, ALL_BANDS, max_workers=2)

        assert np.array_equal(std_par.mean, std_seq.mean)
        assert np.array_equal(std_par.std, std_seq.std)

    @pytest.mark.parametrize("bad_workers", [0, -1, True, False, 1.5])
    def test_rejects_invalid_max_workers(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
        bad_workers: object,
    ) -> None:
        data_root = tmp_path / "bad_workers"
        rec = record_factory(1, "AnnualCrop", split="train")
        geotiff_writer(data_root / rec.rel_path, make_banded_patch_array())
        with pytest.raises(ValueError, match="max_workers"):
            fit_band_standardizer([rec], data_root, RGB_BANDS, max_workers=bad_workers)  # type: ignore[arg-type]


class TestReadPatchBands:
    def test_valid_band_selection_order_and_native_dtype(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
    ) -> None:
        patch_path = tmp_path / "patch.tif"
        full_arr = make_banded_patch_array(num_bands=13, height=8, width=8, offset=11)
        geotiff_writer(patch_path, full_arr)

        # RGB_BANDS = ("B04", "B03", "B02") -> 1-based rasterio indices (4, 3, 2).
        selected = read_patch_bands(patch_path, (4, 3, 2))
        assert selected.shape == (3, 8, 8)
        assert selected.dtype == np.uint16
        np.testing.assert_array_equal(selected[0], full_arr[3])
        np.testing.assert_array_equal(selected[1], full_arr[2])
        np.testing.assert_array_equal(selected[2], full_arr[1])

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_patch_bands(tmp_path / "missing.tif", (1,))

    def test_non_13_band_geotiff_raises_value_error(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
    ) -> None:
        patch_path = tmp_path / "three_band.tif"
        geotiff_writer(patch_path, make_banded_patch_array(num_bands=3))
        with pytest.raises(ValueError, match="Expected 13 bands"):
            read_patch_bands(patch_path, (1, 2, 3))

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_non_finite_pixel_values_raise_value_error(
        self,
        tmp_path: Path,
        geotiff_writer,
        bad_val: float,
    ) -> None:
        patch_path = tmp_path / "nonfinite.tif"
        arr = np.ones((13, 8, 8), dtype=np.float32)
        arr[2, 3, 4] = bad_val
        geotiff_writer(patch_path, arr)
        with pytest.raises(ValueError, match="Non-finite"):
            read_patch_bands(patch_path, (3,))

    @pytest.mark.parametrize("bad_indices", [(), (0,), (14,), (-1,), (1, 14)])
    def test_invalid_or_empty_rasterio_indices_raise_value_error(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        bad_indices: tuple[int, ...],
    ) -> None:
        patch_path = tmp_path / "valid.tif"
        geotiff_writer(patch_path, make_banded_patch_array())
        with pytest.raises(ValueError, match="rasterio_indices"):
            read_patch_bands(patch_path, bad_indices)


class TestPreprocessingConstantsAndReadBandComposite:
    def test_display_constants_have_expected_values(self) -> None:
        assert isinstance(COPERNICUS_ATTRIBUTION, str)
        assert "Copernicus Sentinel" in COPERNICUS_ATTRIBUTION
        assert NIR_FALSE_COLOR_BANDS == ("B08", "B04", "B03")
        assert EUROSAT_PATCH_SHAPE == (64, 64)

    def test_read_band_composite_rgb_and_nir_order_scaling_and_clipping(
        self,
        tmp_path: Path,
        geotiff_writer,
    ) -> None:
        patch_path = tmp_path / "composite.tif"
        arr = np.zeros((13, 64, 64), dtype=np.float32)
        # B02=idx 1, B03=idx 2, B04=idx 3, B08=idx 7
        arr[1] = -200.0   # clipped to 0.0
        arr[2] = 1375.0   # 1375 / 2750 = 0.5
        arr[3] = 5500.0   # clipped to 1.0
        arr[7] = 1750.0   # 1750 / 3500 = 0.5
        geotiff_writer(patch_path, arr)

        rgb = read_band_composite(
            patch_path,
            RGB_BANDS,
            scale_dn=2750.0,
            expected_spatial_shape=EUROSAT_PATCH_SHAPE,
        )
        assert rgb.shape == (64, 64, 3)
        assert rgb.dtype == np.float32
        assert rgb.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(rgb[:, :, 0], 1.0, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(rgb[:, :, 1], 0.5, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(rgb[:, :, 2], 0.0, rtol=0.0, atol=0.0)

        nir = read_band_composite(
            patch_path,
            NIR_FALSE_COLOR_BANDS,
            scale_dn=3500.0,
            expected_spatial_shape=EUROSAT_PATCH_SHAPE,
        )
        assert nir.shape == (64, 64, 3)
        assert nir.dtype == np.float32
        assert nir.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(nir[:, :, 0], 0.5, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(nir[:, :, 1], 1.0, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(nir[:, :, 2], 1375.0 / 3500.0, rtol=1e-6, atol=1e-6)

    def test_read_band_composite_rejects_invalid_inputs_and_shape_mismatch(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
    ) -> None:
        patch_32 = tmp_path / "patch_32.tif"
        geotiff_writer(patch_32, make_banded_patch_array(num_bands=13, height=32, width=32))

        with pytest.raises(FileNotFoundError):
            read_band_composite(tmp_path / "missing.tif", RGB_BANDS)

        for bad_bands in ("B04", b"B04", (), ("B04", "B03"), ("B04", "B03", "B02", "B08")):
            with pytest.raises(ValueError, match="bands"):
                read_band_composite(patch_32, bad_bands)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="Unknown"):
            read_band_composite(patch_32, ("B04", "B03", "B99"))

        for bad_scale in (0.0, -10.0, float("nan"), float("inf"), float("-inf"), True, False, "2750"):
            with pytest.raises(ValueError, match="scale_dn"):
                read_band_composite(patch_32, RGB_BANDS, scale_dn=bad_scale)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="Expected spatial shape"):
            read_band_composite(patch_32, RGB_BANDS, expected_spatial_shape=EUROSAT_PATCH_SHAPE)

        # Without constraint, (32, 32) succeeds.
        unconstrained = read_band_composite(patch_32, RGB_BANDS, expected_spatial_shape=None)
        assert unconstrained.shape == (32, 32, 3)

        bad_band_count = tmp_path / "three_band.tif"
        geotiff_writer(bad_band_count, make_banded_patch_array(num_bands=3, height=64, width=64))
        with pytest.raises(ValueError, match="Expected 13 bands"):
            read_band_composite(bad_band_count, RGB_BANDS)

        nonfinite = np.ones((13, 64, 64), dtype=np.float32)
        nonfinite[3, 1, 2] = np.nan
        nonfinite_path = tmp_path / "nonfinite.tif"
        geotiff_writer(nonfinite_path, nonfinite)
        with pytest.raises(ValueError, match="Non-finite"):
            read_band_composite(nonfinite_path, RGB_BANDS)


class TestExtractDatasetFeatures:
    def test_preserves_order_dtypes_and_matches_concurrent_workers(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "feat_data"
        # Deliberately non-alphabetical class/rel_path order to guard against sorting bugs.
        ordered_classes = ("SeaLake", "AnnualCrop", "River", "Forest", "Highway")
        records: list[SampleRecord] = []
        expected_rows: list[np.ndarray] = []

        def _band_means(patch: np.ndarray) -> np.ndarray:
            return patch.astype(np.float64).mean(axis=(1, 2))

        for idx, cls_name in enumerate(ordered_classes):
            rec = record_factory(idx + 10, cls_name, split="val")
            arr = make_banded_patch_array(num_bands=13, height=8, width=8, offset=idx * 41 + 3)
            geotiff_writer(data_root / rec.rel_path, arr)
            records.append(rec)
            # RGB_BANDS = (B04, B03, B02) -> 0-based indices (3, 2, 1)
            expected_rows.append(_band_means(arr[[3, 2, 1]]).astype(np.float32))

        x1, y1 = extract_dataset_features(
            records, data_root, RGB_BANDS, _band_means, max_workers=1
        )
        x2, y2 = extract_dataset_features(
            records, data_root, RGB_BANDS, _band_means, max_workers=2
        )

        assert x1.shape == (5, 3)
        assert x1.dtype == np.float32
        assert x1.flags["C_CONTIGUOUS"]
        assert y1.shape == (5,)
        assert y1.dtype == np.int64
        np.testing.assert_array_equal(y1, np.array([r.label_idx for r in records], dtype=np.int64))
        np.testing.assert_allclose(x1, np.vstack(expected_rows), rtol=0.0, atol=0.0)
        assert np.array_equal(x2, x1)
        assert np.array_equal(y2, y1)

    def test_rejects_inconsistent_feature_lengths(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "bad_len"
        recs = [
            record_factory(1, "AnnualCrop", split="train"),
            record_factory(2, "Forest", split="train"),
        ]
        for idx, rec in enumerate(recs):
            geotiff_writer(data_root / rec.rel_path, make_banded_patch_array(offset=idx * 10))

        def _varying_len(patch: np.ndarray) -> np.ndarray:
            if float(patch[0, 0, 0]) < 3005.0:
                return np.array([1.0, 2.0], dtype=np.float32)
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

        with pytest.raises(ValueError, match="Inconsistent feature length"):
            extract_dataset_features(recs, data_root, RGB_BANDS, _varying_len, max_workers=1)

    @pytest.mark.parametrize("bad_feat_val", [np.nan, np.inf, -np.inf])
    def test_rejects_non_finite_features(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
        bad_feat_val: float,
    ) -> None:
        data_root = tmp_path / "nonfinite_feat"
        rec = record_factory(1, "AnnualCrop", split="train")
        geotiff_writer(data_root / rec.rel_path, make_banded_patch_array())

        def _bad_fn(_patch: np.ndarray) -> np.ndarray:
            return np.array([1.0, bad_feat_val], dtype=np.float32)

        with pytest.raises(ValueError, match="Non-finite"):
            extract_dataset_features([rec], data_root, RGB_BANDS, _bad_fn)

    def test_rejects_non_callable_and_invalid_workers(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "bad_args"
        rec = record_factory(1, "AnnualCrop", split="train")
        geotiff_writer(data_root / rec.rel_path, make_banded_patch_array())

        with pytest.raises(TypeError, match="callable"):
            extract_dataset_features([rec], data_root, RGB_BANDS, "not_callable")  # type: ignore[arg-type]
        for bad_workers in (0, -1, True):
            with pytest.raises(ValueError, match="max_workers"):
                extract_dataset_features(
                    [rec],
                    data_root,
                    RGB_BANDS,
                    lambda p: p.mean(axis=(1, 2)),
                    max_workers=bad_workers,  # type: ignore[arg-type]
                )


class TestBandStandardizer:
    def test_transform_inverse_constant_and_near_constant_bands(
        self,
        tmp_path: Path,
        geotiff_writer,
        record_factory,
    ) -> None:
        # Band 0: exact constant 1234.0; Band 1: near-constant 1e-9 noise (< eps=1e-6); Band 2: normal spread.
        data_root = tmp_path / "const_noise"
        arr = np.zeros((13, 8, 8), dtype=np.float32)
        arr[0, :, :] = 1234.0
        arr[1, :4, :] = 0.0
        arr[1, 4:, :] = 1e-9
        arr[2] = np.arange(64, dtype=np.float32).reshape(8, 8) * 10.0

        rec = record_factory(1, "SeaLake", split="train")
        geotiff_writer(data_root / rec.rel_path, arr)

        bands = ("B01", "B02", "B03")
        std = fit_band_standardizer([rec], data_root, bands, eps=1e-6)
        assert std.std[0] == 0.0
        assert std.std[1] < 1e-6
        np.testing.assert_allclose(std.scale[:2], np.array([1.0, 1.0], dtype=np.float32), rtol=0.0, atol=0.0)

        out = std.transform(arr[:3])
        assert out.shape == (3, 8, 8)
        assert out.dtype == np.float32
        assert out.flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(out))

        # Constant band maps cleanly to 0.0; near-constant noise stays O(1e-9) instead of blowing up.
        np.testing.assert_allclose(out[0], np.zeros((8, 8), dtype=np.float32), rtol=0.0, atol=0.0)
        assert float(np.max(np.abs(out[1]))) < 1e-6
        np.testing.assert_allclose(out[2].mean(), 0.0, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(out[2].std(ddof=0), 1.0, rtol=1e-5, atol=1e-5)

        restored = std.inverse_transform(out)
        assert restored.dtype == np.float32
        assert restored.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(restored, arr[:3], rtol=1e-5, atol=1e-5)

    def test_json_round_trip(self, tmp_path: Path) -> None:
        std = BandStandardizer(
            bands=RGB_BANDS,
            mean=np.array([100.5, 200.25, 300.75], dtype=np.float32),
            std=np.array([12.5, 25.0, 0.0], dtype=np.float32),
            eps=1e-6,
            split_source="data/splits/stratified_random_v1.csv",
        )
        json_path = tmp_path / "stats" / "rgb_standardizer.json"
        std.save_json(json_path)

        raw_text = json_path.read_bytes()
        assert b"\r\n" not in raw_text

        loaded = BandStandardizer.load_json(json_path)
        assert loaded.bands == std.bands
        assert loaded.eps == std.eps
        assert loaded.split_source == std.split_source
        np.testing.assert_allclose(loaded.mean, std.mean, rtol=1e-7, atol=0.0)
        np.testing.assert_allclose(loaded.std, std.std, rtol=1e-7, atol=0.0)

        sample = np.arange(3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8)
        np.testing.assert_allclose(loaded.transform(sample), std.transform(sample), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize(
        "bad_eps",
        [0.0, -1e-6, float("nan"), float("inf"), float("-inf")],
    )
    def test_rejects_non_positive_and_non_finite_eps(self, bad_eps: float) -> None:
        with pytest.raises(ValueError, match="eps must be finite and positive"):
            BandStandardizer(
                bands=("B04",),
                mean=np.array([1.0], dtype=np.float32),
                std=np.array([1.0], dtype=np.float32),
                eps=bad_eps,
            )

    def test_invalid_configurations_and_inputs_raise_loudly(self) -> None:
        with pytest.raises(ValueError):
            BandStandardizer(bands="B04", mean=np.array([1.0]), std=np.array([1.0]))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="eps"):
            BandStandardizer(bands=("B04",), mean=np.array([1.0]), std=np.array([1.0]), eps=0.0)
        with pytest.raises(ValueError, match="shape mismatch"):
            BandStandardizer(bands=RGB_BANDS, mean=np.array([1.0, 2.0]), std=np.array([1.0, 2.0, 3.0]))
        with pytest.raises(ValueError, match="finite"):
            BandStandardizer(bands=("B04",), mean=np.array([np.nan]), std=np.array([1.0]))
        with pytest.raises(ValueError, match="non-negative"):
            BandStandardizer(bands=("B04",), mean=np.array([1.0]), std=np.array([-0.1]))

        std = BandStandardizer(
            bands=RGB_BANDS,
            mean=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            std=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        )
        with pytest.raises(TypeError):
            std.transform([[[1.0]]])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="3D"):
            std.transform(np.ones((8, 8), dtype=np.float32))
        with pytest.raises(ValueError, match="3D"):
            std.transform(np.ones((1, 3, 8, 8), dtype=np.float32))
        with pytest.raises(ValueError, match="Channel count mismatch"):
            std.transform(np.ones((13, 8, 8), dtype=np.float32))
        bad_vals = np.ones((3, 8, 8), dtype=np.float32)
        bad_vals[1, 2, 3] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            std.transform(bad_vals)


class TestRandomDihedralTransform:
    def test_preserves_shape_dtype_contiguity_and_spectral_multiset(self) -> None:
        seed_everything(42)
        tfm = RandomDihedralTransform()
        base = torch.arange(13 * 8 * 8, dtype=torch.float32).reshape(13, 8, 8)
        expected_vectors = sorted(tuple(base[:, r, c].tolist()) for r in range(8) for c in range(8))

        seen_outputs: set[bytes] = set()
        for _ in range(24):
            out = tfm(base)
            assert out.shape == (13, 8, 8)
            assert out.dtype == torch.float32
            assert out.is_contiguous()
            for ch in range(13):
                torch.testing.assert_close(
                    torch.sort(out[ch].reshape(-1)).values,
                    torch.sort(base[ch].reshape(-1)).values,
                    rtol=0.0,
                    atol=0.0,
                )
            out_vectors = sorted(tuple(out[:, r, c].tolist()) for r in range(8) for c in range(8))
            assert out_vectors == expected_vectors
            seen_outputs.add(out.numpy().tobytes())

        assert len(seen_outputs) > 1

    def test_rejects_invalid_types_and_shapes(self) -> None:
        tfm = RandomDihedralTransform()
        with pytest.raises(TypeError):
            tfm(np.ones((3, 8, 8), dtype=np.float32))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="3D"):
            tfm(torch.ones((8, 8), dtype=torch.float32))
        with pytest.raises(ValueError, match="3D"):
            tfm(torch.ones((2, 3, 8, 8), dtype=torch.float32))


class TestSpawnDataLoaderReproducibility:
    def test_spawn_dataloader_reproducible_and_varies_across_epochs(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        record_factory,
    ) -> None:
        data_root = tmp_path / "spawn_data"
        records: list[SampleRecord] = []
        for idx in range(6):
            cls_name = CLASS_NAMES[idx]
            rec = record_factory(idx + 1, cls_name, split="train")
            arr = make_banded_patch_array(num_bands=13, height=8, width=8, offset=idx * 50)
            geotiff_writer(data_root / rec.rel_path, arr)
            records.append(rec)

        standardizer = fit_band_standardizer(records, data_root, ALL_BANDS)
        dataset = EuroSATDataset(
            records=records,
            data_root=data_root,
            bands=ALL_BANDS,
            standardizer=standardizer,
            transform=RandomDihedralTransform(),
        )

        run_a_ep1, run_a_ep2 = _run_two_epochs_spawn(dataset, seed=1234)
        run_b_ep1, run_b_ep2 = _run_two_epochs_spawn(dataset, seed=1234)

        assert len(run_a_ep1) == len(run_b_ep1) == 3
        assert len(run_a_ep2) == len(run_b_ep2) == 3

        # (a) Same seed yields identical augmented batches in both epoch 1 and epoch 2.
        for (imgs_a, lbls_a), (imgs_b, lbls_b) in zip(run_a_ep1, run_b_ep1):
            torch.testing.assert_close(imgs_a, imgs_b, rtol=0.0, atol=0.0)
            torch.testing.assert_close(lbls_a, lbls_b, rtol=0.0, atol=0.0)

        for (imgs_a, lbls_a), (imgs_b, lbls_b) in zip(run_a_ep2, run_b_ep2):
            torch.testing.assert_close(imgs_a, imgs_b, rtol=0.0, atol=0.0)
            torch.testing.assert_close(lbls_a, lbls_b, rtol=0.0, atol=0.0)

        # (b) Epoch 1 augmentations differ from epoch 2 augmentations for the same underlying patches.
        ep1_by_label = {
            int(lbl.item()): img
            for batch_imgs, batch_lbls in run_a_ep1
            for img, lbl in zip(batch_imgs, batch_lbls)
        }
        ep2_by_label = {
            int(lbl.item()): img
            for batch_imgs, batch_lbls in run_a_ep2
            for img, lbl in zip(batch_imgs, batch_lbls)
        }
        assert set(ep1_by_label.keys()) == set(range(6))
        assert set(ep2_by_label.keys()) == set(range(6))
        assert any(
            not torch.equal(ep1_by_label[lbl], ep2_by_label[lbl]) for lbl in range(6)
        )

    def test_seed_everything_deterministic_flag(self) -> None:
        prev_state = torch.are_deterministic_algorithms_enabled()
        try:
            seed_everything(77, deterministic=True)
            assert torch.are_deterministic_algorithms_enabled()
            x1 = torch.rand(4)
            seed_everything(77, deterministic=True)
            x2 = torch.rand(4)
            torch.testing.assert_close(x1, x2, rtol=0.0, atol=0.0)
        finally:
            torch.use_deterministic_algorithms(prev_state)
