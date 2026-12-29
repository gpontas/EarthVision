"""Unit and integrity tests for EuroSAT split generation, validation, and loading."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_transform
from sklearn.neighbors import KDTree

from earthvision.splits import (
    ALL_BANDS,
    CLASS_NAMES,
    CLASS_TO_IDX,
    PROXIMITY_THRESHOLDS_M,
    RGB_BANDS,
    SPLIT_CSV_COLUMNS,
    SampleRecord,
    compute_cross_split_proximity,
    discover_eurosat_records,
    load_split_records,
    make_spatial_group_split,
    make_stratified_random_split,
    resolve_band_indices,
    save_split_csv,
    validate_split_records,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STRATIFIED_CSV = REPO_ROOT / "data" / "splits" / "stratified_random_v1.csv"
SPATIAL_CSV = REPO_ROOT / "data" / "splits" / "spatial_utm25km_v1.csv"


def _make_valid_three_split_records(record_factory) -> list[SampleRecord]:
    return [
        record_factory(1, "AnnualCrop", split="train", spatial_group="EPSG:32632_1_1"),
        record_factory(2, "Forest", split="train", spatial_group="EPSG:32632_1_1"),
        record_factory(3, "AnnualCrop", split="val", spatial_group="EPSG:32632_2_2"),
        record_factory(4, "Forest", split="val", spatial_group="EPSG:32632_2_2"),
        record_factory(5, "AnnualCrop", split="test", spatial_group="EPSG:32632_3_3"),
        record_factory(6, "Forest", split="test", spatial_group="EPSG:32632_3_3"),
    ]


class TestResolveBandIndices:
    def test_rgb_all_and_single_band_indices(self) -> None:
        assert resolve_band_indices(RGB_BANDS) == (3, 2, 1)
        all_idx = resolve_band_indices(ALL_BANDS)
        assert all_idx == tuple(range(13))
        assert ALL_BANDS[12] == "B8A"
        assert all_idx[12] == 12
        assert resolve_band_indices(("B08",)) == (7,)
        assert resolve_band_indices(("B12", "B01")) == (11, 0)

    @pytest.mark.parametrize(
        "bad_bands",
        [
            "B04",
            "",
            b"B04",
            [],
            (),
            ["B99"],
            ["B04", "UNKNOWN"],
            ["B04", "B04"],
            ("B02", "B03", "B02"),
        ],
    )
    def test_rejects_invalid_band_specifications(self, bad_bands: object) -> None:
        with pytest.raises(ValueError):
            resolve_band_indices(bad_bands)  # type: ignore[arg-type]


class TestDiscoverEurosatRecords:
    def test_discover_sorts_and_extracts_spatial_metadata(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        class_dirs_creator,
    ) -> None:
        data_root = tmp_path / "EuroSAT_MS"
        class_dirs_creator(data_root)
        arr = make_banded_patch_array(num_bands=13, height=8, width=8)
        transform = from_origin(500_000.0, 5_000_000.0, 10.0, 10.0)

        for idx, cls_name in enumerate(reversed(CLASS_NAMES)):
            geotiff_writer(
                data_root / cls_name / f"{cls_name}_2.tif",
                arr,
                crs="EPSG:32632",
                transform=transform,
            )
            if idx % 5 == 0:
                geotiff_writer(
                    data_root / cls_name / f"{cls_name}_1.tif",
                    arr,
                    crs="EPSG:32632",
                    transform=transform,
                )

        records_w1 = discover_eurosat_records(data_root, block_size_m=25_000.0, max_workers=1)
        records_w4 = discover_eurosat_records(data_root, block_size_m=25_000.0, max_workers=4)

        assert records_w1 == records_w4
        assert [r.rel_path for r in records_w1] == sorted(r.rel_path for r in records_w1)
        assert len(records_w1) == len(CLASS_NAMES) + 2

        first = records_w1[0]
        assert first.sample_id == "AnnualCrop/AnnualCrop_2"
        assert first.rel_path == "AnnualCrop/AnnualCrop_2.tif"
        assert first.label == "AnnualCrop"
        assert first.label_idx == CLASS_TO_IDX["AnnualCrop"]
        assert first.split == "unassigned"
        assert first.crs == "EPSG:32632"
        assert math.isclose(first.centroid_x, 500_040.0, abs_tol=1e-6)
        assert math.isclose(first.centroid_y, 4_999_960.0, abs_tol=1e-6)
        assert first.spatial_group == "EPSG:32632_20_199"

    def test_discover_validation_errors(
        self,
        tmp_path: Path,
        geotiff_writer,
        make_banded_patch_array,
        class_dirs_creator,
    ) -> None:
        with pytest.raises(FileNotFoundError):
            discover_eurosat_records(tmp_path / "missing_root")

        arr13 = make_banded_patch_array(num_bands=13, height=8, width=8)
        incomplete_root = tmp_path / "incomplete"
        geotiff_writer(incomplete_root / CLASS_NAMES[0] / f"{CLASS_NAMES[0]}_1.tif", arr13)
        with pytest.raises(FileNotFoundError, match="Missing class directory"):
            discover_eurosat_records(incomplete_root)

        empty_cls_root = tmp_path / "empty_cls"
        class_dirs_creator(empty_cls_root)
        with pytest.raises(ValueError, match="No .tif files"):
            discover_eurosat_records(empty_cls_root)

        valid_root = tmp_path / "bad_tifs"
        class_dirs_creator(valid_root)
        for cls_name in CLASS_NAMES:
            geotiff_writer(valid_root / cls_name / f"{cls_name}_1.tif", arr13)

        with pytest.raises(ValueError, match="block_size_m"):
            discover_eurosat_records(valid_root, block_size_m=0.0)
        with pytest.raises(ValueError, match="max_workers"):
            discover_eurosat_records(valid_root, max_workers=0)

        # Replace one file with a 3-band GeoTIFF
        arr3 = make_banded_patch_array(num_bands=3, height=8, width=8)
        geotiff_writer(valid_root / CLASS_NAMES[0] / f"{CLASS_NAMES[0]}_1.tif", arr3)
        with pytest.raises(ValueError, match="Expected 13 bands"):
            discover_eurosat_records(valid_root, max_workers=1)

        # Restore 13 bands but omit CRS
        geotiff_writer(valid_root / CLASS_NAMES[0] / f"{CLASS_NAMES[0]}_1.tif", arr13, crs=None)
        with pytest.raises(ValueError, match="Missing CRS"):
            discover_eurosat_records(valid_root, max_workers=1)


class TestStratifiedAndSpatialSplits:
    def test_stratified_random_split_coverage_balance_and_determinism(
        self, record_factory
    ) -> None:
        classes = CLASS_NAMES[:5]
        records = [
            record_factory(i, cls_name, spatial_group=f"EPSG:32632_{i}_0")
            for cls_name in classes
            for i in range(20)
        ]

        split_a = make_stratified_random_split(
            records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
        )
        split_b = make_stratified_random_split(
            list(reversed(records)), train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
        )
        split_diff = make_stratified_random_split(
            records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=99
        )

        assert split_a == split_b
        assert [r.split for r in split_a] != [r.split for r in split_diff]

        by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
        for r in split_a:
            by_split[r.split].add(r.sample_id)

        all_ids = {r.sample_id for r in records}
        assert by_split["train"] | by_split["val"] | by_split["test"] == all_ids
        assert not (by_split["train"] & by_split["val"])
        assert not (by_split["train"] & by_split["test"])
        assert not (by_split["val"] & by_split["test"])

        summary = validate_split_records(split_a, require_disjoint_groups=False)
        assert summary["split_counts"] == {"train": 70, "val": 15, "test": 15}
        for cls_name in classes:
            assert summary["class_counts_by_split"]["train"][cls_name] == 14
            assert summary["class_counts_by_split"]["val"][cls_name] == 3
            assert summary["class_counts_by_split"]["test"][cls_name] == 3
            assert math.isclose(summary["class_ratios_by_split"]["train"][cls_name], 0.70, abs_tol=1e-6)
            assert math.isclose(summary["class_ratios_by_split"]["val"][cls_name], 0.15, abs_tol=1e-6)
            assert math.isclose(summary["class_ratios_by_split"]["test"][cls_name], 0.15, abs_tol=1e-6)

    def test_stratified_random_split_rejects_bad_inputs(self, record_factory) -> None:
        records = [record_factory(i, "AnnualCrop") for i in range(10)]
        with pytest.raises(ValueError, match="strictly positive"):
            make_stratified_random_split(records, train_ratio=0.0, val_ratio=0.5, test_ratio=0.5)
        with pytest.raises(ValueError, match="sum to 1.0"):
            make_stratified_random_split(records, train_ratio=0.6, val_ratio=0.2, test_ratio=0.1)
        with pytest.raises(ValueError, match="empty"):
            make_stratified_random_split([])
        with pytest.raises(ValueError, match="Duplicate sample_id"):
            make_stratified_random_split([records[0], records[0]])

    def test_spatial_group_split_disjoint_groups_stratification_and_determinism(
        self, record_factory
    ) -> None:
        classes = CLASS_NAMES[:3]
        records: list[SampleRecord] = []
        idx = 0
        for g in range(20):
            group_id = f"EPSG:32632_{g}_0"
            for cls_name in classes:
                records.append(record_factory(idx, cls_name, spatial_group=group_id))
                idx += 1

        split_a = make_spatial_group_split(
            records,
            n_outer_splits=20,
            train_folds=tuple(range(14)),
            holdout_splits=2,
            seed=42,
            class_ratio_tolerance=0.05,
        )
        split_b = make_spatial_group_split(
            list(reversed(records)),
            n_outer_splits=20,
            train_folds=tuple(range(14)),
            holdout_splits=2,
            seed=42,
            class_ratio_tolerance=0.05,
        )
        split_diff = make_spatial_group_split(
            records,
            n_outer_splits=20,
            train_folds=tuple(range(14)),
            holdout_splits=2,
            seed=7,
            class_ratio_tolerance=0.05,
        )

        assert split_a == split_b
        assert [r.split for r in split_a] != [r.split for r in split_diff]

        groups_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
        ids_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
        for r in split_a:
            groups_by_split[r.split].add(r.spatial_group)
            ids_by_split[r.split].add(r.sample_id)

        assert ids_by_split["train"] | ids_by_split["val"] | ids_by_split["test"] == {
            r.sample_id for r in records
        }
        assert not (ids_by_split["train"] & ids_by_split["val"])
        assert not (ids_by_split["train"] & ids_by_split["test"])
        assert not (ids_by_split["val"] & ids_by_split["test"])

        assert not (groups_by_split["train"] & groups_by_split["val"])
        assert not (groups_by_split["train"] & groups_by_split["test"])
        assert not (groups_by_split["val"] & groups_by_split["test"])

        summary = validate_split_records(split_a, require_disjoint_groups=True)
        for cls_name in classes:
            assert math.isclose(summary["class_ratios_by_split"]["train"][cls_name], 0.70, abs_tol=0.05)
            assert math.isclose(summary["class_ratios_by_split"]["val"][cls_name], 0.15, abs_tol=0.05)
            assert math.isclose(summary["class_ratios_by_split"]["test"][cls_name], 0.15, abs_tol=0.05)

    def test_spatial_group_split_error_cases(self, record_factory) -> None:
        records = [
            record_factory(i, CLASS_NAMES[i % 2], spatial_group=f"EPSG:32632_{i // 2}_0")
            for i in range(10)
        ]

        with pytest.raises(ValueError, match="n_outer_splits"):
            make_spatial_group_split(records, n_outer_splits=2, train_folds=(0,))
        with pytest.raises(ValueError, match="holdout_splits"):
            make_spatial_group_split(records, n_outer_splits=5, train_folds=(0, 1, 2), holdout_splits=3)
        with pytest.raises(ValueError, match="class_ratio_tolerance"):
            make_spatial_group_split(
                records, n_outer_splits=5, train_folds=(0, 1, 2), class_ratio_tolerance=0.0
            )
        with pytest.raises(ValueError, match="train_folds"):
            make_spatial_group_split(records, n_outer_splits=5, train_folds=())
        with pytest.raises(ValueError, match="At least 2 outer folds"):
            make_spatial_group_split(records, n_outer_splits=5, train_folds=(0, 1, 2, 3))

        empty_group_records = [
            record_factory(i, "AnnualCrop", spatial_group="") for i in range(10)
        ]
        with pytest.raises(ValueError, match="non-empty spatial_group"):
            make_spatial_group_split(empty_group_records, n_outer_splits=5, train_folds=(0, 1, 2))

        # A rare class placed in only 1 spatial group cannot appear in all 3 splits.
        unbalanced = [
            record_factory(i, "AnnualCrop", spatial_group=f"EPSG:32632_{i}_0")
            for i in range(10)
        ] + [record_factory(99, "SeaLake", spatial_group="EPSG:32632_0_0")]
        with pytest.raises(ValueError):
            make_spatial_group_split(
                unbalanced, n_outer_splits=5, train_folds=(0, 1, 2), class_ratio_tolerance=0.05
            )

    def test_spatial_group_split_rejects_duplicate_train_folds(self, record_factory) -> None:
        records = [
            record_factory(i, CLASS_NAMES[i % 2], spatial_group=f"EPSG:32632_{i // 2}_0")
            for i in range(10)
        ]
        with pytest.raises(ValueError, match="Duplicate fold indices"):
            make_spatial_group_split(records, n_outer_splits=5, train_folds=(0, 0, 1))
        with pytest.raises(ValueError, match="Duplicate fold indices"):
            make_spatial_group_split(records, n_outer_splits=5, train_folds=(0, 1, 2, 2))


class TestValidateAndCsvRoundTrip:
    def test_validate_split_records_failure_cases(self, record_factory) -> None:
        base = _make_valid_three_split_records(record_factory)
        summary = validate_split_records(base, require_disjoint_groups=True)
        assert summary["total"] == 6
        assert summary["split_counts"] == {"train": 2, "val": 2, "test": 2}

        with pytest.raises(ValueError, match="empty"):
            validate_split_records([])

        bad_split = list(base)
        bad_split[0] = record_factory(1, "AnnualCrop", split="valid", spatial_group="EPSG:32632_1_1")
        with pytest.raises(ValueError, match="Invalid split"):
            validate_split_records(bad_split)

        bad_label_idx = list(base)
        bad_label_idx[0] = SampleRecord(
            sample_id="AnnualCrop/AnnualCrop_1",
            rel_path="AnnualCrop/AnnualCrop_1.tif",
            label="AnnualCrop",
            label_idx=9,
            split="train",
            crs="EPSG:32632",
            centroid_x=0.0,
            centroid_y=0.0,
            spatial_group="EPSG:32632_1_1",
        )
        with pytest.raises(ValueError, match="Invalid label/label_idx"):
            validate_split_records(bad_label_idx)

        dup_id = list(base)
        dup_id[2] = SampleRecord(
            sample_id=base[0].sample_id,
            rel_path="AnnualCrop/AnnualCrop_999.tif",
            label="AnnualCrop",
            label_idx=0,
            split="val",
            crs="EPSG:32632",
            centroid_x=0.0,
            centroid_y=0.0,
            spatial_group="EPSG:32632_2_2",
        )
        with pytest.raises(ValueError, match="Duplicate sample_id"):
            validate_split_records(dup_id)

        dup_path = list(base)
        dup_path[2] = SampleRecord(
            sample_id="AnnualCrop/AnnualCrop_999",
            rel_path=base[0].rel_path,
            label="AnnualCrop",
            label_idx=0,
            split="val",
            crs="EPSG:32632",
            centroid_x=0.0,
            centroid_y=0.0,
            spatial_group="EPSG:32632_2_2",
        )
        with pytest.raises(ValueError, match="Duplicate rel_path"):
            validate_split_records(dup_path)

        missing_test = [r for r in base if r.split != "test"]
        with pytest.raises(ValueError, match="Split 'test' is empty"):
            validate_split_records(missing_test)

        overlap_group = list(base)
        overlap_group[2] = record_factory(
            3, "AnnualCrop", split="val", spatial_group="EPSG:32632_1_1"
        )
        with pytest.raises(ValueError, match="Spatial group overlap"):
            validate_split_records(overlap_group, require_disjoint_groups=True)

        empty_group = list(base)
        empty_group[2] = record_factory(3, "AnnualCrop", split="val", spatial_group="")
        with pytest.raises(ValueError, match="Empty spatial_group"):
            validate_split_records(empty_group, require_disjoint_groups=True)

    def test_save_and_load_split_csv_round_trip_and_guards(
        self, tmp_path: Path, record_factory
    ) -> None:
        records = list(reversed(_make_valid_three_split_records(record_factory)))
        csv_path = tmp_path / "splits" / "test_split.csv"
        save_split_csv(records, csv_path)

        raw_bytes = csv_path.read_bytes()
        assert b"\r\n" not in raw_bytes
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames or ()) == SPLIT_CSV_COLUMNS
            rows = list(reader)
        assert [row["rel_path"] for row in rows] == sorted(r.rel_path for r in records)

        train_loaded = load_split_records(csv_path, "train", require_disjoint_groups=True)
        val_loaded = load_split_records(csv_path, "val", require_disjoint_groups=True)
        test_loaded = load_split_records(
            csv_path, "test", allow_test=True, require_disjoint_groups=True
        )

        expected_by_split = {
            split_name: sorted(
                (r for r in records if r.split == split_name), key=lambda r: r.rel_path
            )
            for split_name in ("train", "val", "test")
        }
        for loaded, expected in (
            (train_loaded, expected_by_split["train"]),
            (val_loaded, expected_by_split["val"]),
            (test_loaded, expected_by_split["test"]),
        ):
            assert loaded == expected

        with pytest.raises(ValueError, match="allow_test=True"):
            load_split_records(csv_path, "test")
        with pytest.raises(ValueError, match="Unknown split"):
            load_split_records(csv_path, "valid")  # type: ignore[arg-type]
        with pytest.raises(FileNotFoundError):
            load_split_records(tmp_path / "missing.csv", "train")

    def test_load_split_records_validates_whole_csv(
        self, tmp_path: Path, record_factory
    ) -> None:
        # Duplicate sample_id between val and test must fail even when loading split="train".
        records = _make_valid_three_split_records(record_factory)
        corrupted = list(records)
        corrupted[4] = SampleRecord(
            sample_id=records[2].sample_id,
            rel_path="AnnualCrop/AnnualCrop_999.tif",
            label="AnnualCrop",
            label_idx=0,
            split="test",
            crs="EPSG:32632",
            centroid_x=500_040.0,
            centroid_y=4_999_960.0,
            spatial_group="EPSG:32632_3_3",
        )
        dup_csv = tmp_path / "dup.csv"
        save_split_csv(corrupted, dup_csv)
        with pytest.raises(ValueError, match="Duplicate sample_id"):
            load_split_records(dup_csv, "train")

        # Bad column schema must raise ValueError.
        bad_cols_csv = tmp_path / "bad_cols.csv"
        bad_cols_csv.write_text("sample_id,rel_path,split\na,b,train\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Unexpected columns"):
            load_split_records(bad_cols_csv, "train")

    def test_load_split_records_rejects_malformed_csv_rows(
        self, tmp_path: Path, record_factory
    ) -> None:
        records = _make_valid_three_split_records(record_factory)
        base_csv = tmp_path / "base.csv"
        save_split_csv(records, base_csv)
        base_lines = base_csv.read_text(encoding="utf-8").splitlines()

        # Truncated row missing only the last column (8 fields instead of 9 -> spatial_group=None).
        truncated_last_csv = tmp_path / "truncated_last.csv"
        lines_trunc_last = list(base_lines)
        lines_trunc_last[-1] = lines_trunc_last[-1].rsplit(",", 1)[0]
        truncated_last_csv.write_text(
            "\n".join(lines_trunc_last) + "\n", encoding="utf-8", newline="\n"
        )
        with pytest.raises(ValueError, match="Malformed CSV row"):
            load_split_records(truncated_last_csv, "train", validate=False)

        # Truncated row missing multiple trailing columns (6 fields instead of 9).
        truncated_multi_csv = tmp_path / "truncated_multi.csv"
        lines_trunc_multi = list(base_lines)
        lines_trunc_multi[1] = ",".join(lines_trunc_multi[1].split(",")[:6])
        truncated_multi_csv.write_text(
            "\n".join(lines_trunc_multi) + "\n", encoding="utf-8", newline="\n"
        )
        with pytest.raises(ValueError, match="Malformed CSV row"):
            load_split_records(truncated_multi_csv, "train")

        # Row with an extra trailing column (10 fields instead of 9 -> DictReader key None).
        extra_col_csv = tmp_path / "extra_col.csv"
        lines_extra = list(base_lines)
        lines_extra[-1] = f"{lines_extra[-1]},unexpected_extra"
        extra_col_csv.write_text("\n".join(lines_extra) + "\n", encoding="utf-8", newline="\n")
        with pytest.raises(ValueError, match="Malformed CSV row"):
            load_split_records(extra_col_csv, "train")

    def test_compute_cross_split_proximity(self, record_factory) -> None:
        records = [
            record_factory(
                1, "AnnualCrop", split="train", centroid_x=500_000.0, centroid_y=5_000_000.0
            ),
            record_factory(
                2, "Forest", split="val", centroid_x=500_500.0, centroid_y=5_000_000.0
            ),
            record_factory(
                3, "River", split="test", centroid_x=502_000.0, centroid_y=5_000_000.0
            ),
        ]
        prox = compute_cross_split_proximity(records)
        assert prox["val_to_train"]["count"] == 1
        assert prox["val_to_train"]["under_640m"] == 1
        assert prox["val_to_train"]["min_m"] < 640.0
        assert prox["test_to_train"]["count"] == 1
        assert prox["test_to_train"]["under_640m"] == 0
        assert prox["test_to_train"]["under_5000m"] == 1

    def test_compute_cross_split_proximity_rejects_missing_splits(self, record_factory) -> None:
        train_rec = record_factory(1, "AnnualCrop", split="train")
        val_rec = record_factory(2, "Forest", split="val")
        test_rec = record_factory(3, "River", split="test")

        with pytest.raises(ValueError, match="without train"):
            compute_cross_split_proximity([])
        with pytest.raises(ValueError, match="without train"):
            compute_cross_split_proximity([val_rec, test_rec])
        with pytest.raises(ValueError, match="without 'val'"):
            compute_cross_split_proximity([train_rec, test_rec])
        with pytest.raises(ValueError, match="without 'test'"):
            compute_cross_split_proximity([train_rec, val_rec])

    def test_compute_cross_split_proximity_matches_exact_ecef_kdtree(
        self, record_factory
    ) -> None:
        assert PROXIMITY_THRESHOLDS_M == (640.0, 1000.0, 5000.0)

        # Analytic equatorial case (EPSG:4326, lat=0 => ECEF = (a*cos(lon), a*sin(lon), 0)).
        # 3D chord distance for angular offset dlon is d = 2 * a * sin(rad(dlon) / 2), a = 6378137.0 m.
        # val offsets from train (0, 0):
        #   0.005 deg -> ~556.597 m (<640)
        #   0.007 deg -> ~779.236 m (640..1000)
        #   0.020 deg -> ~2226.390 m (1000..5000)
        #   0.060 deg -> ~6679.169 m (>=5000)
        # test offsets from train (1.0, 0):
        #   0.004 deg -> ~445.278 m (<640)
        #   0.030 deg -> ~3339.585 m (1000..5000)
        a_m = 6_378_137.0
        eq_records = [
            record_factory(1, "AnnualCrop", split="train", crs="EPSG:4326", centroid_x=0.0, centroid_y=0.0),
            record_factory(2, "AnnualCrop", split="train", crs="EPSG:4326", centroid_x=1.0, centroid_y=0.0),
            record_factory(3, "Forest", split="val", crs="EPSG:4326", centroid_x=0.005, centroid_y=0.0),
            record_factory(4, "Forest", split="val", crs="EPSG:4326", centroid_x=0.007, centroid_y=0.0),
            record_factory(5, "Forest", split="val", crs="EPSG:4326", centroid_x=0.020, centroid_y=0.0),
            record_factory(6, "Forest", split="val", crs="EPSG:4326", centroid_x=0.060, centroid_y=0.0),
            record_factory(7, "River", split="test", crs="EPSG:4326", centroid_x=1.004, centroid_y=0.0),
            record_factory(8, "River", split="test", crs="EPSG:4326", centroid_x=1.030, centroid_y=0.0),
        ]
        eq_prox = compute_cross_split_proximity(eq_records)

        val_expected_dists = np.array(
            [2.0 * a_m * math.sin(math.radians(dlon) / 2.0) for dlon in (0.005, 0.007, 0.020, 0.060)]
        )
        test_expected_dists = np.array(
            [2.0 * a_m * math.sin(math.radians(dlon) / 2.0) for dlon in (0.004, 0.030)]
        )
        assert eq_prox["val_to_train"] == {
            "count": 4,
            "min_m": round(float(np.min(val_expected_dists)), 2),
            "p05_m": round(float(np.percentile(val_expected_dists, 5)), 2),
            "median_m": round(float(np.median(val_expected_dists)), 2),
            "under_640m": 1,
            "under_640m_pct": 25.0,
            "under_1000m": 2,
            "under_1000m_pct": 50.0,
            "under_5000m": 3,
            "under_5000m_pct": 75.0,
        }
        assert eq_prox["test_to_train"] == {
            "count": 2,
            "min_m": round(float(np.min(test_expected_dists)), 2),
            "p05_m": round(float(np.percentile(test_expected_dists, 5)), 2),
            "median_m": round(float(np.median(test_expected_dists)), 2),
            "under_640m": 1,
            "under_640m_pct": 50.0,
            "under_1000m": 1,
            "under_1000m_pct": 50.0,
            "under_5000m": 2,
            "under_5000m_pct": 100.0,
        }

        # Multi-CRS UTM case (EPSG:32632 + EPSG:32633) verified independently via EPSG:4978 + KDTree.
        utm_records = [
            record_factory(10, "AnnualCrop", split="train", crs="EPSG:32632", centroid_x=500_000.0, centroid_y=5_000_000.0),
            record_factory(11, "AnnualCrop", split="train", crs="EPSG:32633", centroid_x=400_000.0, centroid_y=5_200_000.0),
            record_factory(12, "Forest", split="val", crs="EPSG:32632", centroid_x=500_400.0, centroid_y=5_000_300.0),
            record_factory(13, "Forest", split="val", crs="EPSG:32632", centroid_x=500_800.0, centroid_y=5_000_000.0),
            record_factory(14, "Forest", split="val", crs="EPSG:32633", centroid_x=403_000.0, centroid_y=5_200_000.0),
            record_factory(15, "River", split="test", crs="EPSG:32633", centroid_x=400_500.0, centroid_y=5_200_000.0),
            record_factory(16, "River", split="test", crs="EPSG:32632", centroid_x=510_000.0, centroid_y=5_000_000.0),
        ]
        utm_prox = compute_cross_split_proximity(utm_records)

        ecef_by_idx = np.empty((len(utm_records), 3), dtype=np.float64)
        for i, rec in enumerate(utm_records):
            ex, ey, ez = warp_transform(rec.crs, "EPSG:4978", [rec.centroid_x], [rec.centroid_y], [0.0])
            ecef_by_idx[i] = [ex[0], ey[0], ez[0]]

        train_ecef = ecef_by_idx[[i for i, r in enumerate(utm_records) if r.split == "train"]]
        ref_tree = KDTree(train_ecef)
        for split_name in ("val", "test"):
            target_ecef = ecef_by_idx[[i for i, r in enumerate(utm_records) if r.split == split_name]]
            ref_dists = ref_tree.query(target_ecef, k=1)[0][:, 0]
            actual = utm_prox[f"{split_name}_to_train"]
            assert actual["count"] == len(ref_dists)
            np.testing.assert_allclose(actual["min_m"], round(float(np.min(ref_dists)), 2), rtol=0.0, atol=1e-2)
            np.testing.assert_allclose(actual["p05_m"], round(float(np.percentile(ref_dists, 5)), 2), rtol=0.0, atol=1e-2)
            np.testing.assert_allclose(actual["median_m"], round(float(np.median(ref_dists)), 2), rtol=0.0, atol=1e-2)
            assert actual["under_640m"] == int(np.sum(ref_dists < 640.0))
            assert actual["under_1000m"] == int(np.sum(ref_dists < 1000.0))
            assert actual["under_5000m"] == int(np.sum(ref_dists < 5000.0))
            np.testing.assert_allclose(
                actual["under_640m_pct"], round(100.0 * int(np.sum(ref_dists < 640.0)) / len(ref_dists), 2), rtol=0.0, atol=1e-9
            )
            np.testing.assert_allclose(
                actual["under_1000m_pct"], round(100.0 * int(np.sum(ref_dists < 1000.0)) / len(ref_dists), 2), rtol=0.0, atol=1e-9
            )
            np.testing.assert_allclose(
                actual["under_5000m_pct"], round(100.0 * int(np.sum(ref_dists < 5000.0)) / len(ref_dists), 2), rtol=0.0, atol=1e-9
            )


class TestCommittedSplitCSVs:
    def test_committed_stratified_random_csv_valid(self) -> None:
        if not STRATIFIED_CSV.is_file():
            pytest.skip(f"Committed split file not present: {STRATIFIED_CSV}")

        with pytest.raises(ValueError, match="allow_test=True"):
            load_split_records(STRATIFIED_CSV, "test")

        train_recs = load_split_records(STRATIFIED_CSV, "train")
        val_recs = load_split_records(STRATIFIED_CSV, "val")
        test_recs = load_split_records(STRATIFIED_CSV, "test", allow_test=True)

        assert len(train_recs) == 18_900
        assert len(val_recs) == 4_050
        assert len(test_recs) == 4_050

        all_recs = train_recs + val_recs + test_recs
        summary = validate_split_records(all_recs, require_disjoint_groups=False)
        assert summary["total"] == 27_000
        for cls_name in CLASS_NAMES:
            assert math.isclose(summary["class_ratios_by_split"]["train"][cls_name], 0.70, abs_tol=1e-6)
            assert math.isclose(summary["class_ratios_by_split"]["val"][cls_name], 0.15, abs_tol=1e-6)
            assert math.isclose(summary["class_ratios_by_split"]["test"][cls_name], 0.15, abs_tol=1e-6)

    def test_committed_spatial_utm25km_csv_valid_and_disjoint(self) -> None:
        if not SPATIAL_CSV.is_file():
            pytest.skip(f"Committed split file not present: {SPATIAL_CSV}")

        train_recs = load_split_records(SPATIAL_CSV, "train", require_disjoint_groups=True)
        val_recs = load_split_records(SPATIAL_CSV, "val", require_disjoint_groups=True)
        test_recs = load_split_records(
            SPATIAL_CSV, "test", allow_test=True, require_disjoint_groups=True
        )

        assert len(train_recs) == 19_012
        assert len(val_recs) == 3_994
        assert len(test_recs) == 3_994

        summary = validate_split_records(
            train_recs + val_recs + test_recs, require_disjoint_groups=True
        )
        assert summary["total"] == 27_000
        for cls_name in CLASS_NAMES:
            assert math.isclose(summary["class_ratios_by_split"]["train"][cls_name], 0.70, abs_tol=0.05)
            assert math.isclose(summary["class_ratios_by_split"]["val"][cls_name], 0.15, abs_tol=0.05)
            assert math.isclose(summary["class_ratios_by_split"]["test"][cls_name], 0.15, abs_tol=0.05)
