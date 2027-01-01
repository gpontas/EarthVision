"""Unit and CLI tests for earthvision.block_analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import pytest

from earthvision.block_analysis import analyze_spatial_blocks, main

_CLASS_NAMES = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
_CLASS_TO_IDX = {name: i for i, name in enumerate(_CLASS_NAMES)}


def _write_split_csv(path: Path, rows: Sequence[tuple[str, str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "label", "spatial_group"], lineterminator="\n")
        writer.writeheader()
        for sid, label, blk in rows:
            writer.writerow({"sample_id": sid, "label": label, "spatial_group": blk})
    return path


def _write_pred_csv(path: Path, rows: Sequence[tuple[str, str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "rel_path",
        "true_label",
        "true_idx",
        "pred_label",
        "pred_idx",
        *[f"prob_{c}" for c in _CLASS_NAMES],
    ]
    with path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for sid, true_lbl, pred_lbl in rows:
            row = {
                "sample_id": sid,
                "rel_path": f"{true_lbl}/{sid}.tif",
                "true_label": true_lbl,
                "true_idx": _CLASS_TO_IDX[true_lbl],
                "pred_label": pred_lbl,
                "pred_idx": _CLASS_TO_IDX[pred_lbl],
            }
            for c in _CLASS_NAMES:
                row[f"prob_{c}"] = "0.900000" if c == pred_lbl else "0.011111"
            writer.writerow(row)
    return path


def _make_synthetic_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    split_rows = [
        ("p1", "PermanentCrop", "BLK_A"),
        ("p2", "PermanentCrop", "BLK_A"),
        ("p3", "PermanentCrop", "BLK_A"),
        ("p4", "PermanentCrop", "BLK_B"),
        ("r1", "River", "BLK_B"),
        ("r2", "River", "BLK_C"),
        ("f1", "Forest", "BLK_C"),
    ]
    # RGB makes 3 PermanentCrop -> River errors in BLK_A and 1 in BLK_B (4 total)
    rgb_rows = [
        ("p1", "PermanentCrop", "River"),
        ("p2", "PermanentCrop", "River"),
        ("p3", "PermanentCrop", "River"),
        ("p4", "PermanentCrop", "River"),
        ("r1", "River", "River"),
        ("r2", "River", "River"),
        ("f1", "Forest", "Forest"),
    ]
    # MS gets all right (shuffled order to test sample_id join)
    ms_rows = [
        ("f1", "Forest", "Forest"),
        ("r2", "River", "River"),
        ("p4", "PermanentCrop", "PermanentCrop"),
        ("r1", "River", "River"),
        ("p2", "PermanentCrop", "PermanentCrop"),
        ("p1", "PermanentCrop", "PermanentCrop"),
        ("p3", "PermanentCrop", "PermanentCrop"),
    ]
    return (
        _write_split_csv(tmp_path / "split.csv", split_rows),
        _write_pred_csv(tmp_path / "rgb.csv", rgb_rows),
        _write_pred_csv(tmp_path / "ms.csv", ms_rows),
    )


def test_analyze_spatial_blocks_counts_leave_one_out_and_reproducible_bootstrap(tmp_path: Path) -> None:
    split_csv, rgb_csv, ms_csv = _make_synthetic_inputs(tmp_path)

    r1 = analyze_spatial_blocks(split_csv, rgb_csv, ms_csv, n_bootstrap=200, seed=7)
    r2 = analyze_spatial_blocks(split_csv, rgb_csv, ms_csv, n_bootstrap=200, seed=7)

    assert r1["total_samples"] == 7
    assert r1["num_blocks"] == 3
    assert r1["permanent_crop_to_river_errors_rgb"]["total"] == 4
    assert r1["permanent_crop_to_river_errors_rgb"]["by_block"] == [
        {"spatial_group": "BLK_A", "count": 3},
        {"spatial_group": "BLK_B", "count": 1},
    ]
    assert r1["permanent_crop_to_river_errors_ms"]["total"] == 0
    assert r1["worst_block"] == {
        "spatial_group": "BLK_A",
        "num_samples": 3,
        "permanent_crop_to_river_errors_rgb": 3,
    }
    assert r1["all_blocks"]["accuracy_gain_pp"] == pytest.approx(100.0 * 4 / 7, abs=1e-3)
    assert r1["without_worst_block"]["num_samples"] == 4
    assert r1["without_worst_block"]["accuracy_gain_pp"] == pytest.approx(25.0, abs=1e-3)
    assert r1["block_bootstrap"]["ci95_accuracy_gain_pp"] == r2["block_bootstrap"]["ci95_accuracy_gain_pp"]
    lo, hi = r1["block_bootstrap"]["ci95_accuracy_gain_pp"]
    assert 0.0 <= lo <= hi <= 100.0


def test_analyze_spatial_blocks_validation_errors(tmp_path: Path) -> None:
    split_csv, rgb_csv, ms_csv = _make_synthetic_inputs(tmp_path)

    with pytest.raises(ValueError, match="n_bootstrap"):
        analyze_spatial_blocks(split_csv, rgb_csv, ms_csv, n_bootstrap=0)
    with pytest.raises(ValueError, match="seed"):
        analyze_spatial_blocks(split_csv, rgb_csv, ms_csv, seed=True)  # type: ignore[arg-type]

    # Missing sample in split CSV
    bad_split = _write_split_csv(tmp_path / "bad_split.csv", [("p1", "PermanentCrop", "BLK_A")])
    with pytest.raises(ValueError, match="not found in"):
        analyze_spatial_blocks(bad_split, rgb_csv, ms_csv)

    # Mismatched sample_id sets between RGB and MS
    short_ms = _write_pred_csv(tmp_path / "short_ms.csv", [("p1", "PermanentCrop", "PermanentCrop")])
    with pytest.raises(ValueError, match="identical sample_id sets"):
        analyze_spatial_blocks(split_csv, rgb_csv, short_ms)

    # Label mismatch against split CSV
    bad_lbl_split = _write_split_csv(
        tmp_path / "bad_lbl_split.csv",
        [
            ("p1", "Forest", "BLK_A"),
            ("p2", "PermanentCrop", "BLK_A"),
            ("p3", "PermanentCrop", "BLK_A"),
            ("p4", "PermanentCrop", "BLK_B"),
            ("r1", "River", "BLK_B"),
            ("r2", "River", "BLK_C"),
            ("f1", "Forest", "BLK_C"),
        ],
    )
    with pytest.raises(ValueError, match="Label mismatch"):
        analyze_spatial_blocks(bad_lbl_split, rgb_csv, ms_csv)

    # Zero PermanentCrop -> River errors
    with pytest.raises(ValueError, match="No PermanentCrop -> River"):
        analyze_spatial_blocks(split_csv, ms_csv, ms_csv)


def test_cli_writes_json_and_enforces_overwrite_guard(tmp_path: Path) -> None:
    split_csv, rgb_csv, ms_csv = _make_synthetic_inputs(tmp_path)
    out_json = tmp_path / "out" / "block_report.json"

    rc = main(
        [
            "--split-csv", str(split_csv),
            "--rgb-predictions", str(rgb_csv),
            "--ms-predictions", str(ms_csv),
            "--bootstrap-draws", "100",
            "--seed", "42",
            "--output", str(out_json),
        ]
    )
    assert rc == 0
    assert b"\r\n" not in out_json.read_bytes()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["worst_block"]["spatial_group"] == "BLK_A"

    with pytest.raises(FileExistsError, match="already exists"):
        main(
            [
                "--split-csv", str(split_csv),
                "--rgb-predictions", str(rgb_csv),
                "--ms-predictions", str(ms_csv),
                "--output", str(out_json),
            ]
        )

    rc_overwrite = main(
        [
            "--split-csv", str(split_csv),
            "--rgb-predictions", str(rgb_csv),
            "--ms-predictions", str(ms_csv),
            "--bootstrap-draws", "50",
            "--output", str(out_json),
            "--overwrite",
        ]
    )
    assert rc_overwrite == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["block_bootstrap"]["n_draws"] == 50


def test_block_bootstrap_zero_variance_blocks_produces_exact_zero_width_ci(tmp_path: Path) -> None:
    split_rows = []
    rgb_rows = []
    ms_rows = []
    for i in range(4):
        blk = f"BLK_{i}"
        pid = f"p_{i}"
        fid = f"f_{i}"
        split_rows.extend([(pid, "PermanentCrop", blk), (fid, "Forest", blk)])
        rgb_rows.extend([(pid, "PermanentCrop", "River"), (fid, "Forest", "Forest")])
        ms_rows.extend([(pid, "PermanentCrop", "PermanentCrop"), (fid, "Forest", "Forest")])

    result = analyze_spatial_blocks(
        _write_split_csv(tmp_path / "split.csv", split_rows),
        _write_pred_csv(tmp_path / "rgb.csv", rgb_rows),
        _write_pred_csv(tmp_path / "ms.csv", ms_rows),
        n_bootstrap=200,
        seed=11,
    )
    lo, hi = result["block_bootstrap"]["ci95_accuracy_gain_pp"]
    assert result["all_blocks"]["accuracy_gain_pp"] == pytest.approx(50.0, abs=1e-6)
    assert lo == pytest.approx(50.0, abs=1e-6)
    assert hi == pytest.approx(50.0, abs=1e-6)


def test_block_bootstrap_heterogeneous_blocks_brackets_point_estimate(tmp_path: Path) -> None:
    # 6 blocks: 2 strong positive MS gain (+100 pp), 2 tied (0 pp), 2 slight negative (-50 pp).
    split_rows = [
        ("b0_1", "PermanentCrop", "B0"), ("b0_2", "PermanentCrop", "B0"),
        ("b1_1", "PermanentCrop", "B1"), ("b1_2", "Forest", "B1"),
        ("b2_1", "River", "B2"), ("b2_2", "Forest", "B2"),
        ("b3_1", "River", "B3"), ("b3_2", "Forest", "B3"),
        ("b4_1", "AnnualCrop", "B4"), ("b4_2", "Forest", "B4"),
        ("b5_1", "Pasture", "B5"), ("b5_2", "Forest", "B5"),
    ]
    rgb_rows = [
        ("b0_1", "PermanentCrop", "River"), ("b0_2", "PermanentCrop", "River"),
        ("b1_1", "PermanentCrop", "River"), ("b1_2", "Forest", "Pasture"),
        ("b2_1", "River", "River"), ("b2_2", "Forest", "Forest"),
        ("b3_1", "River", "River"), ("b3_2", "Forest", "Forest"),
        ("b4_1", "AnnualCrop", "AnnualCrop"), ("b4_2", "Forest", "Forest"),
        ("b5_1", "Pasture", "Pasture"), ("b5_2", "Forest", "Forest"),
    ]
    ms_rows = [
        ("b0_1", "PermanentCrop", "PermanentCrop"), ("b0_2", "PermanentCrop", "PermanentCrop"),
        ("b1_1", "PermanentCrop", "PermanentCrop"), ("b1_2", "Forest", "Forest"),
        ("b2_1", "River", "River"), ("b2_2", "Forest", "Forest"),
        ("b3_1", "River", "River"), ("b3_2", "Forest", "Forest"),
        ("b4_1", "AnnualCrop", "Pasture"), ("b4_2", "Forest", "Forest"),
        ("b5_1", "Pasture", "AnnualCrop"), ("b5_2", "Forest", "Forest"),
    ]

    result = analyze_spatial_blocks(
        _write_split_csv(tmp_path / "split.csv", split_rows),
        _write_pred_csv(tmp_path / "rgb.csv", rgb_rows),
        _write_pred_csv(tmp_path / "ms.csv", ms_rows),
        n_bootstrap=500,
        seed=42,
    )
    point_gain = result["all_blocks"]["accuracy_gain_pp"]
    lo, hi = result["block_bootstrap"]["ci95_accuracy_gain_pp"]
    assert lo < point_gain < hi
    assert (hi - lo) > 0.0
