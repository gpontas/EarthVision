"""Unit and CLI tests for earthvision.visualize."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure
import numpy as np
import pytest

from earthvision import visualize as visualize_mod
from earthvision.evaluate import save_predictions_csv
from earthvision.splits import ALL_BANDS, CLASS_NAMES, CLASS_TO_IDX, RGB_BANDS, SampleRecord
from earthvision.visualize import (
    generate_report_figures,
    main,
    plot_band_ablation_spatial,
    plot_hero_crop_vs_river,
    plot_model_comparison,
    plot_per_class_f1_delta,
    plot_representative_predictions,
    plot_rgb_vs_ms_disagreements,
    plot_spatial_block_error_map,
)
from tests.conftest import write_synthetic_geotiff


def _make_synthetic_summary() -> dict[str, Any]:
    """Build a synthetic summary matching results/test_summary.json schema."""
    groups: list[dict[str, Any]] = []
    specs = [
        ("baseline", "rf", "rgb", "data/splits/stratified_random_v1.csv", 1, 0.72, 0.71, None, 5400),
        ("baseline", "rf", "ms", "data/splits/stratified_random_v1.csv", 1, 0.83, 0.82, None, 5400),
        ("cnn", "eurosat_cnn", "rgb", "data/splits/stratified_random_v1.csv", 3, 0.96, 0.959, 0.003, 5400),
        ("cnn", "eurosat_cnn", "ms", "data/splits/stratified_random_v1.csv", 3, 0.973, 0.972, 0.002, 5400),
        ("baseline", "rf", "rgb", "data/splits/spatial_utm25km_v1.csv", 1, 0.74, 0.73, None, 3994),
        ("baseline", "rf", "ms", "data/splits/spatial_utm25km_v1.csv", 1, 0.84, 0.835, None, 3994),
        ("cnn", "eurosat_cnn", "rgb", "data/splits/spatial_utm25km_v1.csv", 1, 0.91, 0.905, None, 3994),
        ("cnn", "eurosat_cnn", "ms", "data/splits/spatial_utm25km_v1.csv", 1, 0.94, 0.937, None, 3994),
    ]
    for family, model_type, band_set, split_csv, n_seeds, acc, f1, std, num_samples in specs:
        bands = list(RGB_BANDS if band_set == "rgb" else ALL_BANDS)
        groups.append(
            {
                "group_id": f"{family}_{model_type}_{band_set}_{Path(split_csv).stem}",
                "model_family": family,
                "model_type": model_type,
                "bands": bands,
                "band_set": band_set,
                "split_csv": split_csv,
                "num_samples": num_samples,
                "seeds": [42 + i for i in range(n_seeds)],
                "run_ids": [f"run_{i}" for i in range(n_seeds)],
                "metrics": {
                    "accuracy": {"n": n_seeds, "mean": acc, "std": std, "min": acc, "max": acc},
                    "macro_f1": {"n": n_seeds, "mean": f1, "std": std, "min": f1, "max": f1},
                    "weighted_f1": {"n": n_seeds, "mean": f1, "std": std, "min": f1, "max": f1},
                },
            }
        )

    strat_deltas = {cls_name: 0.005 * (idx + 1) for idx, cls_name in enumerate(CLASS_NAMES)}
    strat_deltas["Forest"] = -0.004
    spat_deltas = {cls_name: 0.01 * (idx + 1) for idx, cls_name in enumerate(CLASS_NAMES)}
    spat_deltas["Forest"] = -0.008
    spat_deltas["Pasture"] = -0.006

    comparisons = [
        {
            "model_family": "cnn",
            "model_type": "eurosat_cnn",
            "split_csv": "data/splits/stratified_random_v1.csv",
            "per_class_f1_delta_ms_minus_rgb": strat_deltas,
        },
        {
            "model_family": "cnn",
            "model_type": "eurosat_cnn",
            "split_csv": "data/splits/spatial_utm25km_v1.csv",
            "per_class_f1_delta_ms_minus_rgb": spat_deltas,
        },
    ]
    return {"split": "test", "num_runs": 12, "groups": groups, "comparisons": comparisons}


def _write_patch(path: Path, offset: int = 0) -> Path:
    arr = np.full((len(ALL_BANDS), 64, 64), 600 + offset, dtype=np.uint16)
    arr[3] = np.uint16(1200 + offset)
    arr[7] = np.uint16(2400 + offset)
    return write_synthetic_geotiff(path, arr)


def _make_record(
    sample_id: str,
    label: str,
    split: str = "test",
    *,
    label_idx: int | None = None,
) -> SampleRecord:
    return SampleRecord(
        sample_id=sample_id,
        rel_path=f"{sample_id}.tif",
        label=label,
        label_idx=CLASS_TO_IDX[label] if label_idx is None else label_idx,
        split=split,
        crs="EPSG:32632",
        centroid_x=500_000.0,
        centroid_y=5_000_000.0,
        spatial_group=f"grp_{sample_id}",
    )


def _make_probs(target_idx: int, target_prob: float, num_classes: int = len(CLASS_NAMES)) -> np.ndarray:
    remainder = max(0.0, 1.0 - target_prob)
    probs = np.full(num_classes, remainder / (num_classes - 1), dtype=np.float64)
    probs[target_idx] = target_prob
    return probs


def _capture_figures(monkeypatch: pytest.MonkeyPatch) -> list[Figure]:
    captured: list[Figure] = []

    class _CapturingFigure(Figure):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            captured.append(self)

    monkeypatch.setattr(visualize_mod, "Figure", _CapturingFigure)
    return captured


class TestPlotModelComparison:
    def test_writes_png_and_enforces_overwrite_guard(self, tmp_path: Path) -> None:
        summary = _make_synthetic_summary()
        out_png = tmp_path / "model_comparison.png"

        result = plot_model_comparison(summary, out_png, y_min=0.65, y_max=1.02)
        assert result == out_png
        raw = out_png.read_bytes()
        assert len(raw) > 100
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

        with pytest.raises(FileExistsError, match="already exists"):
            plot_model_comparison(summary, out_png, overwrite=False)
        plot_model_comparison(summary, out_png, overwrite=True)

    def test_rejects_invalid_y_bounds_and_missing_or_duplicate_groups(self, tmp_path: Path) -> None:
        summary = _make_synthetic_summary()
        for y_min, y_max in (
            (0.9, 0.9),
            (1.0, 0.8),
            (-0.1, 1.0),
            (0.5, 1.2),
            (float("nan"), 1.0),
            (True, 1.0),
            (0.5, False),
        ):
            with pytest.raises(ValueError, match="Invalid y-axis bounds"):
                plot_model_comparison(
                    summary,
                    tmp_path / "bad_y.png",
                    y_min=y_min,  # type: ignore[arg-type]
                    y_max=y_max,  # type: ignore[arg-type]
                )

        with pytest.raises(ValueError, match="groups"):
            plot_model_comparison({}, tmp_path / "no_groups.png")

        missing_grp = copy.deepcopy(summary)
        missing_grp["groups"] = missing_grp["groups"][1:]
        with pytest.raises(ValueError, match="Expected exactly 1 summary group"):
            plot_model_comparison(missing_grp, tmp_path / "missing_grp.png")

        dup_grp = copy.deepcopy(summary)
        dup_grp["groups"].append(copy.deepcopy(dup_grp["groups"][0]))
        with pytest.raises(ValueError, match="Expected exactly 1 summary group"):
            plot_model_comparison(dup_grp, tmp_path / "dup_grp.png")


class TestPlotPerClassF1Delta:
    def test_writes_png_with_pos_and_neg_deltas_and_validates(self, tmp_path: Path) -> None:
        summary = _make_synthetic_summary()
        out_png = tmp_path / "f1_delta.png"

        result = plot_per_class_f1_delta(summary, out_png)
        assert result == out_png
        raw = out_png.read_bytes()
        assert len(raw) > 100
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

        with pytest.raises(FileExistsError, match="already exists"):
            plot_per_class_f1_delta(summary, out_png, overwrite=False)
        plot_per_class_f1_delta(summary, out_png, overwrite=True)

        with pytest.raises(ValueError, match="comparisons"):
            plot_per_class_f1_delta({}, tmp_path / "no_comp.png")

        missing_comp = copy.deepcopy(summary)
        missing_comp["comparisons"] = missing_comp["comparisons"][:1]
        with pytest.raises(ValueError, match="Expected exactly 1 comparison"):
            plot_per_class_f1_delta(missing_comp, tmp_path / "missing_comp.png")

        missing_cls = copy.deepcopy(summary)
        del missing_cls["comparisons"][0]["per_class_f1_delta_ms_minus_rgb"]["River"]
        with pytest.raises(ValueError, match="Missing per-class F1 delta"):
            plot_per_class_f1_delta(missing_cls, tmp_path / "missing_cls.png")


class TestPlotRepresentativePredictions:
    def test_deterministic_upper_median_selection_and_overwrite_guard(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        data_dir = tmp_path / "data"
        records: list[SampleRecord] = []
        y_pred: list[int] = []
        prob_rows: list[np.ndarray] = []

        # AnnualCrop has 4 correct samples -> sorted by (pred_confidence, sample_id),
        # index len(correct)//2 == 2 must be selected:
        #   (0.50, AnnualCrop_a), (0.70, AnnualCrop_b), (0.70, AnnualCrop_c), (0.95, AnnualCrop_d)
        #   -> upper median at idx 2 is AnnualCrop/AnnualCrop_c!
        annual_specs = [
            ("AnnualCrop/AnnualCrop_d", 0.95),
            ("AnnualCrop/AnnualCrop_c", 0.70),
            ("AnnualCrop/AnnualCrop_a", 0.50),
            ("AnnualCrop/AnnualCrop_b", 0.70),
        ]
        for idx, (sid, conf) in enumerate(annual_specs):
            _write_patch(data_dir / f"{sid}.tif", offset=idx * 20)
            records.append(_make_record(sid, "AnnualCrop"))
            y_pred.append(CLASS_TO_IDX["AnnualCrop"])
            prob_rows.append(_make_probs(CLASS_TO_IDX["AnnualCrop"], conf))

        # Add one wrong AnnualCrop sample (must be ignored even with high confidence).
        wrong_sid = "AnnualCrop/AnnualCrop_wrong"
        _write_patch(data_dir / f"{wrong_sid}.tif", offset=100)
        records.append(_make_record(wrong_sid, "AnnualCrop"))
        y_pred.append(CLASS_TO_IDX["Forest"])
        prob_rows.append(_make_probs(CLASS_TO_IDX["Forest"], 0.99))

        # Forest has 3 correct samples -> idx 3 // 2 == 1 -> Forest/Forest_mid (0.80).
        for sid, conf in (
            ("Forest/Forest_hi", 0.99),
            ("Forest/Forest_lo", 0.60),
            ("Forest/Forest_mid", 0.80),
        ):
            _write_patch(data_dir / f"{sid}.tif", offset=50)
            records.append(_make_record(sid, "Forest"))
            y_pred.append(CLASS_TO_IDX["Forest"])
            prob_rows.append(_make_probs(CLASS_TO_IDX["Forest"], conf))

        # Remaining 8 classes: 1 correct sample each.
        for cls_name in CLASS_NAMES[2:]:
            sid = f"{cls_name}/{cls_name}_1"
            _write_patch(data_dir / f"{sid}.tif", offset=10)
            records.append(_make_record(sid, cls_name))
            y_pred.append(CLASS_TO_IDX[cls_name])
            prob_rows.append(_make_probs(CLASS_TO_IDX[cls_name], 0.85))

        csv_path = tmp_path / "preds.csv"
        save_predictions_csv(csv_path, records, np.array(y_pred), np.vstack(prob_rows), CLASS_NAMES)

        figures = _capture_figures(monkeypatch)
        out_png = tmp_path / "rep.png"
        plot_representative_predictions(csv_path, data_dir, out_png)

        assert out_png.is_file()
        assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        titles = [ax.get_title() for ax in figures[-1].axes]
        assert "AnnualCrop/AnnualCrop_c" in titles[0]
        assert "p = 0.700" in titles[0]
        assert "Forest/Forest_mid" in titles[1]
        assert "p = 0.800" in titles[1]

        with pytest.raises(FileExistsError, match="already exists"):
            plot_representative_predictions(csv_path, data_dir, out_png, overwrite=False)
        plot_representative_predictions(csv_path, data_dir, out_png, overwrite=True)

    def test_zero_correct_class_and_missing_data_dir(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        records = [
            _make_record("Alpha/Alpha_1", "Alpha", label_idx=0),
            _make_record("Beta/Beta_1", "Beta", label_idx=1),
        ]
        # Alpha is wrong, Beta is correct.
        csv_path = tmp_path / "bad_rep.csv"
        save_predictions_csv(
            csv_path,
            records,
            np.array([1, 1], dtype=np.int64),
            np.array([[0.1, 0.9], [0.1, 0.9]], dtype=np.float64),
            class_names=("Alpha", "Beta"),
        )
        with pytest.raises(ValueError, match="0 correct predictions"):
            plot_representative_predictions(
                csv_path, data_dir, tmp_path / "out.png", class_names=("Alpha", "Beta")
            )

        with pytest.raises(FileNotFoundError, match="does not exist"):
            plot_representative_predictions(
                csv_path, tmp_path / "missing_dir", tmp_path / "out2.png", class_names=("Alpha", "Beta")
            )


class TestPlotRgbVsMsDisagreements:
    def test_join_by_sample_id_diversity_cap_backfill_and_overwrite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        data_dir = tmp_path / "data"

        # Construct 6 samples:
        #   - 3 MS-right / RGB-wrong from River (margins: 0.90, 0.80, 0.70)
        #   - 1 MS-right / RGB-wrong from PermanentCrop (margin: 0.60)
        #   - 1 RGB-right / MS-wrong from Forest
        #   - 1 Both-right from SeaLake
        # With num_examples=4, max_per_class=2:
        #   First pass picks River_1 (0.90), River_2 (0.80), PermanentCrop_1 (0.60).
        #   Backfill adds River_3 (0.70) to reach num_examples=4!
        specs = [
            # (sample_id, true_label, rgb_pred_label, rgb_true_p, rgb_pred_p, ms_pred_label, ms_true_p)
            ("River/River_1", "River", "Highway", 0.05, 0.80, "River", 0.95),         # margin 0.90
            ("River/River_2", "River", "Highway", 0.10, 0.75, "River", 0.90),         # margin 0.80
            ("River/River_3", "River", "Highway", 0.15, 0.70, "River", 0.85),         # margin 0.70
            ("PermanentCrop/PermanentCrop_1", "PermanentCrop", "AnnualCrop", 0.20, 0.70, "PermanentCrop", 0.80),  # margin 0.60
            ("Forest/Forest_1", "Forest", "Forest", 0.90, 0.90, "Pasture", 0.20),     # RGB-only
            ("SeaLake/SeaLake_1", "SeaLake", "SeaLake", 0.95, 0.95, "SeaLake", 0.98), # Both right
        ]
        records: list[SampleRecord] = []
        rgb_preds: list[int] = []
        rgb_probs: list[np.ndarray] = []
        ms_preds: list[int] = []
        ms_probs: list[np.ndarray] = []

        for idx, (sid, t_lbl, r_lbl, r_true_p, r_pred_p, m_lbl, m_true_p) in enumerate(specs):
            _write_patch(data_dir / f"{sid}.tif", offset=idx * 30)
            records.append(_make_record(sid, t_lbl))
            t_idx = CLASS_TO_IDX[t_lbl]
            r_idx = CLASS_TO_IDX[r_lbl]
            m_idx = CLASS_TO_IDX[m_lbl]
            rgb_preds.append(r_idx)
            ms_preds.append(m_idx)

            rp = np.full(len(CLASS_NAMES), 0.01, dtype=np.float64)
            rp[r_idx] = r_pred_p
            rp[t_idx] = r_true_p
            rgb_probs.append(rp)

            mp = np.full(len(CLASS_NAMES), 0.01, dtype=np.float64)
            if m_idx == t_idx:
                mp[t_idx] = m_true_p
            else:
                mp[m_idx] = 0.70
                mp[t_idx] = m_true_p
            ms_probs.append(mp)

        # Intentionally write MS CSV in REVERSED row order to prove join is strictly by sample_id.
        rgb_csv = tmp_path / "rgb_test_predictions.csv"
        ms_csv = tmp_path / "ms_test_predictions.csv"
        save_predictions_csv(rgb_csv, records, np.array(rgb_preds), np.vstack(rgb_probs), CLASS_NAMES)
        save_predictions_csv(
            ms_csv,
            list(reversed(records)),
            np.array(list(reversed(ms_preds))),
            np.vstack(list(reversed(ms_probs))),
            CLASS_NAMES,
        )

        figures = _capture_figures(monkeypatch)
        out_png = tmp_path / "disagreements.png"
        plot_rgb_vs_ms_disagreements(
            rgb_csv,
            ms_csv,
            data_dir,
            out_png,
            num_examples=4,
            max_per_class=2,
        )

        assert out_png.is_file()
        assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        fig = figures[-1]
        suptitle = fig._suptitle.get_text()
        assert "MS right & RGB wrong = 4" in suptitle
        assert "RGB right & MS wrong = 1" in suptitle
        assert "Both right = 1" in suptitle
        assert "Both wrong = 0" in suptitle

        header_titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
        assert len(header_titles) == 4
        assert "River/River_1" in header_titles[0]
        assert "River/River_2" in header_titles[1]
        assert "PermanentCrop/PermanentCrop_1" in header_titles[2]
        assert "River/River_3" in header_titles[3]

        with pytest.raises(FileExistsError, match="already exists"):
            plot_rgb_vs_ms_disagreements(rgb_csv, ms_csv, data_dir, out_png, overwrite=False)
        plot_rgb_vs_ms_disagreements(rgb_csv, ms_csv, data_dir, out_png, overwrite=True)

    def test_rejects_mismatches_and_zero_disagreements(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        names = ("Alpha", "Beta")
        r1 = _make_record("Alpha/Alpha_1", "Alpha", label_idx=0)
        r2 = _make_record("Beta/Beta_1", "Beta", label_idx=1)

        rgb_csv = tmp_path / "rgb.csv"
        ms_diff_ids = tmp_path / "ms_diff_ids.csv"
        save_predictions_csv(rgb_csv, [r1, r2], [0, 1], np.array([[0.9, 0.1], [0.1, 0.9]]), names)
        save_predictions_csv(ms_diff_ids, [r1], [0], np.array([[0.9, 0.1]]), names)
        with pytest.raises(ValueError, match="identical sample_id sets"):
            plot_rgb_vs_ms_disagreements(
                rgb_csv, ms_diff_ids, data_dir, tmp_path / "o1.png", class_names=names
            )

        # Metadata mismatch: different true_label for same sample_id
        r1_wrong_label = SampleRecord(
            sample_id=r1.sample_id,
            rel_path=r1.rel_path,
            label="Beta",
            label_idx=1,
            split="test",
            crs="EPSG:32632",
            centroid_x=0.0,
            centroid_y=0.0,
            spatial_group="g",
        )
        ms_bad_lbl = tmp_path / "ms_bad_lbl.csv"
        save_predictions_csv(ms_bad_lbl, [r1_wrong_label, r2], [1, 1], np.array([[0.1, 0.9], [0.1, 0.9]]), names)
        with pytest.raises(ValueError, match="Metadata mismatch"):
            plot_rgb_vs_ms_disagreements(
                rgb_csv, ms_bad_lbl, data_dir, tmp_path / "o2.png", class_names=names
            )

        # Metadata mismatch: different rel_path for same sample_id
        r1_wrong_path = SampleRecord(
            sample_id=r1.sample_id,
            rel_path="Alpha/OTHER.tif",
            label=r1.label,
            label_idx=r1.label_idx,
            split="test",
            crs="EPSG:32632",
            centroid_x=0.0,
            centroid_y=0.0,
            spatial_group="g",
        )
        ms_bad_path = tmp_path / "ms_bad_path.csv"
        save_predictions_csv(ms_bad_path, [r1_wrong_path, r2], [0, 1], np.array([[0.9, 0.1], [0.1, 0.9]]), names)
        with pytest.raises(ValueError, match="Metadata mismatch"):
            plot_rgb_vs_ms_disagreements(
                rgb_csv, ms_bad_path, data_dir, tmp_path / "o3.png", class_names=names
            )

        # Zero MS-right / RGB-wrong disagreements
        ms_same = tmp_path / "ms_same.csv"
        save_predictions_csv(ms_same, [r1, r2], [0, 1], np.array([[0.9, 0.1], [0.1, 0.9]]), names)
        with pytest.raises(ValueError, match="No MS-correct / RGB-wrong"):
            plot_rgb_vs_ms_disagreements(
                rgb_csv, ms_same, data_dir, tmp_path / "o4.png", class_names=names
            )

        with pytest.raises(ValueError, match="num_examples"):
            plot_rgb_vs_ms_disagreements(
                rgb_csv, ms_same, data_dir, tmp_path / "o5.png", class_names=names, num_examples=0
            )
        with pytest.raises(ValueError, match="max_per_class"):
            plot_rgb_vs_ms_disagreements(
                rgb_csv, ms_same, data_dir, tmp_path / "o6.png", class_names=names, max_per_class=0
            )


class TestGenerateReportFiguresAndCli:
    @staticmethod
    def _build_report_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
        summary_path = tmp_path / "test_summary.json"
        summary_path.write_text(
            json.dumps(_make_synthetic_summary(), indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        runs_dir = tmp_path / "runs"
        data_dir = tmp_path / "data"

        records: list[SampleRecord] = []
        rgb_preds: list[int] = []
        rgb_probs: list[np.ndarray] = []
        ms_preds: list[int] = []
        ms_probs: list[np.ndarray] = []

        for idx, cls_name in enumerate(CLASS_NAMES):
            sid = f"{cls_name}/{cls_name}_1"
            _write_patch(data_dir / f"{sid}.tif", offset=idx * 25)
            records.append(_make_record(sid, cls_name))
            # Make class 0 MS-right / RGB-wrong; all others correct in both.
            if idx == 0:
                rgb_preds.append(1)
                rgb_probs.append(_make_probs(1, 0.75))
            else:
                rgb_preds.append(idx)
                rgb_probs.append(_make_probs(idx, 0.85))
            ms_preds.append(idx)
            ms_probs.append(_make_probs(idx, 0.90))

        save_predictions_csv(
            runs_dir / "cnn_ms_stratified_seed42" / "test_predictions.csv",
            records,
            np.array(ms_preds),
            np.vstack(ms_probs),
            CLASS_NAMES,
        )
        save_predictions_csv(
            runs_dir / "cnn_rgb_spatial_seed42" / "test_predictions.csv",
            records,
            np.array(rgb_preds),
            np.vstack(rgb_probs),
            CLASS_NAMES,
        )
        save_predictions_csv(
            runs_dir / "cnn_ms_spatial_seed42" / "test_predictions.csv",
            records,
            np.array(ms_preds),
            np.vstack(ms_probs),
            CLASS_NAMES,
        )
        return summary_path, runs_dir, data_dir

    def test_generates_all_four_pngs_via_cli_and_upfront_overwrite_guard(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        summary_path, runs_dir, data_dir = self._build_report_fixture(tmp_path)
        out_dir = tmp_path / "figures"

        # Pre-create ONLY the 4th output file; upfront guard must fail before creating ANY of the other 3.
        blocker = out_dir / "rgb_vs_ms_disagreements_test.png"
        blocker.parent.mkdir(parents=True, exist_ok=True)
        blocker.write_bytes(b"existing")

        with pytest.raises(FileExistsError, match="already exists"):
            generate_report_figures(summary_path, runs_dir, data_dir, out_dir, overwrite=False)

        assert not (out_dir / "model_comparison_test.png").exists()
        assert not (out_dir / "per_class_f1_delta_test.png").exists()
        assert not (out_dir / "representative_predictions_test.png").exists()
        assert not (out_dir / "band_ablation_spatial.png").exists()
        assert blocker.read_bytes() == b"existing"

        rc = main(
            [
                "--summary",
                str(summary_path),
                "--runs-dir",
                str(runs_dir),
                "--data-dir",
                str(data_dir),
                "--output-dir",
                str(out_dir),
                "--overwrite",
            ]
        )
        assert rc == 0
        expected_names = (
            "model_comparison_test.png",
            "per_class_f1_delta_test.png",
            "representative_predictions_test.png",
            "rgb_vs_ms_disagreements_test.png",
        )
        stdout = capsys.readouterr().out
        for name in expected_names:
            fig_file = out_dir / name
            assert fig_file.is_file()
            assert fig_file.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
            assert name in stdout
        assert not (out_dir / "band_ablation_spatial.png").exists()

    def test_cli_include_ablation_generates_fifth_figure(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        summary_path, runs_dir, data_dir = self._build_report_fixture(tmp_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for band_set, acc, f1, std in (
            ("4b", 0.950, 0.949, 0.019),
            ("10b", 0.972, 0.971, 0.002),
        ):
            summary["groups"].append(
                {
                    "group_id": f"cnn_eurosat_cnn_{band_set}_spatial_utm25km_v1",
                    "model_family": "cnn",
                    "model_type": "eurosat_cnn",
                    "band_set": band_set,
                    "split_csv": "data/splits/spatial_utm25km_v1.csv",
                    "num_samples": 3994,
                    "seeds": [42, 43, 44],
                    "metrics": {
                        "accuracy": {"n": 3, "mean": acc, "std": std},
                        "macro_f1": {"n": 3, "mean": f1, "std": std},
                    },
                    "per_class_f1": {},
                }
            )
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

        out_dir = tmp_path / "figures_ablation"
        rc = main(
            [
                "--summary",
                str(summary_path),
                "--runs-dir",
                str(runs_dir),
                "--data-dir",
                str(data_dir),
                "--output-dir",
                str(out_dir),
                "--include-ablation",
                "--overwrite",
            ]
        )
        assert rc == 0
        ablation_png = out_dir / "band_ablation_spatial.png"
        assert ablation_png.is_file()
        assert ablation_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert "band_ablation_spatial.png" in capsys.readouterr().out

    def test_missing_input_raises_file_not_found(self, tmp_path: Path) -> None:
        summary_path, runs_dir, data_dir = self._build_report_fixture(tmp_path)
        with pytest.raises(FileNotFoundError, match="not found"):
            generate_report_figures(
                tmp_path / "missing_summary.json", runs_dir, data_dir, tmp_path / "out"
            )
        with pytest.raises(FileNotFoundError, match="does not exist"):
            generate_report_figures(
                summary_path, runs_dir, tmp_path / "missing_data", tmp_path / "out"
            )


class TestHeroAndSpatialErrorMap:
    def _write_split_meta_csv(self, path: Path, rows: list[dict[str, Any]]) -> Path:
        import csv

        fieldnames = ["sample_id", "label", "crs", "centroid_x", "centroid_y", "spatial_group"]
        with path.open("w", encoding="utf-8", newline="\n") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_plot_hero_crop_vs_river_and_validation(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "data"
        sid = "PermanentCrop/PermanentCrop_1940"
        rel = f"{sid}.tif"
        write_synthetic_geotiff(
            data_dir / rel,
            np.full((13, 64, 64), 1200, dtype=np.uint16),
        )
        rec = SampleRecord(
            sample_id=sid,
            rel_path=rel,
            label="PermanentCrop",
            label_idx=CLASS_TO_IDX["PermanentCrop"],
            split="test",
            crs="EPSG:32633",
            centroid_x=650000.0,
            centroid_y=4525000.0,
            spatial_group="EPSG:32633_26_181",
        )
        split_csv = self._write_split_meta_csv(
            tmp_path / "split.csv",
            [
                {
                    "sample_id": sid,
                    "label": "PermanentCrop",
                    "crs": "EPSG:32633",
                    "centroid_x": 650000.0,
                    "centroid_y": 4525000.0,
                    "spatial_group": "EPSG:32633_26_181",
                }
            ],
        )
        rgb_probs = np.full((1, len(CLASS_NAMES)), 0.001, dtype=np.float32)
        rgb_probs[0, CLASS_TO_IDX["River"]] = 0.991
        ms_probs = np.full((1, len(CLASS_NAMES)), 0.001, dtype=np.float32)
        ms_probs[0, CLASS_TO_IDX["PermanentCrop"]] = 0.991

        rgb_csv = tmp_path / "rgb.csv"
        ms_csv = tmp_path / "ms.csv"
        save_predictions_csv(
            rgb_csv, [rec], np.array([CLASS_TO_IDX["River"]]), rgb_probs, CLASS_NAMES
        )
        save_predictions_csv(
            ms_csv, [rec], np.array([CLASS_TO_IDX["PermanentCrop"]]), ms_probs, CLASS_NAMES
        )

        out_png = tmp_path / "hero.png"
        plot_hero_crop_vs_river(rgb_csv, ms_csv, split_csv, data_dir, out_png, sample_id=sid)
        assert out_png.is_file()
        assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        with pytest.raises(FileExistsError, match="already exists"):
            plot_hero_crop_vs_river(rgb_csv, ms_csv, split_csv, data_dir, out_png, sample_id=sid)

        with pytest.raises(ValueError, match="not found"):
            plot_hero_crop_vs_river(
                rgb_csv,
                ms_csv,
                split_csv,
                data_dir,
                tmp_path / "missing_id.png",
                sample_id="Missing/Patch_1",
            )

    def test_plot_spatial_block_error_map_and_validation(self, tmp_path: Path) -> None:
        records = [
            SampleRecord(
                sample_id=f"s{i}",
                rel_path=f"PermanentCrop/s{i}.tif",
                label="PermanentCrop",
                label_idx=CLASS_TO_IDX["PermanentCrop"],
                split="test",
                crs="EPSG:32633",
                centroid_x=650000.0 + i * 25000.0,
                centroid_y=4525000.0 + i * 25000.0,
                spatial_group="EPSG:32633_26_181" if i == 0 else f"BLK_{i}",
            )
            for i in range(3)
        ]
        split_csv = self._write_split_meta_csv(
            tmp_path / "split.csv",
            [
                {
                    "sample_id": r.sample_id,
                    "label": r.label,
                    "crs": r.crs,
                    "centroid_x": r.centroid_x,
                    "centroid_y": r.centroid_y,
                    "spatial_group": r.spatial_group,
                }
                for r in records
            ],
        )
        probs_ok = np.full((3, len(CLASS_NAMES)), 0.01, dtype=np.float32)
        probs_ok[:, CLASS_TO_IDX["PermanentCrop"]] = 0.91
        rgb_preds = np.array([CLASS_TO_IDX["River"], CLASS_TO_IDX["PermanentCrop"], CLASS_TO_IDX["PermanentCrop"]])
        ms_preds = np.array([CLASS_TO_IDX["PermanentCrop"]] * 3)

        rgb_csv_1 = tmp_path / "rgb1.csv"
        rgb_csv_2 = tmp_path / "rgb2.csv"
        ms_csv_1 = tmp_path / "ms1.csv"
        ms_csv_2 = tmp_path / "ms2.csv"
        save_predictions_csv(rgb_csv_1, records, rgb_preds, probs_ok, CLASS_NAMES)
        save_predictions_csv(rgb_csv_2, records, rgb_preds, probs_ok, CLASS_NAMES)
        save_predictions_csv(ms_csv_1, records, ms_preds, probs_ok, CLASS_NAMES)
        save_predictions_csv(ms_csv_2, records, ms_preds, probs_ok, CLASS_NAMES)

        out_png = tmp_path / "map.png"
        plot_spatial_block_error_map(
            split_csv, [rgb_csv_1, rgb_csv_2], [ms_csv_1, ms_csv_2], out_png
        )
        assert out_png.is_file()
        assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        with pytest.raises(FileExistsError, match="already exists"):
            plot_spatial_block_error_map(
                split_csv, [rgb_csv_1], [ms_csv_1], out_png
            )

        with pytest.raises(ValueError, match="equal length"):
            plot_spatial_block_error_map(
                split_csv, [], [], tmp_path / "empty.png"
            )

        short_ms = tmp_path / "short_ms.csv"
        save_predictions_csv(
            short_ms, records[:2], ms_preds[:2], probs_ok[:2], CLASS_NAMES
        )
        with pytest.raises(ValueError, match="identical sample_id sets"):
            plot_spatial_block_error_map(
                split_csv, [rgb_csv_1], [short_ms], tmp_path / "mismatch.png"
            )


class TestPlotBandAblationSpatial:
    def test_plots_four_spatial_arms_and_enforces_overwrite(self, tmp_path: Path) -> None:
        summary = _make_synthetic_summary()
        for band_set, acc, f1, std in (
            ("4b", 0.950, 0.949, 0.019),
            ("10b", 0.972, 0.971, 0.002),
        ):
            summary["groups"].append(
                {
                    "group_id": f"cnn_eurosat_cnn_{band_set}_spatial_utm25km_v1",
                    "model_family": "cnn",
                    "model_type": "eurosat_cnn",
                    "band_set": band_set,
                    "split_csv": "data/splits/spatial_utm25km_v1.csv",
                    "num_samples": 3994,
                    "seeds": [42, 43, 44],
                    "metrics": {
                        "accuracy": {"n": 3, "mean": acc, "std": std},
                        "macro_f1": {"n": 3, "mean": f1, "std": std},
                    },
                    "per_class_f1": {},
                }
            )
        out_png = tmp_path / "ablation.png"
        plot_band_ablation_spatial(summary, out_png, y_min=0.70, y_max=1.02)
        assert out_png.is_file()
        assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        with pytest.raises(FileExistsError, match="already exists"):
            plot_band_ablation_spatial(summary, out_png, overwrite=False)
        plot_band_ablation_spatial(summary, out_png, y_min=0.70, y_max=1.02, overwrite=True)

    def test_rejects_missing_ablation_group_and_bad_ylim(self, tmp_path: Path) -> None:
        summary = _make_synthetic_summary()
        with pytest.raises(ValueError, match="Expected exactly 1 summary group"):
            plot_band_ablation_spatial(summary, tmp_path / "missing.png")
        with pytest.raises(ValueError, match="Invalid y-axis bounds"):
            plot_band_ablation_spatial(summary, tmp_path / "bad_y.png", y_min=0.95, y_max=0.90)

    def test_rejects_mismatched_num_samples(self, tmp_path: Path) -> None:
        summary = _make_synthetic_summary()
        for band_set, n_samples in (("4b", 3994), ("10b", 4000)):
            summary["groups"].append(
                {
                    "group_id": f"cnn_eurosat_cnn_{band_set}_spatial_utm25km_v1",
                    "model_family": "cnn",
                    "model_type": "eurosat_cnn",
                    "band_set": band_set,
                    "split_csv": "data/splits/spatial_utm25km_v1.csv",
                    "num_samples": n_samples,
                    "seeds": [42, 43, 44],
                    "metrics": {
                        "accuracy": {"n": 3, "mean": 0.96, "std": 0.01},
                        "macro_f1": {"n": 3, "mean": 0.95, "std": 0.01},
                    },
                    "per_class_f1": {},
                }
            )
        with pytest.raises(ValueError, match="Mismatched num_samples"):
            plot_band_ablation_spatial(summary, tmp_path / "mismatch_n.png")
