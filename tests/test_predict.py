"""Unit and CLI tests for earthvision.predict."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import pickle
from typing import Any

from matplotlib.figure import Figure
import numpy as np
import pytest
import torch

from earthvision import predict as predict_mod
from earthvision.evaluate import load_checkpoint
from earthvision.models import EuroSATCNN, baseline_feature_names, build_baseline_pipeline
from earthvision.predict import (
    discover_tif_paths,
    main,
    predict_patch,
    predict_paths,
    save_prediction_card,
    save_predictions_csv,
    save_predictions_json,
)
from earthvision.preprocessing import BandStandardizer, seed_everything
from earthvision.splits import ALL_BANDS, CLASS_NAMES, RGB_BANDS
from tests.conftest import write_synthetic_geotiff


def _make_synthetic_cnn_checkpoint(
    ckpt_path: Path,
    bands: tuple[str, ...],
    *,
    seed: int = 11,
) -> Path:
    """Write a minimal valid EuroSATCNN .pt checkpoint matching load_checkpoint contract."""
    seed_everything(seed)
    model_kwargs = {
        "in_channels": len(bands),
        "num_classes": len(CLASS_NAMES),
        "channels": [8, 16],
        "convs_per_stage": 1,
        "dropout": 0.0,
    }
    model = EuroSATCNN(**model_kwargs)
    mean = np.linspace(500.0, 2000.0, len(bands), dtype=np.float32)
    std = np.linspace(150.0, 450.0, len(bands), dtype=np.float32)
    standardizer = BandStandardizer(
        bands=bands,
        mean=mean,
        std=std,
        eps=1e-6,
        split_source="data/splits/synthetic.csv",
    )
    payload = {
        "model_family": "cnn",
        "model_type": "eurosat_cnn",
        "config": {"model_family": "cnn", "bands": list(bands), "seed": seed},
        "model_kwargs": model_kwargs,
        "model_state_dict": model.state_dict(),
        "bands": list(bands),
        "class_names": list(CLASS_NAMES),
        "standardizer": standardizer.to_dict(),
        "epoch": 1,
        "seed": seed,
        "split_csv": "data/splits/synthetic.csv",
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, ckpt_path)
    return ckpt_path


def _make_synthetic_baseline_checkpoint(
    ckpt_path: Path,
    bands: tuple[str, ...],
    *,
    seed: int = 11,
) -> Path:
    """Write a minimal valid RF baseline .pkl checkpoint matching load_checkpoint contract."""
    feat_names = baseline_feature_names(bands)
    rng = np.random.default_rng(seed)
    x_train = rng.normal(loc=1000.0, scale=200.0, size=(20, len(feat_names))).astype(np.float32)
    y_train = np.tile(np.arange(len(CLASS_NAMES), dtype=np.int64), 2)
    pipeline = build_baseline_pipeline("rf", {"n_estimators": 4, "n_jobs": 1}, seed=seed)
    pipeline.fit(x_train, y_train)
    payload = {
        "model_family": "baseline",
        "model_type": "rf",
        "config": {"model_family": "baseline", "bands": list(bands), "seed": seed},
        "pipeline": pipeline,
        "bands": list(bands),
        "feature_names": list(feat_names),
        "class_names": list(CLASS_NAMES),
        "seed": seed,
        "split_csv": "data/splits/synthetic.csv",
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("wb") as f:
        pickle.dump(payload, f)
    return ckpt_path


def _write_eurosat_patch(
    path: Path,
    *,
    height: int = 64,
    width: int = 64,
    num_bands: int = len(ALL_BANDS),
    offset: int = 0,
    dtype: Any = np.uint16,
) -> Path:
    bands = np.arange(num_bands, dtype=np.float32)[:, None, None] * 180.0
    rows = np.arange(height, dtype=np.float32)[None, :, None] * 10.0
    cols = np.arange(width, dtype=np.float32)[None, None, :] * 3.0
    arr = (bands + rows + cols + float(offset) + 250.0).astype(dtype)
    return write_synthetic_geotiff(path, arr)


def _capture_figures(monkeypatch: pytest.MonkeyPatch) -> list[Figure]:
    captured: list[Figure] = []

    class _CapturingFigure(Figure):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            captured.append(self)

    monkeypatch.setattr(predict_mod, "Figure", _CapturingFigure)
    return captured


class TestDiscoverTifPaths:
    def test_explicit_files_preserve_order_and_deduplicate(
        self,
        tmp_path: Path,
    ) -> None:
        p_b = _write_eurosat_patch(tmp_path / "z_second.tif", height=8, width=8)
        p_a = _write_eurosat_patch(tmp_path / "a_first.TIFF", height=8, width=8)

        found = discover_tif_paths([p_b, p_a, p_b])
        assert found == [p_b, p_a]

    def test_recursive_dir_sorted_deterministically_without_case_duplicates(
        self,
        tmp_path: Path,
    ) -> None:
        root = tmp_path / "patches"
        p_root = _write_eurosat_patch(root / "root.tif", height=8, width=8)
        p_sub_upper = _write_eurosat_patch(root / "a_sub" / "upper.TIF", height=8, width=8)
        p_sub_tiff = _write_eurosat_patch(root / "b_sub" / "long.tiff", height=8, width=8)
        (root / "a_sub" / "notes.txt").write_text("ignore me", encoding="utf-8")

        found = discover_tif_paths([root])
        assert len(found) == 3
        assert found == [p_sub_upper, p_sub_tiff, p_root]

        # Explicit file plus its containing directory must deduplicate by resolved path.
        combined = discover_tif_paths([p_root, root])
        assert combined == [p_root, p_sub_upper, p_sub_tiff]

    def test_validation_errors(self, tmp_path: Path) -> None:
        for bad_inputs in ([], "some_path.tif", b"some_path.tif"):
            with pytest.raises(ValueError, match="non-empty sequence"):
                discover_tif_paths(bad_inputs)  # type: ignore[arg-type]

        with pytest.raises(FileNotFoundError, match="does not exist"):
            discover_tif_paths([tmp_path / "missing.tif"])

        non_tif = tmp_path / "image.png"
        non_tif.write_bytes(b"png")
        with pytest.raises(ValueError, match="Unsupported input file suffix"):
            discover_tif_paths([non_tif])

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(ValueError, match="No '.tif' or '.tiff' files found"):
            discover_tif_paths([empty_dir])

        only_txt = tmp_path / "only_txt"
        only_txt.mkdir()
        (only_txt / "readme.md").write_text("nope", encoding="utf-8")
        with pytest.raises(ValueError, match="No '.tif' or '.tiff' files found"):
            discover_tif_paths([only_txt])


class TestPredictPatchAndPredictPaths:
    @pytest.mark.parametrize(
        ("family", "bands"),
        [
            ("cnn", RGB_BANDS),
            ("cnn", ALL_BANDS),
            ("baseline", RGB_BANDS),
            ("baseline", ALL_BANDS),
        ],
    )
    def test_batched_vs_single_patch_parity_and_provenance(
        self,
        tmp_path: Path,
        family: str,
        bands: tuple[str, ...],
    ) -> None:
        workspace = tmp_path / "ws"
        patches = [
            _write_eurosat_patch(workspace / "samples" / f"patch_{idx}.tif", offset=idx * 120)
            for idx in range(3)
        ]
        if family == "cnn":
            ckpt_path = _make_synthetic_cnn_checkpoint(
                workspace / "ckpts" / f"cnn_{len(bands)}.pt", bands
            )
            loaded = load_checkpoint(ckpt_path, device="cpu")
        else:
            ckpt_path = _make_synthetic_baseline_checkpoint(
                workspace / "ckpts" / f"rf_{len(bands)}.pkl", bands
            )
            loaded = load_checkpoint(ckpt_path)

        singles = [
            predict_patch(p, loaded, top_k=4, base_dir=workspace)
            for p in patches
        ]
        batched = predict_paths(
            patches,
            ckpt_path,
            device="cpu" if family == "cnn" else None,
            batch_size=2,
            top_k=4,
            base_dir=workspace,
        )

        assert batched["model_family"] == family
        assert batched["bands"] == list(bands)
        assert batched["class_names"] == list(CLASS_NAMES)
        assert batched["num_inputs"] == 3
        assert batched["checkpoint"] == f"ckpts/{ckpt_path.name}"
        assert "\\" not in batched["checkpoint"]
        assert batched["device"] == "cpu"
        assert batched["generated_utc"].endswith("Z")
        assert len(batched["predictions"]) == 3

        for idx, (single, batch_item) in enumerate(zip(singles, batched["predictions"])):
            expected_rel = f"samples/patch_{idx}.tif"
            assert single["input_path"] == expected_rel
            assert batch_item["input_path"] == expected_rel
            assert "\\" not in batch_item["input_path"]
            assert len(single["top_k"]) == 4
            assert len(batch_item["top_k"]) == 4
            assert set(batch_item["probabilities"].keys()) == set(CLASS_NAMES)

            single_probs = np.array([single["probabilities"][c] for c in CLASS_NAMES])
            batch_probs = np.array([batch_item["probabilities"][c] for c in CLASS_NAMES])
            np.testing.assert_allclose(batch_probs, single_probs, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(batch_probs.sum(), 1.0, rtol=1e-5, atol=1e-5)

            assert batch_item["pred_idx"] == single["pred_idx"]
            assert batch_item["pred_label"] == CLASS_NAMES[batch_item["pred_idx"]]
            np.testing.assert_allclose(
                batch_item["confidence"], single["confidence"], rtol=1e-5, atol=1e-6
            )
            assert [t["prob"] for t in batch_item["top_k"]] == sorted(
                (t["prob"] for t in batch_item["top_k"]), reverse=True
            )

    def test_rejects_bad_band_count_spatial_shape_nonfinite_and_bounds(
        self,
        tmp_path: Path,
    ) -> None:
        ckpt_path = _make_synthetic_cnn_checkpoint(tmp_path / "model.pt", ALL_BANDS)
        loaded = load_checkpoint(ckpt_path, device="cpu")

        valid_patch = _write_eurosat_patch(tmp_path / "valid.tif")
        bad_bands_patch = _write_eurosat_patch(tmp_path / "three_band.tif", num_bands=3)
        bad_spatial_patch = _write_eurosat_patch(tmp_path / "small_32.tif", height=32, width=32)

        nonfinite_arr = np.ones((13, 64, 64), dtype=np.float32) * 500.0
        nonfinite_arr[4, 10, 20] = np.nan
        nonfinite_patch = write_synthetic_geotiff(tmp_path / "nonfinite.tif", nonfinite_arr)

        with pytest.raises(ValueError, match="Expected 13 bands"):
            predict_patch(bad_bands_patch, loaded)
        with pytest.raises(ValueError, match="Expected spatial shape \\(64, 64\\)"):
            predict_patch(bad_spatial_patch, loaded)
        with pytest.raises(ValueError, match="Non-finite"):
            predict_patch(nonfinite_patch, loaded)

        with pytest.raises(ValueError, match="Expected 13 bands"):
            predict_paths([bad_bands_patch], ckpt_path, device="cpu")
        with pytest.raises(ValueError, match="Expected spatial shape \\(64, 64\\)"):
            predict_paths([bad_spatial_patch], ckpt_path, device="cpu")
        with pytest.raises(ValueError, match="Non-finite"):
            predict_paths([nonfinite_patch], ckpt_path, device="cpu")

        for bad_top_k in (0, -1, True, len(CLASS_NAMES) + 1):
            with pytest.raises(ValueError, match="top_k"):
                predict_patch(valid_patch, loaded, top_k=bad_top_k)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="top_k"):
                predict_paths([valid_patch], ckpt_path, device="cpu", top_k=bad_top_k)  # type: ignore[arg-type]

        for bad_bs in (0, -2, True):
            with pytest.raises(ValueError, match="batch_size"):
                predict_paths([valid_patch], ckpt_path, device="cpu", batch_size=bad_bs)  # type: ignore[arg-type]

        for bad_paths in ([], "valid.tif", b"valid.tif"):
            with pytest.raises(ValueError, match="non-empty sequence"):
                predict_paths(bad_paths, ckpt_path, device="cpu")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="missing required key"):
            predict_patch(valid_patch, {"model_family": "cnn"})


class TestSavePredictionsJsonAndCsv:
    def test_json_and_csv_round_trip_lf_and_overwrite_guard(self, tmp_path: Path) -> None:
        probs = {cls_name: 0.05 for cls_name in CLASS_NAMES}
        probs["Forest"] = 0.55
        payload = {
            "checkpoint": "checkpoints/model.pt",
            "model_family": "cnn",
            "model_type": "eurosat_cnn",
            "bands": list(ALL_BANDS),
            "class_names": list(CLASS_NAMES),
            "device": "cpu",
            "generated_utc": "2026-12-18T00:00:00Z",
            "num_inputs": 1,
            "predictions": [
                {
                    "input_path": "samples/forest_1.tif",
                    "pred_label": "Forest",
                    "pred_idx": 1,
                    "confidence": 0.55,
                    "top_k": [{"label": "Forest", "idx": 1, "prob": 0.55}],
                    "probabilities": probs,
                }
            ],
        }

        out_json = tmp_path / "out" / "preds.json"
        save_predictions_json(payload, out_json)
        assert b"\r\n" not in out_json.read_bytes()
        assert json.loads(out_json.read_text(encoding="utf-8")) == payload

        with pytest.raises(FileExistsError, match="already exists"):
            save_predictions_json(payload, out_json, overwrite=False)
        save_predictions_json({**payload, "num_inputs": 99}, out_json, overwrite=True)
        assert json.loads(out_json.read_text(encoding="utf-8"))["num_inputs"] == 99

        out_csv = tmp_path / "out" / "preds.csv"
        save_predictions_csv(payload["predictions"], CLASS_NAMES, out_csv)
        assert b"\r\n" not in out_csv.read_bytes()
        with out_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["input_path"] == "samples/forest_1.tif"
        assert rows[0]["pred_label"] == "Forest"
        assert rows[0]["pred_idx"] == "1"
        assert rows[0]["confidence"] == "0.550000"
        assert rows[0]["prob_Forest"] == "0.550000"
        assert rows[0]["prob_AnnualCrop"] == "0.050000"

        with pytest.raises(FileExistsError, match="already exists"):
            save_predictions_csv(payload["predictions"], CLASS_NAMES, out_csv, overwrite=False)
        save_predictions_csv(payload["predictions"], CLASS_NAMES, out_csv, overwrite=True)

    def test_csv_validation_errors(self, tmp_path: Path) -> None:
        valid_probs = {cls_name: 0.1 for cls_name in CLASS_NAMES}
        valid_pred = {
            "input_path": "p.tif",
            "pred_label": "AnnualCrop",
            "pred_idx": 0,
            "confidence": 0.1,
            "probabilities": valid_probs,
        }

        with pytest.raises(ValueError, match="non-empty sequence"):
            save_predictions_csv([valid_pred], [], tmp_path / "empty_classes.csv")
        with pytest.raises(ValueError, match="non-empty sequence"):
            save_predictions_csv([valid_pred], "AnnualCrop", tmp_path / "str_classes.csv")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must not be empty"):
            save_predictions_csv([], CLASS_NAMES, tmp_path / "empty_preds.csv")

        missing_cls_csv = tmp_path / "missing_cls.csv"
        missing_cls = {**valid_pred, "probabilities": {"AnnualCrop": 1.0}}
        with pytest.raises(ValueError, match="missing probability for class"):
            save_predictions_csv([missing_cls], CLASS_NAMES, missing_cls_csv)

        for tag, bad_val in (("neg", -0.1), ("nan", float("nan")), ("inf", float("inf"))):
            bad_csv = tmp_path / f"bad_{tag}.csv"
            bad_probs = {**valid_probs, "Forest": bad_val}
            with pytest.raises(ValueError, match="Invalid probability"):
                save_predictions_csv(
                    [{**valid_pred, "probabilities": bad_probs}], CLASS_NAMES, bad_csv
                )

    def test_csv_validation_does_not_leave_partial_file(self, tmp_path: Path) -> None:
        out_csv = tmp_path / "partial.csv"
        bad_pred = {
            "input_path": "p.tif",
            "pred_label": "AnnualCrop",
            "pred_idx": 0,
            "confidence": 0.1,
            "probabilities": {"AnnualCrop": 1.0},  # missing remaining 9 classes
        }
        with pytest.raises(ValueError, match="missing probability for class"):
            save_predictions_csv([bad_pred], CLASS_NAMES, out_csv)
        assert not out_csv.exists(), (
            "save_predictions_csv left a partial file on disk after raising ValueError"
        )


class TestSavePredictionCard:
    def test_top_k_5_reads_full_probabilities_and_rgb_note_behavior(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        patch_path = _write_eurosat_patch(tmp_path / "sample.tif")
        probs = {cls_name: round(0.02 + idx * 0.01, 4) for idx, cls_name in enumerate(CLASS_NAMES)}
        probs["SeaLake"] = 0.40
        # Intentionally store only 3 items in prediction["top_k"] while requesting top_k=5.
        prediction = {
            "input_path": "sample.tif",
            "pred_label": "SeaLake",
            "pred_idx": 9,
            "confidence": 0.40,
            "top_k": [
                {"label": "SeaLake", "idx": 9, "prob": 0.40},
                {"label": "River", "idx": 8, "prob": 0.10},
                {"label": "Residential", "idx": 7, "prob": 0.09},
            ],
            "probabilities": probs,
        }

        figures = _capture_figures(monkeypatch)

        rgb_png = tmp_path / "card_rgb.png"
        save_prediction_card(
            patch_path,
            prediction,
            rgb_png,
            model_label="eurosat_cnn (cnn)",
            model_bands=RGB_BANDS,
            top_k=5,
        )
        assert rgb_png.is_file()
        raw = rgb_png.read_bytes()
        assert len(raw) > 100
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

        rgb_fig = figures[-1]
        nir_title_rgb = rgb_fig.axes[1].get_title()
        bar_title_rgb = rgb_fig.axes[2].get_title()
        assert "B08 not used by model" in nir_title_rgb
        assert "Top-5" in bar_title_rgb
        assert len(rgb_fig.axes[2].patches) == 5

        ms_png = tmp_path / "card_ms.png"
        save_prediction_card(
            patch_path,
            prediction,
            ms_png,
            model_label="eurosat_cnn (cnn)",
            model_bands=ALL_BANDS,
            top_k=5,
        )
        ms_fig = figures[-1]
        assert "B08 not used by model" not in ms_fig.axes[1].get_title()

        with pytest.raises(FileExistsError, match="already exists"):
            save_prediction_card(patch_path, prediction, rgb_png, top_k=5, overwrite=False)
        save_prediction_card(patch_path, prediction, rgb_png, top_k=5, overwrite=True)

    def test_validation_errors(self, tmp_path: Path) -> None:
        patch_path = _write_eurosat_patch(tmp_path / "sample.tif")
        small_patch = _write_eurosat_patch(tmp_path / "small.tif", height=32, width=32)
        probs = {"Alpha": 0.7, "Beta": 0.3}
        pred = {"pred_label": "Alpha", "confidence": 0.7, "probabilities": probs}

        with pytest.raises(ValueError, match="top_k"):
            save_prediction_card(patch_path, pred, tmp_path / "a.png", top_k=0)
        with pytest.raises(ValueError, match="top_k"):
            save_prediction_card(patch_path, pred, tmp_path / "b.png", top_k=3)
        with pytest.raises(ValueError, match="probabilities"):
            save_prediction_card(patch_path, {"pred_label": "Alpha"}, tmp_path / "c.png", top_k=1)
        with pytest.raises(ValueError, match="Invalid probability"):
            save_prediction_card(
                patch_path,
                {"probabilities": {"Alpha": -0.1, "Beta": 0.5}},
                tmp_path / "d.png",
                top_k=1,
            )
        with pytest.raises(ValueError, match="Expected spatial shape \\(64, 64\\)"):
            save_prediction_card(small_patch, pred, tmp_path / "e.png", top_k=2)


class TestPredictCli:
    def test_single_patch_save_figure_succeeds(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        patch_path = _write_eurosat_patch(tmp_path / "one.tif")
        ckpt_path = _make_synthetic_cnn_checkpoint(tmp_path / "cnn_rgb.pt", RGB_BANDS)
        fig_path = tmp_path / "card.png"

        rc = main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--input",
                str(patch_path),
                "--device",
                "cpu",
                "--top-k",
                "3",
                "--figure-top-k",
                "5",
                "--save-figure",
                str(fig_path),
            ]
        )
        assert rc == 0
        assert fig_path.is_file()
        assert fig_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        out = capsys.readouterr().out
        assert "Inputs     : 1" in out

    def test_multi_patch_save_figure_fails_before_predict_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p1 = _write_eurosat_patch(tmp_path / "p1.tif")
        p2 = _write_eurosat_patch(tmp_path / "p2.tif")
        ckpt_path = _make_synthetic_cnn_checkpoint(tmp_path / "cnn.pt", ALL_BANDS)

        called = False

        def _spy_predict_paths(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            nonlocal called
            called = True
            raise AssertionError("predict_paths should not be called")

        monkeypatch.setattr(predict_mod, "predict_paths", _spy_predict_paths)

        with pytest.raises(ValueError, match="requires exactly 1 input GeoTIFF"):
            main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(p1),
                    str(p2),
                    "--save-figure",
                    str(tmp_path / "card.png"),
                ]
            )
        assert called is False

    @pytest.mark.parametrize("flag", ["--output-json", "--output-csv", "--save-figure"])
    def test_overwrite_guard_fails_before_predict_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        flag: str,
    ) -> None:
        p1 = _write_eurosat_patch(tmp_path / "p1.tif")
        ckpt_path = _make_synthetic_cnn_checkpoint(tmp_path / "cnn.pt", ALL_BANDS)
        existing = tmp_path / "already_exists.out"
        existing.write_text("existing", encoding="utf-8")

        called = False

        def _spy_predict_paths(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            nonlocal called
            called = True
            raise AssertionError("predict_paths should not be called")

        monkeypatch.setattr(predict_mod, "predict_paths", _spy_predict_paths)

        with pytest.raises(FileExistsError, match="already exists"):
            main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(p1),
                    flag,
                    str(existing),
                ]
            )
        assert called is False

    def test_batch_output_json_and_csv_succeeds(self, tmp_path: Path) -> None:
        patch_dir = tmp_path / "batch"
        _write_eurosat_patch(patch_dir / "a.tif", offset=10)
        _write_eurosat_patch(patch_dir / "b.tif", offset=90)
        _write_eurosat_patch(patch_dir / "c.tiff", offset=170)
        ckpt_path = _make_synthetic_baseline_checkpoint(tmp_path / "rf_ms.pkl", ALL_BANDS)

        out_json = tmp_path / "out" / "batch.json"
        out_csv = tmp_path / "out" / "batch.csv"
        rc = main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--input",
                str(patch_dir),
                "--batch-size",
                "2",
                "--output-json",
                str(out_json),
                "--output-csv",
                str(out_csv),
            ]
        )
        assert rc == 0
        assert b"\r\n" not in out_json.read_bytes()
        assert b"\r\n" not in out_csv.read_bytes()

        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["num_inputs"] == 3
        assert len(payload["predictions"]) == 3

        with out_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3

    def test_invalid_figure_top_k_does_not_write_partial_outputs(self, tmp_path: Path) -> None:
        p1 = _write_eurosat_patch(tmp_path / "p1.tif")
        ckpt_path = _make_synthetic_cnn_checkpoint(tmp_path / "cnn.pt", ALL_BANDS)
        out_json = tmp_path / "out.json"
        out_csv = tmp_path / "out.csv"
        out_png = tmp_path / "card.png"

        with pytest.raises(ValueError, match="figure_top_k"):
            main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--input",
                    str(p1),
                    "--output-json",
                    str(out_json),
                    "--output-csv",
                    str(out_csv),
                    "--save-figure",
                    str(out_png),
                    "--figure-top-k",
                    "99",
                ]
            )
        assert not out_json.exists()
        assert not out_csv.exists()
        assert not out_png.exists()
