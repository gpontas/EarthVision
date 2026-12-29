"""Unit tests for classical baseline feature extraction and pipeline factories."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

from earthvision.models import (
    PATCH_STAT_NAMES,
    EuroSATCNN,
    baseline_feature_names,
    build_baseline_pipeline,
    build_cnn,
    extract_patch_band_stats,
)
from earthvision.preprocessing import seed_everything
from earthvision.splits import ALL_BANDS, RGB_BANDS


class TestBaselineFeatureNames:
    def test_rgb_and_all_bands_names_and_order(self) -> None:
        rgb_names = baseline_feature_names(RGB_BANDS)
        assert len(rgb_names) == 15
        assert rgb_names == (
            "B04_mean",
            "B04_std",
            "B04_p10",
            "B04_p50",
            "B04_p90",
            "B03_mean",
            "B03_std",
            "B03_p10",
            "B03_p50",
            "B03_p90",
            "B02_mean",
            "B02_std",
            "B02_p10",
            "B02_p50",
            "B02_p90",
        )

        all_names = baseline_feature_names(ALL_BANDS)
        assert len(all_names) == 65
        expected_all = tuple(f"{band}_{stat}" for band in ALL_BANDS for stat in PATCH_STAT_NAMES)
        assert all_names == expected_all

    @pytest.mark.parametrize(
        "bad_bands",
        [(), [], "B04", ("B04", "B99"), ("B04", "B04")],
    )
    def test_invalid_empty_or_string_bands_raise(self, bad_bands: object) -> None:
        with pytest.raises(ValueError):
            baseline_feature_names(bad_bands)  # type: ignore[arg-type]


class TestExtractPatchBandStats:
    @pytest.mark.parametrize("dtype", [np.uint16, np.float32])
    def test_exact_hand_calculated_stats_across_multiple_bands(self, dtype: type[np.number]) -> None:
        # 11 values [0..10] give exact integer percentile indices:
        #   0.10 * (11 - 1) = 1 -> p10 = 1
        #   0.50 * (11 - 1) = 5 -> p50 = 5
        #   0.90 * (11 - 1) = 9 -> p90 = 9
        #   mean = 55 / 11 = 5.0
        #   var(ddof=0) = 2 * (1 + 4 + 9 + 16 + 25) / 11 = 110 / 11 = 10.0 -> std = sqrt(10)
        rng = np.random.default_rng(7)
        base = np.arange(11, dtype=np.int64)
        band0 = rng.permutation(base)
        band1 = np.full(11, 42, dtype=np.int64)
        band2 = 100 + 2 * rng.permutation(base)
        patch = np.stack([band0, band1, band2], axis=0).reshape(3, 1, 11).astype(dtype)

        feats = extract_patch_band_stats(patch)

        assert feats.shape == (15,)
        assert feats.dtype == np.float32
        assert feats.flags["C_CONTIGUOUS"]

        sqrt10 = math.sqrt(10.0)
        expected = np.array(
            [
                5.0,
                sqrt10,
                1.0,
                5.0,
                9.0,
                42.0,
                0.0,
                42.0,
                42.0,
                42.0,
                110.0,
                2.0 * sqrt10,
                102.0,
                110.0,
                118.0,
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(feats, expected, rtol=1e-6, atol=1e-6)

    def test_rejects_invalid_types_and_dtypes(self) -> None:
        with pytest.raises(TypeError, match="numpy.ndarray"):
            extract_patch_band_stats([[[1.0, 2.0]]])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="numeric dtype"):
            extract_patch_band_stats(np.ones((3, 4, 4), dtype=bool))
        with pytest.raises(TypeError, match="numeric dtype"):
            extract_patch_band_stats(np.full((3, 4, 4), "x"))

    @pytest.mark.parametrize(
        "bad_shape",
        [(4, 4), (1, 3, 4, 4), (0, 4, 4), (3, 0, 4), (3, 4, 0)],
    )
    def test_rejects_non_3d_and_zero_sized_arrays(self, bad_shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError):
            extract_patch_band_stats(np.ones(bad_shape, dtype=np.float32))

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_rejects_non_finite_values(self, bad_val: float) -> None:
        arr = np.ones((3, 4, 4), dtype=np.float32)
        arr[1, 2, 3] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            extract_patch_band_stats(arr)


class TestBuildBaselinePipeline:
    def test_rf_pipeline_structure_and_defaults(self) -> None:
        pipe = build_baseline_pipeline("rf", seed=17)
        assert isinstance(pipe, Pipeline)
        assert list(pipe.named_steps.keys()) == ["clf"]
        assert "scaler" not in pipe.named_steps
        clf = pipe.named_steps["clf"]
        assert isinstance(clf, RandomForestClassifier)
        assert clf.n_estimators == 200
        assert clf.n_jobs == 1
        assert clf.random_state == 17

    def test_logreg_pipeline_structure_and_defaults(self) -> None:
        pipe = build_baseline_pipeline("logreg", seed=23)
        assert isinstance(pipe, Pipeline)
        assert list(pipe.named_steps.keys()) == ["scaler", "clf"]
        assert isinstance(pipe.named_steps["scaler"], StandardScaler)
        clf = pipe.named_steps["clf"]
        assert isinstance(clf, LogisticRegression)
        assert clf.max_iter == 1000
        assert clf.random_state == 23

    def test_params_merge_overrides_defaults(self) -> None:
        rf_pipe = build_baseline_pipeline(
            "rf",
            params={"n_estimators": 25, "n_jobs": 2, "max_depth": 4},
            seed=9,
        )
        rf_clf = rf_pipe.named_steps["clf"]
        assert rf_clf.n_estimators == 25
        assert rf_clf.n_jobs == 2
        assert rf_clf.max_depth == 4
        assert rf_clf.random_state == 9

        lr_pipe = build_baseline_pipeline(
            "logreg",
            params={"max_iter": 250, "C": 0.25},
            seed=11,
        )
        lr_clf = lr_pipe.named_steps["clf"]
        assert lr_clf.max_iter == 250
        assert lr_clf.C == 0.25
        assert lr_clf.random_state == 11

    @pytest.mark.parametrize("model_type", ["rf", "logreg"])
    def test_random_state_in_params_raises(self, model_type: str) -> None:
        with pytest.raises(ValueError, match="random_state"):
            build_baseline_pipeline(model_type, params={"random_state": 0}, seed=42)

    @pytest.mark.parametrize("bad_model_type", ["svm", "cnn", ""])
    def test_invalid_model_type_raises(self, bad_model_type: str) -> None:
        with pytest.raises(ValueError, match="Unsupported baseline model_type"):
            build_baseline_pipeline(bad_model_type)

    @pytest.mark.parametrize("bad_seed", [True, False, 3.14, "42", None])
    def test_invalid_seed_raises(self, bad_seed: object) -> None:
        with pytest.raises(ValueError, match="seed"):
            build_baseline_pipeline("rf", seed=bad_seed)  # type: ignore[arg-type]

    def test_non_mapping_params_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="mapping"):
            build_baseline_pipeline("rf", params=["bad"])  # type: ignore[arg-type]


class TestEuroSATCNN:
    @pytest.mark.parametrize("in_channels", [3, 13])
    @pytest.mark.parametrize("convs_per_stage", [1, 2])
    @pytest.mark.parametrize("channels", [(16,), (8, 16), (32, 64, 128, 256)])
    def test_forward_shape_and_dtype_across_configs(
        self,
        in_channels: int,
        convs_per_stage: int,
        channels: tuple[int, ...],
    ) -> None:
        model = EuroSATCNN(
            in_channels=in_channels,
            num_classes=10,
            channels=channels,
            convs_per_stage=convs_per_stage,
            dropout=0.2,
        )
        model.eval()
        x = torch.randn(2, in_channels, 32, 32, dtype=torch.float32)
        out = model(x)
        assert out.shape == (2, 10)
        assert out.dtype == torch.float32
        assert bool(torch.isfinite(out).all())

    def test_parameter_count_exact_rgb_and_ms(self) -> None:
        rgb_model = EuroSATCNN(3, 10, (32, 64, 128, 256), convs_per_stage=2)
        ms_model = EuroSATCNN(13, 10, (32, 64, 128, 256), convs_per_stage=2)
        rgb_params = sum(p.numel() for p in rgb_model.parameters())
        ms_params = sum(p.numel() for p in ms_model.parameters())
        assert rgb_params == 1_175_786
        assert ms_params == 1_178_666
        assert ms_params - rgb_params == (13 - 3) * 32 * 9

    def test_model_kwargs_pure_python_and_reconstructs_identical_model(self) -> None:
        model = EuroSATCNN(
            in_channels=13,
            num_classes=7,
            channels=(8, 16),
            convs_per_stage=1,
            dropout=0.25,
        )
        kwargs = model.model_kwargs()
        assert kwargs == {
            "in_channels": 13,
            "num_classes": 7,
            "channels": [8, 16],
            "convs_per_stage": 1,
            "dropout": 0.25,
        }
        assert type(kwargs["in_channels"]) is int
        assert type(kwargs["num_classes"]) is int
        assert type(kwargs["channels"]) is list
        assert all(type(c) is int for c in kwargs["channels"])
        assert type(kwargs["convs_per_stage"]) is int
        assert type(kwargs["dropout"]) is float

        rebuilt = EuroSATCNN(**kwargs)
        rebuilt.load_state_dict(model.state_dict())
        model.eval()
        rebuilt.eval()
        x = torch.randn(3, 13, 16, 16, dtype=torch.float32)
        torch.testing.assert_close(rebuilt(x), model(x), rtol=0.0, atol=0.0)

    def test_deterministic_forward_backward_reproducibility(self) -> None:
        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            def _run_step() -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
                seed_everything(42, deterministic=True)
                model = EuroSATCNN(
                    in_channels=13,
                    num_classes=10,
                    channels=(8, 16),
                    convs_per_stage=2,
                    dropout=0.2,
                )
                model.train()
                x = torch.randn(4, 13, 16, 16, dtype=torch.float32)
                y = torch.randint(0, 10, (4,), dtype=torch.long)
                logits = model(x)
                loss = nn.CrossEntropyLoss()(logits, y)
                loss.backward()
                grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
                assert len(grads) == sum(1 for _ in model.parameters())
                return loss.detach().clone(), logits.detach().clone(), grads

            loss1, logits1, grads1 = _run_step()
            loss2, logits2, grads2 = _run_step()

            assert bool(torch.isfinite(loss1))
            torch.testing.assert_close(loss1, loss2, rtol=0.0, atol=0.0)
            torch.testing.assert_close(logits1, logits2, rtol=0.0, atol=0.0)
            assert len(grads1) == len(grads2) > 0
            for g1, g2 in zip(grads1, grads2):
                torch.testing.assert_close(g1, g2, rtol=0.0, atol=0.0)
        finally:
            torch.use_deterministic_algorithms(prev_det)

    def test_rejects_invalid_hyperparameters_and_inputs(self) -> None:
        for bad_in in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="in_channels"):
                EuroSATCNN(in_channels=bad_in)  # type: ignore[arg-type]

        for bad_cls in (1, 0, -3, True):
            with pytest.raises(ValueError, match="num_classes"):
                EuroSATCNN(3, num_classes=bad_cls)  # type: ignore[arg-type]

        for bad_channels in ((), [], "32", (0,), (8, -1), (True, 16)):
            with pytest.raises(ValueError, match="channels"):
                EuroSATCNN(3, channels=bad_channels)  # type: ignore[arg-type]

        for bad_cps in (0, -1, True):
            with pytest.raises(ValueError, match="convs_per_stage"):
                EuroSATCNN(3, convs_per_stage=bad_cps)  # type: ignore[arg-type]

        for bad_dropout in (-0.1, 1.0, 1.5, float("nan"), float("inf"), True, "0.2"):
            with pytest.raises(ValueError, match="dropout"):
                EuroSATCNN(3, dropout=bad_dropout)  # type: ignore[arg-type]

        model = EuroSATCNN(3, 10, (8, 16), convs_per_stage=1)
        with pytest.raises(ValueError, match="4D input tensor"):
            model(torch.zeros((3, 16, 16), dtype=torch.float32))
        with pytest.raises(ValueError, match="4D input tensor"):
            model(torch.zeros((2, 3, 16), dtype=torch.float32))
        with pytest.raises(ValueError, match="Expected 3 input channels"):
            model(torch.zeros((2, 13, 16, 16), dtype=torch.float32))


class TestBuildCNN:
    def test_defaults_and_overrides(self) -> None:
        default_model = build_cnn(in_channels=3)
        assert isinstance(default_model, EuroSATCNN)
        assert default_model.model_kwargs() == {
            "in_channels": 3,
            "num_classes": 10,
            "channels": [32, 64, 128, 256],
            "convs_per_stage": 2,
            "dropout": 0.2,
        }

        custom_model = build_cnn(
            in_channels=13,
            num_classes=5,
            params={"channels": [8, 16], "convs_per_stage": 1, "dropout": 0.35},
        )
        assert custom_model.model_kwargs() == {
            "in_channels": 13,
            "num_classes": 5,
            "channels": [8, 16],
            "convs_per_stage": 1,
            "dropout": 0.35,
        }

    def test_rejects_unknown_keys_and_non_mapping_params(self) -> None:
        with pytest.raises(ValueError, match="Unknown keys"):
            build_cnn(3, params={"learning_rate": 1e-3})
        with pytest.raises(TypeError, match="mapping"):
            build_cnn(3, params=["bad"])  # type: ignore[arg-type]
