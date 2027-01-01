"""Unit and CLI tests for earthvision.summarize."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from earthvision.splits import ALL_BANDS, CLASS_NAMES, RGB_BANDS
from earthvision.summarize import discover_run_dirs, main, summarize_runs


def _write_metrics_json(
    path: Path,
    *,
    run_id: str,
    split: str,
    bands: tuple[str, ...],
    seed: int,
    accuracy: float,
    macro_f1: float,
    split_csv: str = "data/splits/spatial_utm25km_v1.csv",
    include_provenance: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    per_class = {
        cls_name: {"precision": macro_f1, "recall": macro_f1, "f1": macro_f1, "support": 10}
        for cls_name in CLASS_NAMES
    }
    payload: dict[str, object] = {
        "run_id": run_id,
        "split": split,
        "model_family": "cnn",
        "model_type": "eurosat_cnn",
        "num_samples": 100,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": macro_f1,
        "class_names": list(CLASS_NAMES),
        "per_class": per_class,
        "confusion_matrix": [[0] * len(CLASS_NAMES) for _ in CLASS_NAMES],
    }
    if include_provenance:
        payload["bands"] = list(bands)
        payload["split_csv"] = split_csv
        payload["seed"] = seed
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def _write_resolved_config(
    run_dir: Path,
    *,
    bands: tuple[str, ...],
    seed: int,
    split_csv: str = "data/splits/spatial_utm25km_v1.csv",
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "config": {
            "bands": list(bands),
            "seed": seed,
            "split_csv": split_csv,
        }
    }
    (run_dir / "resolved_config.json").write_text(
        json.dumps(resolved, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def test_discover_run_dirs_filters_and_handles_val_fallback(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    with pytest.raises(FileNotFoundError, match="Runs directory not found"):
        discover_run_dirs(runs_dir, split="test")

    runs_dir.mkdir()
    (runs_dir / "README.txt").write_text("ignore me\n", encoding="utf-8")
    (runs_dir / "empty_dir").mkdir()

    with pytest.raises(ValueError, match="No run directories"):
        discover_run_dirs(runs_dir, split="test")

    run_a = runs_dir / "run_a"
    run_b = runs_dir / "run_b"
    run_c = runs_dir / "run_c"
    _write_metrics_json(run_b / "test_metrics.json", run_id="run_b", split="test", bands=RGB_BANDS, seed=42, accuracy=0.9, macro_f1=0.89)
    _write_metrics_json(run_a / "test_metrics.json", run_id="run_a", split="test", bands=ALL_BANDS, seed=42, accuracy=0.95, macro_f1=0.94)
    _write_metrics_json(run_c / "metrics.json", run_id="run_c", split="val", bands=RGB_BANDS, seed=42, accuracy=0.91, macro_f1=0.90)

    assert discover_run_dirs(runs_dir, split="test") == [run_a, run_b]
    assert discover_run_dirs(runs_dir, split="val") == [run_c]


def test_discover_run_dirs_rejects_invalid_split(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    with pytest.raises(ValueError, match="Unsupported split"):
        discover_run_dirs(runs_dir, split="train")  # type: ignore[arg-type]


def test_summarize_runs_and_cli_group_compare_and_overwrite_guard(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_metrics_json(
        runs_dir / "rgb_seed42" / "test_metrics.json",
        run_id="rgb_seed42",
        split="test",
        bands=RGB_BANDS,
        seed=42,
        accuracy=0.90,
        macro_f1=0.88,
    )
    _write_metrics_json(
        runs_dir / "ms_seed42" / "test_metrics.json",
        run_id="ms_seed42",
        split="test",
        bands=ALL_BANDS,
        seed=42,
        accuracy=0.94,
        macro_f1=0.93,
    )
    # Non-run directory should be ignored automatically.
    (runs_dir / "notes").mkdir()

    out_path = tmp_path / "out" / "test_summary.json"
    rc = main(
        [
            "--runs-dir",
            str(runs_dir),
            "--split",
            "test",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    assert b"\r\n" not in out_path.read_bytes()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["split"] == "test"
    assert payload["num_runs"] == 2
    assert len(payload["groups"]) == 2
    assert len(payload["comparisons"]) == 1
    comp = payload["comparisons"][0]
    assert comp["accuracy_delta_ms_minus_rgb"] == pytest.approx(0.04, abs=1e-12)
    assert comp["macro_f1_delta_ms_minus_rgb"] == pytest.approx(0.05, abs=1e-12)

    with pytest.raises(FileExistsError, match="already exists"):
        main(
            [
                "--runs-dir",
                str(runs_dir),
                "--split",
                "test",
                "--output",
                str(out_path),
            ]
        )

    summary = summarize_runs(runs_dir, split="test", output_path=out_path, overwrite=True)
    assert summary["num_runs"] == 2


def test_summarize_runs_val_fallback_reads_resolved_config(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "rgb_val_only"
    _write_metrics_json(
        run_dir / "metrics.json",
        run_id="rgb_val_only",
        split="val",
        bands=RGB_BANDS,
        seed=42,
        accuracy=0.91,
        macro_f1=0.90,
        include_provenance=False,
    )
    _write_resolved_config(run_dir, bands=RGB_BANDS, seed=42)

    summary = summarize_runs(runs_dir, split="val")
    assert summary["split"] == "val"
    assert summary["num_runs"] == 1
    assert summary["groups"][0]["seeds"] == [42]
