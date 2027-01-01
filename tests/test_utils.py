"""Unit tests for lightweight shared helpers in earthvision.utils."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from earthvision.utils import (
    check_overwrite,
    get_git_commit,
    get_git_status,
    resolve_device,
    to_posix_path_str,
    validate_class_names,
    validate_positive_int,
    write_json,
)


def test_validate_positive_int() -> None:
    assert validate_positive_int(1, "x") == 1
    assert validate_positive_int(42, "x") == 42
    for bad in (0, -3, True, False, 1.5, "2"):
        with pytest.raises(ValueError, match="positive integer"):
            validate_positive_int(bad, "x")


def test_check_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    assert check_overwrite(target, overwrite=False) == target

    target.write_text("hi\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        check_overwrite(target, overwrite=False, label="Report")
    assert check_overwrite(target, overwrite=True) == target


def test_write_json_creates_parents_and_uses_lf(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "data.json"
    written = write_json(out, {"a": 1, "b": [2, 3]})
    assert written == out
    raw = out.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")
    assert json.loads(raw.decode("utf-8")) == {"a": 1, "b": [2, 3]}


def test_to_posix_path_str(tmp_path: Path) -> None:
    sub = tmp_path / "a" / "b.csv"
    assert to_posix_path_str(sub, base_dir=tmp_path) == "a/b.csv"
    assert to_posix_path_str(Path("a/b.csv"), base_dir=tmp_path) == "a/b.csv"


def test_validate_class_names() -> None:
    assert validate_class_names(("A", "B")) == ["A", "B"]
    for bad in ("AB", b"AB", ["A"], ["A", "A"]):
        with pytest.raises(ValueError):
            validate_class_names(bad)  # type: ignore[arg-type]


def test_get_git_status_returns_expected_types() -> None:
    commit = get_git_commit()
    assert commit is None or (isinstance(commit, str) and len(commit) >= 7)
    status_commit, dirty = get_git_status(include_untracked=False)
    assert status_commit is None or (isinstance(status_commit, str) and len(status_commit) >= 7)
    assert dirty is None or isinstance(dirty, bool)


def test_resolve_device_cpu_and_invalid() -> None:
    import torch

    assert resolve_device(None) == torch.device("cpu")
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in ("cpu", "cuda")

    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")
    with pytest.raises(ValueError, match="device must be"):
        resolve_device(123)
