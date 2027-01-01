"""Shared lightweight utility helpers for EarthVision.

Kept free of top-level heavy imports (``torch``, ``numpy``, ``rasterio``) so
lightweight modules such as ``block_analysis.py`` (which uses ``numpy`` only)
avoid pulling in ``torch`` or ``rasterio``.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def validate_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is a positive integer (rejecting ``bool``).

    Args:
        value: Value to validate.
        name: Parameter name used in error messages.

    Returns:
        Validated integer ``>= 1``.

    Raises:
        ValueError: If ``value`` is a ``bool``, not an ``int``, or ``< 1``.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer (>= 1), got {value!r}.")
    return int(value)


def validate_class_names(class_names: Sequence[str]) -> list[str]:
    """Validate an ordered sequence of unique class names (at least 2 classes).

    Args:
        class_names: Sequence of class name strings (not a bare string or bytes).

    Returns:
        List of validated class name strings.

    Raises:
        ValueError: If ``class_names`` is a string, has fewer than 2 entries, or has duplicates.
    """
    if isinstance(class_names, (str, bytes)):
        raise ValueError("class_names must be a sequence of class name strings, not a string.")
    names = [str(c) for c in class_names]
    if len(names) < 2:
        raise ValueError(f"class_names must contain at least 2 classes, got {len(names)}.")
    if len(set(names)) != len(names):
        raise ValueError(f"class_names contains duplicates: {names}.")
    return names


def check_overwrite(
    path: Path,
    *,
    overwrite: bool,
    label: str = "Output file",
) -> Path:
    """Return ``Path(path)`` or raise ``FileExistsError`` when overwriting is disallowed.

    Args:
        path: Destination path to check.
        overwrite: When ``True``, allows overwriting an existing path.
        label: Human-readable artifact label for the error message.

    Returns:
        Normalized ``Path(path)``.

    Raises:
        FileExistsError: If ``path`` exists and ``overwrite`` is ``False``.
    """
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"{label} already exists: {out_path}. Pass overwrite=True / --overwrite to replace it."
        )
    return out_path


def write_json(path: Path, payload: Any) -> Path:
    """Write ``payload`` as UTF-8 JSON with pure LF line endings.

    Args:
        path: Destination JSON path (parent directories created if absent).
        payload: JSON-serializable object.

    Returns:
        Written ``Path``.

    Raises:
        OSError: If the file cannot be written.
        TypeError: If ``payload`` is not JSON-serializable.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out_path


def to_posix_path_str(path: Path, *, base_dir: Path | None = None) -> str:
    """Format ``path`` as a POSIX string relative to ``base_dir`` (or cwd) when possible.

    Args:
        path: Absolute or relative filesystem path.
        base_dir: Reference base directory; defaults to the current working directory.

    Returns:
        POSIX-formatted path relative to ``base_dir`` if inside it, otherwise absolute POSIX path.
    """
    cwd = (base_dir or Path.cwd()).resolve()
    resolved = path if path.is_absolute() else (cwd / path)
    resolved = resolved.resolve()
    try:
        return resolved.relative_to(cwd).as_posix()
    except ValueError:
        return resolved.as_posix()


def get_git_commit() -> str | None:
    """Return the current git ``HEAD`` commit SHA, or ``None`` if unavailable.

    Args:
        None.

    Returns:
        HEAD commit SHA string, or ``None`` when git is unavailable or not in a repo.
    """
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return None


def get_git_status(*, include_untracked: bool = True) -> tuple[str | None, bool | None]:
    """Return ``(commit_hash, is_dirty)`` for the current git repository.

    Args:
        include_untracked: When ``False``, passes ``--untracked-files=no`` to
            ``git status --porcelain``.

    Returns:
        Tuple of ``(HEAD SHA string or None, dirty bool or None)``; returns
        ``(None, None)`` when git is unavailable or not inside a repository.
    """
    commit = get_git_commit()
    if commit is None:
        return None, None
    status_cmd = ["git", "status", "--porcelain"]
    if not include_untracked:
        status_cmd.append("--untracked-files=no")
    try:
        dirty_out = subprocess.check_output(
            status_cmd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return commit, bool(dirty_out.strip())
    except (subprocess.SubprocessError, OSError):
        return commit, None


def resolve_device(device: torch.device | str | None) -> torch.device:
    """Resolve a PyTorch compute device specifier (imports ``torch`` lazily).

    Args:
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, a ``torch.device``, or ``None`` (CPU).

    Returns:
        Resolved ``torch.device``.

    Raises:
        RuntimeError: If CUDA is explicitly requested while unavailable.
        ValueError: If ``device`` is not a supported specifier.
    """
    import torch

    if device is None:
        return torch.device("cpu")
    if isinstance(device, torch.device):
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device, but CUDA is not available.")
        return device
    if not isinstance(device, str):
        raise ValueError(f"device must be a str, torch.device, or None, got {type(device).__name__}.")
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device='cuda', but CUDA is not available.")
        return torch.device("cuda")
    raise ValueError(f"Unsupported device {device!r}. Expected 'auto', 'cpu', or 'cuda'.")
