"""CLI wrapper to aggregate EarthVision evaluation metrics across run directories."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from earthvision.evaluate import aggregate_evaluation_summary

_VALID_SPLITS: tuple[str, ...] = ("val", "test")


def discover_run_dirs(
    runs_dir: Path,
    split: Literal["val", "test"] = "test",
) -> list[Path]:
    """Discover run directories containing evaluation metrics for the requested split.

    Scans direct child directories of ``runs_dir`` sorted by name and selects those
    containing ``<split>_metrics.json`` (or ``metrics.json`` as a fallback when
    ``split == "val"``).

    Args:
        runs_dir: Directory containing per-run subdirectories (for example ``results/runs``).
        split: Evaluation split name (``"val"`` or ``"test"``).

    Returns:
        Sorted list of matching run directory ``Path`` objects.

    Raises:
        FileNotFoundError: If ``runs_dir`` does not exist or is not a directory.
        ValueError: If ``split`` is invalid or no matching run directories are found.
    """
    if split not in _VALID_SPLITS:
        raise ValueError(f"Unsupported split {split!r}. Expected one of {_VALID_SPLITS}.")
    resolved_dir = Path(runs_dir)
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {resolved_dir}")

    matched: list[Path] = []
    for child in sorted(resolved_dir.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        target = child / f"{split}_metrics.json"
        if target.is_file():
            matched.append(child)
        elif split == "val" and (child / "metrics.json").is_file():
            matched.append(child)

    if not matched:
        raise ValueError(
            f"No run directories containing metrics for split={split!r} found under {resolved_dir}."
        )
    return matched


def summarize_runs(
    runs_dir: Path,
    *,
    split: Literal["val", "test"] = "test",
    output_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Discover runs under ``runs_dir`` and aggregate metrics into a summary dictionary.

    Args:
        runs_dir: Directory containing per-run subdirectories.
        split: Evaluation split name (``"val"`` or ``"test"``).
        output_path: Optional output JSON path (UTF-8, LF endings).
        overwrite: If ``False``, raise ``FileExistsError`` when ``output_path`` already exists.

    Returns:
        Aggregated summary dictionary produced by ``aggregate_evaluation_summary``.

    Raises:
        FileNotFoundError: If ``runs_dir`` does not exist or is not a directory.
        FileExistsError: If ``output_path`` already exists and ``overwrite=False``.
        ValueError: If ``split`` is invalid, no matching runs exist, or aggregation fails.
    """
    if output_path is not None:
        resolved_out = Path(output_path)
        if resolved_out.exists() and not overwrite:
            raise FileExistsError(
                f"Output file already exists: {resolved_out}. Pass --overwrite to replace it."
            )
    else:
        resolved_out = None

    run_dirs = discover_run_dirs(runs_dir, split=split)
    return aggregate_evaluation_summary(run_dirs, split=split, output_path=resolved_out)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``python -m earthvision.summarize``.

    Args:
        None.

    Returns:
        Configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        description="Aggregate evaluation metrics across EarthVision run directories."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("results/runs"),
        help="Directory containing per-run artifact folders (default: results/runs).",
    )
    parser.add_argument(
        "--split",
        choices=list(_VALID_SPLITS),
        default="test",
        help="Split to summarize ('test' by default, or 'val').",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output summary JSON path (default: results/<split>_summary.json).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output summary JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to rebuild an aggregated evaluation summary JSON.

    Args:
        argv: Optional sequence of CLI arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` on success).

    Raises:
        SystemExit: On invalid CLI arguments.
        FileNotFoundError: If ``--runs-dir`` does not exist.
        FileExistsError: If ``--output`` exists without ``--overwrite``.
        ValueError: If no matching run directories exist or aggregation fails.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path = args.output if args.output is not None else Path("results") / f"{args.split}_summary.json"
    summary = summarize_runs(
        args.runs_dir,
        split=args.split,
        output_path=output_path,
        overwrite=bool(args.overwrite),
    )
    print(
        f"Summarized {summary['num_runs']} {summary['split']} run(s) "
        f"into {len(summary['groups'])} group(s) and {len(summary['comparisons'])} comparison(s) "
        f"-> {output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
