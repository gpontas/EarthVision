"""Smoke test: the package is installed and importable."""

import earthvision


def test_package_imports_and_has_version() -> None:
    assert isinstance(earthvision.__version__, str)
    assert earthvision.__version__
