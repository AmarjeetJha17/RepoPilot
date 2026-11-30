"""CLI selection of versioned public evaluation suites."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.run_evaluation import _parser, _suite_root

pytestmark = pytest.mark.unit


def test_suite_root_defaults_to_the_public_development_suite(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    expected = repository / "benchmarks" / "suites" / "python-maintenance-v1"
    expected.mkdir(parents=True)

    assert _suite_root(repository, None) == expected.resolve()
    assert _parser().parse_args([]).suite_root is None


def test_suite_root_can_select_another_public_manifest(tmp_path: Path) -> None:
    custom = tmp_path / "replacement-suite"
    custom.mkdir()
    arguments = _parser().parse_args(["--suite-root", str(custom)])

    assert arguments.suite_root == custom
    assert _suite_root(Path("/unused"), arguments.suite_root) == custom.resolve()


def test_suite_root_rejects_a_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _suite_root(tmp_path, tmp_path / "missing")
