"""Distribution checks keep private benchmark payloads out of public builds."""

from __future__ import annotations

import json
import tarfile
import zipfile
from pathlib import Path

import pytest
from scripts.check_public_distributions import verify_public_distributions

pytestmark = pytest.mark.security


def _public_manifest(path: Path, *, case_fields: dict[str, object] | None = None) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "suite_id": "public-test",
                "suite_version": "1.0.0",
                "cases": [
                    {"id": "case-001", "task": "A public synthetic task", **(case_fields or {})}
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_public_wheel_and_sdist_without_private_paths_pass(tmp_path: Path) -> None:
    distribution_root = tmp_path / "dist"
    distribution_root.mkdir()
    with zipfile.ZipFile(distribution_root / "repopilot.whl", "w") as wheel:
        wheel.writestr("repopilot/__init__.py", "")
    with tarfile.open(distribution_root / "repopilot.tar.gz", "w:gz") as source:
        public_file = tmp_path / "README.md"
        public_file.write_text("public", encoding="utf-8")
        source.add(public_file, arcname="repopilot/README.md")

    verify_public_distributions(
        distribution_root,
        _public_manifest(tmp_path / "manifest.json"),
    )


def test_distribution_with_private_benchmark_member_is_rejected(tmp_path: Path) -> None:
    distribution_root = tmp_path / "dist"
    distribution_root.mkdir()
    with zipfile.ZipFile(distribution_root / "repopilot.whl", "w") as wheel:
        wheel.writestr("repopilot/__init__.py", "")
        wheel.writestr("benchmarks/private/v1/oracle.py", "opaque")

    with pytest.raises(ValueError, match="held-out benchmark paths"):
        verify_public_distributions(
            distribution_root,
            _public_manifest(tmp_path / "manifest.json"),
        )


def test_public_manifest_with_private_artifact_fields_is_rejected(tmp_path: Path) -> None:
    distribution_root = tmp_path / "dist"
    distribution_root.mkdir()
    with zipfile.ZipFile(distribution_root / "repopilot.whl", "w") as wheel:
        wheel.writestr("repopilot/__init__.py", "")

    with pytest.raises(ValueError, match="evaluator-private fields"):
        verify_public_distributions(
            distribution_root,
            _public_manifest(tmp_path / "manifest.json", case_fields={"reference_solution": {}}),
        )
