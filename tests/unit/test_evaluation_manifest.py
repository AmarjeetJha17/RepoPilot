"""Manifest parsing and fixture-boundary contracts."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from repopilot.evaluation.manifest import load_manifest

pytestmark = pytest.mark.unit


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_suite(root: Path) -> tuple[Path, Path, dict[str, object]]:
    fixtures = root / "fixtures" / "case-001"
    private = root / "private"
    public_manifest_root = root / "public"
    public_manifest_root.mkdir(parents=True)
    for directory in (
        fixtures / "src",
        fixtures / "tests",
        private / "oracles",
        private / "references",
        private / "scripts",
    ):
        directory.mkdir(parents=True)
    (fixtures / "src" / "target.py").write_text("def f(): return 0\n", encoding="utf-8")
    (fixtures / "tests" / "test_public.py").write_text(
        "def test_public(): pass\n", encoding="utf-8"
    )
    (private / "oracles" / "case-001-task.py").write_text(
        "opaque evaluator artifact A\n", encoding="utf-8"
    )
    (private / "oracles" / "case-001-regression.py").write_text(
        "opaque evaluator artifact B\n", encoding="utf-8"
    )
    (private / "references" / "case-001.py").write_text(
        "opaque reference artifact\n", encoding="utf-8"
    )
    (private / "scripts" / "case-001.py").write_text("opaque scripted artifact\n", encoding="utf-8")
    private_manifest = {
        "schema_version": 1,
        "suite_id": "synthetic",
        "suite_version": "1.0.0",
        "cases": [
            {
                "case_id": "case-001",
                "oracle_refs": [
                    {
                        "role": "task",
                        "path": "oracles/case-001-task.py",
                        "sha256": _digest(private / "oracles" / "case-001-task.py"),
                    },
                    {
                        "role": "regression",
                        "path": "oracles/case-001-regression.py",
                        "sha256": _digest(private / "oracles" / "case-001-regression.py"),
                    },
                ],
                "reference_solution": {
                    "path": "references/case-001.py",
                    "sha256": _digest(private / "references" / "case-001.py"),
                },
                "scripted_candidate": {
                    "path": "scripts/case-001.py",
                    "sha256": _digest(private / "scripts" / "case-001.py"),
                },
            }
        ],
    }
    (private / "manifest.json").write_text(json.dumps(private_manifest), encoding="utf-8")
    manifest_path = public_manifest_root / "manifest.json"
    suite_data: dict[str, object] = {
        "schema_version": 1,
        "suite_id": "synthetic",
        "suite_version": "1.0.0",
        "cases": [
            {
                "id": "case-001",
                "task": "Correct the behavior.",
                "category": "arithmetic",
                "difficulty": "easy",
                "fixture_ref": "case-001",
                "fixture_sha256": "0" * 64,
                "allowed_modification_paths": ["src/target.py"],
                "public_verification_targets": ["tests/test_public.py"],
                "resource_limits": {
                    "timeout_seconds": 30,
                    "memory_bytes": 268435456,
                    "cpu_count": 1,
                    "pids": 64,
                    "tmpfs_bytes": 67108864,
                    "output_bytes": 262144,
                },
            }
        ],
    }
    manifest_path.write_text(json.dumps(suite_data), encoding="utf-8")
    return manifest_path, private, suite_data


def test_manifest_verifies_files_and_returns_public_view_without_private_references(
    tmp_path: Path,
) -> None:
    manifest_path, private, _ = _write_suite(tmp_path)
    fixture = tmp_path / "fixtures" / "case-001"
    from repopilot.evaluation.fixtures import tree_sha256

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["cases"][0]["fixture_sha256"] = tree_sha256(fixture)
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    suite = load_manifest(
        manifest_path,
        benchmark_root=tmp_path / "fixtures",
        private_root=private,
    )
    case = suite.manifest.cases[0]
    public = case.agent_view()

    assert suite.manifest_sha256 == _digest(manifest_path)
    assert public.case_id == "case-001"
    assert public.task == "Correct the behavior."
    assert public.public_verification_targets == ("tests/test_public.py",)
    assert not hasattr(case, "oracle_refs")
    assert not hasattr(case, "reference_solution")
    assert not hasattr(case, "scripted_candidate")
    assert "oracle_refs" not in manifest_path.read_text(encoding="utf-8")


def test_initial_suite_contains_ten_distinct_versioned_cases() -> None:
    repository = Path(__file__).resolve().parents[2]
    suite_root = repository / "benchmarks" / "suites" / "python-maintenance-v1"
    suite = load_manifest(
        suite_root / "manifest.json",
        benchmark_root=suite_root / "fixtures",
    )

    assert suite.manifest.suite_version == "1.0.0"
    assert len(suite.manifest.cases) == 10
    public_manifest_text = (suite_root / "manifest.json").read_text(encoding="utf-8")
    assert not any(
        field in public_manifest_text
        for field in ("oracle_refs", "reference_solution", "scripted_candidate", "oracle_sha256")
    )
    assert {case.category for case in suite.manifest.cases} == {
        "arithmetic",
        "empty_input",
        "boundary",
        "string_normalization",
        "off_by_one",
        "dictionary_aggregation",
        "sorting",
        "exception_handling",
        "cross_function",
        "stateful_processing",
    }
    for case in suite.manifest.cases:
        fixture = suite_root / "fixtures" / case.fixture_ref
        assert (fixture / case.allowed_modification_paths[0]).is_file()
        assert (fixture / case.public_verification_targets[0]).is_file()
        assert not (fixture / "tests" / "oracle_private").exists()


def test_replacement_suite_is_distinct_and_has_no_private_manifest_fields() -> None:
    repository = Path(__file__).resolve().parents[2]
    suite_root = repository / "benchmarks" / "suites" / "python-maintenance-heldout-v2"
    suite = load_manifest(
        suite_root / "manifest.json",
        benchmark_root=suite_root / "fixtures",
    )

    assert suite.manifest.suite_id == "python-maintenance-heldout-v2"
    assert suite.manifest.suite_version == "2.0.0"
    assert len(suite.manifest.cases) == 10
    assert {case.id for case in suite.manifest.cases} == {
        f"case-{number}" for number in range(101, 111)
    }
    manifest = (suite_root / "manifest.json").read_text(encoding="utf-8")
    assert not any(
        marker in manifest
        for marker in ("oracle_refs", "reference_solution", "scripted_candidate", "oracle_sha256")
    )
    assert all(
        len(case.allowed_modification_paths) == 1 and case.agent_view().case_id == case.id
        for case in suite.manifest.cases
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(schema_version=2), "schema"),
        (lambda d: d.update(unexpected=True), "unexpected"),
        (lambda d: d["cases"][0].update(oracle_refs=[]), "Extra inputs"),
        (lambda d: d["cases"].append(d["cases"][0]), "duplicate"),
        (lambda d: d["cases"][0].update(fixture_ref="../outside"), "path"),
        (lambda d: d["cases"][0].update(allowed_modification_paths=["/outside.py"]), "path"),
        (lambda d: d["cases"][0].update(fixture_sha256="g" * 64), "digest"),
        (
            lambda d: d["cases"][0].update(
                resource_limits={
                    "timeout_seconds": 0,
                    "memory_bytes": 268435456,
                    "cpu_count": 1,
                    "pids": 64,
                    "tmpfs_bytes": 67108864,
                    "output_bytes": 262144,
                }
            ),
            "timeout",
        ),
        (
            lambda d: d["cases"][0].update(protected_paths=["src/target.py"]),
            "overlap",
        ),
    ],
)
def test_manifest_rejects_invalid_or_unsafe_fields(
    tmp_path: Path, mutate: object, message: str
) -> None:
    manifest_path, private, data = _write_suite(tmp_path)
    from repopilot.evaluation.fixtures import tree_sha256

    data["cases"][0]["fixture_sha256"] = tree_sha256(tmp_path / "fixtures" / "case-001")
    mutate(data)  # type: ignore[operator]
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_manifest(manifest_path, benchmark_root=tmp_path / "fixtures", private_root=private)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="No-follow fixture boundary is Linux-only."
)
def test_manifest_rejects_symlink_in_fixture(tmp_path: Path) -> None:
    manifest_path, private, data = _write_suite(tmp_path)
    from repopilot.evaluation.fixtures import tree_sha256

    fixture = tmp_path / "fixtures" / "case-001"
    data["cases"][0]["fixture_sha256"] = tree_sha256(fixture)
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    (fixture / "src" / "linked.py").symlink_to(fixture / "src" / "target.py")

    with pytest.raises(ValueError, match="symlink"):
        load_manifest(manifest_path, benchmark_root=tmp_path / "fixtures", private_root=private)


def test_private_artifact_root_must_be_outside_the_repository(tmp_path: Path) -> None:
    manifest_path, private, data = _write_suite(tmp_path)
    from repopilot.evaluation.fixtures import tree_sha256

    data["cases"][0]["fixture_sha256"] = tree_sha256(tmp_path / "fixtures" / "case-001")
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / ".git").mkdir()

    with pytest.raises(ValueError, match="outside the repository"):
        load_manifest(
            manifest_path,
            benchmark_root=tmp_path / "fixtures",
            private_root=private,
        )
