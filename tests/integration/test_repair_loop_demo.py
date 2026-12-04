"""Offline repair-loop demonstration with a non-verification fake backend."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from repopilot.application.repair_demo import run_repair_loop_demo
from repopilot.providers.base import TokenUsage

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not sys.platform.startswith("linux"), reason="Secure workspaces are Linux-only."
    ),
]


def test_mock_repair_uses_current_hash_and_fake_pass_is_not_verified(tmp_path: Path) -> None:
    report = asyncio.run(run_repair_loop_demo(temp_parent=tmp_path))

    assert report.outcome == "staged_not_verified"
    assert report.candidate_count == 2
    assert report.repair_attempts == 1
    assert report.verification_executions == 4
    assert report.candidate_sha256[0] != report.candidate_sha256[1]
    assert report.attempt_statuses == ("verification_failed", "verification_passed_simulated")
    assert report.real_backend_used is False
    assert report.all_required_checks_passed is False
    assert report.source_sha256_before == report.source_sha256_after
    assert report.source_repository_unchanged is True
    assert report.workflow_source_unchanged is True
    assert report.live_application_enabled is False


def test_failed_repair_is_classified_as_exhausted_not_infrastructure(tmp_path: Path) -> None:
    report = asyncio.run(
        run_repair_loop_demo(
            temp_parent=tmp_path,
            repair_candidate_content="def add(a: int, b: int) -> int:\n    return a - b\n",
        )
    )

    assert report.outcome == "repair_exhausted"
    assert report.attempt_statuses == ("verification_failed", "verification_failed")
    assert report.repair_attempts == 1
    assert report.source_repository_unchanged is True


def test_missing_repair_usage_stops_before_staging_a_revision(tmp_path: Path) -> None:
    report = asyncio.run(
        run_repair_loop_demo(
            temp_parent=tmp_path,
            response_usages=(TokenUsage(20, 10), TokenUsage(25, 12), None),
            require_complete_usage=True,
        )
    )

    assert report.outcome == "partial"
    assert report.failure_reason == "usage_unavailable"
    assert report.candidate_count == 1
    assert report.repair_attempts == 1
    assert report.provider_requests == 3
    assert report.input_tokens is None and report.output_tokens is None
    assert report.source_repository_unchanged is True


def test_demo_fixture_imports_and_checks_both_candidates_in_isolated_python(
    tmp_path: Path,
) -> None:
    from repopilot.application.repair_demo import _TEST_SOURCE

    root = tmp_path / "isolated-fixture"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    source = root / "src" / "add.py"
    test_file = root / "tests" / "test_add.py"
    isolated_test = _TEST_SOURCE.replace("/workspace", root.as_posix())
    test_file.write_text(isolated_test, encoding="utf-8")

    for candidate, expected_exit, expects_assertion in (
        ("def add(a, b):\n    return a - b\n", 1, True),
        ("def add(a, b):\n    return a + b\n", 0, False),
    ):
        source.write_text(candidate, encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-m",
                "pytest",
                "-q",
                "-c",
                "/dev/null",
                "-p",
                "no:cacheprovider",
                f"--rootdir={root.as_posix()}",
                test_file.as_posix(),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        output = result.stdout + result.stderr
        assert result.returncode == expected_exit, "isolated synthetic pytest exit was unexpected"
        assert ("AssertionError" in output) is expects_assertion
        assert "ModuleNotFoundError" not in output


def test_staged_file_mutation_during_verification_stops_the_loop(tmp_path: Path) -> None:
    report = asyncio.run(
        run_repair_loop_demo(temp_parent=tmp_path, tamper_candidate_during_verification=True)
    )

    assert report.outcome == "blocked"
    assert report.repair_attempts == 0
    assert report.verification_executions == 1
    assert report.all_required_checks_passed is False
    assert report.real_backend_used is False
    assert report.source_repository_unchanged is True


def test_pre_cancelled_repair_loop_does_not_stage_or_verify(tmp_path: Path) -> None:
    cancellation = asyncio.Event()
    cancellation.set()
    report = asyncio.run(run_repair_loop_demo(temp_parent=tmp_path, cancellation=cancellation))

    assert report.outcome == "cancelled"
    assert report.candidate_count == 0
    assert report.repair_attempts == 0
    assert report.verification_executions == 0


def test_missing_trusted_test_targets_return_partial_without_verification(tmp_path: Path) -> None:
    report = asyncio.run(run_repair_loop_demo(temp_parent=tmp_path, trusted_test_paths=()))

    assert report.outcome == "partial"
    assert report.candidate_count == 0
    assert report.verification_executions == 0
    assert report.all_required_checks_passed is False
