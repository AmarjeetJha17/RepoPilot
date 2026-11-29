"""Offline repair-loop demonstration with a non-verification fake backend."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from repopilot.application.repair_demo import run_repair_loop_demo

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
