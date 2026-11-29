"""Linux integration coverage for the synthetic model-generated proposal demonstration."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from repopilot.application.patch_proposal_demo import run_patch_proposal_demo

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not sys.platform.startswith("linux"), reason="Manager-owned workspace is Linux-only."
    ),
]


def test_mock_model_proposal_is_staged_and_source_remains_unchanged(tmp_path: Path) -> None:
    report = asyncio.run(run_patch_proposal_demo(temp_parent=tmp_path))

    assert report.outcome == "staged"
    assert report.model_requests == 2
    assert report.proposal_call_id == "mock-proposal-1"
    assert report.proposal_content_sha256 == report.staged_content_sha256
    assert report.source_sha256_before == report.source_sha256_after
    assert report.source_repository_unchanged is True
    assert "return a + b" in report.diff
    assert report.diff_truncated is False
    assert report.diff_trust == "untrusted_model_generated"
    assert report.live_application_enabled is False
    assert report.docker_execution == "NOT_RUN"
    assert report.independent_verification is False
