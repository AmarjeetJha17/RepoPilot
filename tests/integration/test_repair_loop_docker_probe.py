"""Optional real rootless Docker repair probe; skipped without an operator image."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from repopilot.application.repair_demo import run_repair_loop_demo
from repopilot.sandbox.docker_backend import (
    DockerContext,
    ReadinessStatus,
    diagnose_docker,
)
from repopilot.sandbox.execution import SandboxConfig

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Docker probe is Linux-only."),
    pytest.mark.skipif(
        not os.environ.get("REPOPILOT_REPAIR_IMAGE"), reason="No approved image supplied."
    ),
]


def test_repair_loop_uses_real_rootless_docker_when_opted_in() -> None:
    image = os.environ["REPOPILOT_REPAIR_IMAGE"]
    context = DockerContext(os.environ.get("REPOPILOT_DOCKER_CONTEXT", "default"))
    with TemporaryDirectory(prefix="repopilot-repair-readiness-") as temporary:
        readiness = asyncio.run(
            diagnose_docker(SandboxConfig(image), Path(temporary), docker_context=context)
        )
    if readiness.status is not ReadinessStatus.READY:
        pytest.skip(f"Docker probe NOT_RUN: {readiness.reason.value}")

    report = asyncio.run(run_repair_loop_demo(approved_image=image, docker_context=context.value))

    assert report.outcome == "verified_checks_passed"
    assert report.docker_probe == "RUN"
    assert report.real_backend_used is True
    assert report.all_required_checks_passed is True
    assert report.verification_executions == 4
    assert report.attempt_statuses == ("verification_failed", "verified")
    assert report.source_repository_unchanged is True
    assert report.workflow_source_unchanged is True
