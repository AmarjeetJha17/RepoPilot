"""Opt-in real Docker scoring for the synthetic evaluation suite."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from repopilot.evaluation.manifest import load_manifest
from repopilot.evaluation.models import EvaluationMode
from repopilot.evaluation.runner import EvaluationConfig, EvaluationRunner

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.environ.get("REPOPILOT_EVALUATION_IMAGE")
        or not os.environ.get("REPOPILOT_PRIVATE_BENCHMARK_ROOT"),
        reason="Set a pre-provisioned image and external private data root to opt in.",
    ),
]


def test_real_docker_evaluation_preflights_and_independently_scores_candidate() -> None:
    repository = Path(__file__).resolve().parents[2]
    suite_root = repository / "benchmarks" / "suites" / "python-maintenance-v1"
    suite = load_manifest(
        suite_root / "manifest.json",
        benchmark_root=suite_root / "fixtures",
        private_root=Path(os.environ["REPOPILOT_PRIVATE_BENCHMARK_ROOT"]),
    )
    runner = EvaluationRunner(suite, repo_revision="integration-test")
    report = asyncio.run(
        runner.run(
            EvaluationConfig(
                mode=EvaluationMode.REAL_DOCKER,
                case_ids=("case-001",),
                image=os.environ["REPOPILOT_EVALUATION_IMAGE"],
                docker_context=os.environ.get("REPOPILOT_DOCKER_CONTEXT", "rootless"),
            )
        )
    )

    assert len(report.preflight) == 1
    assert report.preflight[0].valid is True
    no_agent = next(case for case in report.cases if case.baseline_kind == "no_agent")
    scripted = next(case for case in report.cases if case.baseline_kind == "scripted_agent")
    assert no_agent.task_oracle_passed is False
    assert no_agent.regression_oracle_passed is True
    assert scripted.task_oracle_passed is True
    assert scripted.regression_oracle_passed is True
    assert scripted.all_required_checks_passed is True
    assert scripted.real_backend_used is True
    assert scripted.source_unchanged is True
