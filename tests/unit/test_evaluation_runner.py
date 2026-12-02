"""Explicit evaluation modes and offline non-scoring behavior."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from repopilot.evaluation.manifest import load_manifest
from repopilot.evaluation.models import (
    CaseStatus,
    EvaluationMode,
    LiveAttemptStatus,
    SafeCheckEvidence,
)
from repopilot.evaluation.oracle import OracleScore
from repopilot.evaluation.runner import (
    EvaluationConfig,
    EvaluationRunner,
    _oracle_failure_category,
    _safe_public_pass,
)
from repopilot.sandbox.execution import CleanupStatus, ExecutionStatus, VerificationCommand

pytestmark = pytest.mark.unit


def _runner() -> EvaluationRunner:
    repository = Path(__file__).resolve().parents[2]
    suite_root = repository / "benchmarks" / "suites" / "python-maintenance-v1"
    suite = load_manifest(
        suite_root / "manifest.json",
        benchmark_root=suite_root / "fixtures",
    )
    return EvaluationRunner(suite, repo_revision="test-revision")


def test_static_mode_validates_suite_without_agent_or_sandbox_execution() -> None:
    report = asyncio.run(_runner().run(EvaluationConfig(mode=EvaluationMode.STATIC)))

    assert len(report.cases) == 10
    assert all(case.status is CaseStatus.NOT_RUN for case in report.cases)
    assert all(case.baseline_kind == "static" for case in report.cases)
    assert report.metrics.attempted_cases == 0
    assert report.metrics.task_success_rate.value is None
    assert report.metadata.execution_mode is EvaluationMode.STATIC


def test_static_repetitions_are_recorded_per_case() -> None:
    report = asyncio.run(
        _runner().run(
            EvaluationConfig(
                mode=EvaluationMode.STATIC,
                case_ids=("case-001",),
                repetitions=2,
            )
        )
    )

    assert [case.repetition_index for case in report.cases] == [0, 1]
    assert len({case.run_id for case in report.cases}) == 2


def test_seeded_case_order_and_run_ids_are_reproducible() -> None:
    config = EvaluationConfig(
        mode=EvaluationMode.STATIC,
        repetitions=2,
        seed=1776,
        randomize_order=True,
    )
    runner = _runner()

    first = asyncio.run(runner.run(config))
    second = asyncio.run(runner.run(config))

    assert [case.case_id for case in first.cases] == [case.case_id for case in second.cases]
    assert [case.run_id for case in first.cases] == [case.run_id for case in second.cases]
    assert [case.repetition_index for case in first.cases] == [
        case.repetition_index for case in second.cases
    ]


def test_pre_cancelled_run_records_interrupted_cases_without_execution() -> None:
    cancellation = asyncio.Event()
    cancellation.set()

    report = asyncio.run(
        _runner().run(
            EvaluationConfig(
                mode=EvaluationMode.SIMULATED,
                case_ids=("case-001",),
            ),
            cancellation=cancellation,
        )
    )

    assert [case.status for case in report.cases] == [CaseStatus.INTERRUPTED] * 2
    assert all(case.verification_executions == 0 for case in report.cases)
    assert report.metrics.task_success_rate.value is None


def test_real_mode_without_private_data_reports_unsupported_without_running_docker() -> None:
    report = asyncio.run(
        _runner().run(
            EvaluationConfig(
                mode=EvaluationMode.REAL_DOCKER,
                case_ids=("case-001",),
            )
        )
    )

    assert report.preflight[0].failure_code == "private_artifacts_not_configured"
    assert all(case.status is CaseStatus.UNSUPPORTED for case in report.cases)
    assert all(case.real_backend_used is False for case in report.cases)


def test_live_model_mode_is_explicitly_not_run_and_makes_no_request() -> None:
    def forbidden_factory(*_args: object) -> object:
        pytest.fail("provider factory must not be called without authorization")

    repository = Path(__file__).resolve().parents[2]
    suite_root = repository / "benchmarks" / "suites" / "python-maintenance-v1"
    suite = load_manifest(suite_root / "manifest.json", benchmark_root=suite_root / "fixtures")
    runner = EvaluationRunner(
        suite,
        repo_revision="test-revision",
        live_session_factory=forbidden_factory,  # type: ignore[arg-type]
    )
    report = asyncio.run(
        runner.run(EvaluationConfig(mode=EvaluationMode.LIVE_MODEL, case_ids=("case-001",)))
    )

    assert len(report.cases) == 1
    assert report.cases[0].status is CaseStatus.LIVE_MODEL_NOT_RUN
    assert report.cases[0].task_oracle_passed is None
    assert report.cases[0].real_backend_used is False
    assert report.cases[0].live_attempt_status is LiveAttemptStatus.NOT_RUN
    assert report.metadata.provider == "openai"
    assert report.metrics.task_success_rate.denominator == 0
    assert report.schema_version == 3


def test_live_report_provider_label_uses_selected_provider_without_constructing_it() -> None:
    report = asyncio.run(
        _runner().run(
            EvaluationConfig(
                mode=EvaluationMode.LIVE_MODEL,
                case_ids=("case-001",),
                live_provider_id="gemini",
                live_model_id="gemini-3.5-flash-lite",
            )
        )
    )

    assert report.metadata.provider == "gemini"
    assert report.metadata.model == "gemini-3.5-flash-lite"
    assert report.cases[0].status is CaseStatus.LIVE_MODEL_NOT_RUN
    assert report.cases[0].provider == "gemini"
    assert report.cases[0].model == "gemini-3.5-flash-lite"


def test_complete_failed_oracle_checks_are_verification_failures() -> None:
    image = "sha256:" + "d" * 64
    workspace = "a" * 64
    checks = tuple(
        SafeCheckEvidence(
            command="pytest",
            status=status,
            exit_code=1 if status == "command_failed" else 0,
            real_container=True,
            isolation_inspected=True,
            cleanup="removed",
            duration_seconds=0.01,
            image_digest=image,
            candidate_sha256="b" * 64,
            workspace_sha256=workspace,
            container_created=True,
            execution_started=True,
        )
        for status in ("command_failed", "passed")
    )
    score = OracleScore(False, True, checks, True, True)

    assert _oracle_failure_category(score, image) == "verification"


def test_incomplete_oracle_evidence_remains_infrastructure_failure() -> None:
    image = "sha256:" + "d" * 64
    check = SafeCheckEvidence(
        command="pytest",
        status="command_failed",
        exit_code=None,
        real_container=True,
        isolation_inspected=True,
        cleanup="failed",
        duration_seconds=0.01,
        image_digest=image,
        candidate_sha256="b" * 64,
        workspace_sha256="a" * 64,
        container_created=True,
        execution_started=True,
    )
    score = OracleScore(False, False, (check, check), True, True)

    assert _oracle_failure_category(score, image) == "infrastructure"


def test_public_failure_is_reported_only_with_complete_fixed_command_evidence() -> None:
    image = "sha256:" + "d" * 64
    workspace = "a" * 64

    def check(
        command: VerificationCommand, status: ExecutionStatus, digest: str
    ) -> SimpleNamespace:
        return SimpleNamespace(
            command=command,
            status=status,
            cleanup=CleanupStatus.REMOVED,
            output_truncated=False,
            container_created=True,
            execution_started=True,
            timeout_phase=None,
            exit_code=0 if status is ExecutionStatus.PASSED else 1,
            workspace_sha256=workspace,
            real_container=True,
            isolation_inspected=True,
            image_digest=digest,
        )

    def result(public_status: ExecutionStatus, digest: str = image) -> SimpleNamespace:
        checks = (
            check(VerificationCommand.PYTHON_SYNTAX, ExecutionStatus.PASSED, digest),
            check(VerificationCommand.PYTEST, public_status, digest),
        )
        return SimpleNamespace(attempts=(SimpleNamespace(check_records=checks),))

    assert _safe_public_pass(result(ExecutionStatus.PASSED), image) is True
    assert _safe_public_pass(result(ExecutionStatus.COMMAND_FAILED), image) is False
    assert (
        _safe_public_pass(result(ExecutionStatus.COMMAND_FAILED, "sha256:" + "e" * 64), image)
        is None
    )


def test_offline_simulation_without_external_private_data_is_not_run() -> None:
    report = asyncio.run(
        _runner().run(
            EvaluationConfig(
                mode=EvaluationMode.SIMULATED,
                case_ids=("case-001",),
            )
        )
    )

    assert len(report.cases) == 2
    assert all(case.status is CaseStatus.UNSUPPORTED for case in report.cases)
    assert all(case.failure_code == "private_artifacts_not_configured" for case in report.cases)
    assert all(case.oracle_evaluated is False for case in report.cases)
    assert all(case.real_backend_used is False for case in report.cases)
    assert report.metrics.task_success_rate.value is None
