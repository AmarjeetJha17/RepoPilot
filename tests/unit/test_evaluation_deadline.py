"""Controlled-clock coverage for the live evaluation's shared wall-time allowance."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

import repopilot.evaluation.oracle as oracle_module
import repopilot.evaluation.runner as runner_module
from repopilot.agent.budget import (
    BudgetConfig,
    BudgetExceededError,
    BudgetReasonCode,
    RuntimeBudget,
)
from repopilot.agent.deadline import RunDeadline
from repopilot.application.live_evaluation import (
    LiveDisclosureGrant,
    LiveEvaluationAuthorization,
    LiveEvaluationPreflight,
    LivePricingConfiguration,
)
from repopilot.evaluation.manifest import load_manifest
from repopilot.evaluation.models import (
    ArtifactReference,
    CaseStatus,
    EvaluationMode,
    OracleReference,
    PrivateCaseArtifacts,
)
from repopilot.evaluation.oracle import OracleScore, score_candidate_with_docker
from repopilot.evaluation.runner import (
    EvaluationConfig,
    EvaluationRunner,
    _oracle_failure_category,
    _oracle_failure_code,
)
from repopilot.sandbox.execution import (
    CleanupStatus,
    ExecutionResult,
    ExecutionStatus,
    VerificationCommand,
)

pytestmark = pytest.mark.unit


class FakeClock:
    def __init__(self) -> None:
        self.value = 100.0

    def __call__(self) -> float:
        return self.value


def _live_config() -> tuple[EvaluationRunner, EvaluationConfig, object, LiveEvaluationPreflight]:
    repository = Path(__file__).resolve().parents[2]
    suite_root = repository / "benchmarks" / "suites" / "python-maintenance-v1"
    suite = load_manifest(suite_root / "manifest.json", benchmark_root=suite_root / "fixtures")
    case = suite.manifest.cases[0]
    now = datetime.now(UTC)
    run_id = uuid4()
    authorization = LiveEvaluationAuthorization(
        schema_version=1,
        authorization_id="deadline-test",
        run_id=run_id,
        provider_id="openai",
        model_id="test-model",
        suite_id=suite.manifest.suite_id,
        suite_version=suite.manifest.suite_version,
        manifest_sha256=suite.manifest_sha256,
        case_ids=(case.id,),
        disclosure=LiveDisclosureGrant(
            allow_public_task=True,
            allow_candidate_source=True,
            allow_patch_content=True,
            allow_public_verification_feedback=True,
            source_paths=case.allowed_modification_paths,
        ),
        approved_image_digest="sha256:" + "a" * 64,
        max_cases=1,
        max_repetitions=1,
        max_model_requests=2,
        max_input_tokens=100,
        max_output_tokens=100,
        max_repair_attempts=1,
        max_wall_seconds=3,
        max_estimated_spend_usd=Decimal("0.02"),
        max_concurrency=1,
        expires_at=now + timedelta(minutes=2),
    )
    pricing = LivePricingConfiguration(
        schema_version=1,
        version="test",
        provider_id="openai",
        model_id="test-model",
        currency="USD",
        input_usd_per_million_tokens=Decimal("0"),
        output_usd_per_million_tokens=Decimal("0"),
        effective_at=now - timedelta(seconds=1),
        expires_at=now + timedelta(minutes=2),
    )
    config = EvaluationConfig(
        mode=EvaluationMode.LIVE_MODEL,
        case_ids=(case.id,),
        image="example/verifier@sha256:" + "a" * 64,
        live_authorization=authorization,
        live_pricing=pricing,
        live_confirmed_run_id=str(run_id),
        live_model_id="test-model",
        live_provider_id="openai",
        live_execute=True,
    )
    preflight = LiveEvaluationPreflight(
        run_id=run_id,
        case_count=1,
        max_model_requests=2,
        max_concurrency=1,
        pricing_version="test",
        worst_case_estimated_cost_usd=Decimal("0"),
    )
    return EvaluationRunner(suite, repo_revision="test"), config, case, preflight


def test_runtime_budget_uses_absolute_deadline_for_provider_work() -> None:
    clock = FakeClock()
    budget = RuntimeBudget(BudgetConfig(max_run_seconds=20, deadline_at=clock() + 2), clock=clock)

    assert budget.begin_model_request(10) == 2
    clock.value += 2
    with pytest.raises(BudgetExceededError) as error:
        budget.begin_model_request(10)
    assert error.value.reason_code is BudgetReasonCode.WALL_TIME_DEADLINE_EXCEEDED


def test_preflight_deadline_consumption_stops_before_reference_or_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, config, case, live_limits = _live_config()
    clock = FakeClock()
    runner._monotonic = clock
    deadline = RunDeadline.after(3, clock=clock)
    runner._private_root = Path("/private-test-root")
    runner._private_cases = {
        case.id: SimpleNamespace(
            reference_solution=SimpleNamespace(path="reference.py", sha256="0" * 64)
        )
    }
    snapshot = runner._fixture_snapshot(case)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    monkeypatch.setattr(runner, "_has_private_artifacts", lambda _cases: True)
    monkeypatch.setattr(runner, "_docker_readiness", lambda *_args: _ready())
    monkeypatch.setattr(runner, "_fixture_snapshot", lambda _case: snapshot)
    monkeypatch.setattr(runner_module, "verify_artifact", lambda *_args: b"reference")
    score_calls = 0

    async def score(*_args: object) -> OracleScore:
        nonlocal score_calls
        score_calls += 1
        clock.value = deadline.expires_at
        return OracleScore(False, False, (), False, True, "wall_time_deadline_exceeded")

    async def _ready() -> None:
        return None

    def unexpected_claim(*_args: object, **_kwargs: object) -> None:
        pytest.fail("authorization must not be claimed after preflight exhausts deadline")

    def unexpected_provider(*_args: object, **_kwargs: object) -> object:
        pytest.fail("provider construction must not be reached")

    monkeypatch.setattr(runner, "_score", score)
    monkeypatch.setattr(runner_module, "claim_live_authorization_once", unexpected_claim)
    runner._live_session_factory = unexpected_provider  # type: ignore[assignment]
    records = []
    preflight = []

    asyncio.run(runner._run_live((case,), config, preflight, records, None, live_limits, deadline))

    assert score_calls == 1
    assert records[0].failure_code == "wall_time_deadline_exceeded"
    assert records[0].status is CaseStatus.LIVE_MODEL_NOT_RUN
    assert preflight[0].failure_code == "wall_time_deadline_exceeded"


def test_expiry_between_baseline_and_reference_checks_prevents_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, config, case, live_limits = _live_config()
    clock = FakeClock()
    runner._monotonic = clock
    deadline = RunDeadline.after(3, clock=clock)
    runner._private_root = Path("/private-test-root")
    runner._private_cases = {
        case.id: SimpleNamespace(
            reference_solution=SimpleNamespace(path="reference.py", sha256="0" * 64)
        )
    }
    snapshot = runner._fixture_snapshot(case)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    monkeypatch.setattr(runner, "_has_private_artifacts", lambda _cases: True)
    monkeypatch.setattr(runner, "_docker_readiness", lambda *_args: _ready())
    monkeypatch.setattr(runner, "_fixture_snapshot", lambda _case: snapshot)
    monkeypatch.setattr(runner_module, "verify_artifact", lambda *_args: b"reference")
    score_calls = 0

    async def _ready() -> None:
        return None

    async def score(*_args: object) -> OracleScore:
        nonlocal score_calls
        score_calls += 1
        if score_calls == 2:
            clock.value = deadline.expires_at
        return OracleScore(
            score_calls == 2,
            True,
            (),
            True,
            True,
        )

    def unexpected_claim(*_args: object, **_kwargs: object) -> None:
        pytest.fail("authorization must not be claimed after preflight expires")

    monkeypatch.setattr(runner, "_score", score)
    monkeypatch.setattr(runner_module, "claim_live_authorization_once", unexpected_claim)
    records = []
    preflight = []

    asyncio.run(runner._run_live((case,), config, preflight, records, None, live_limits, deadline))

    assert score_calls == 2
    assert records[0].failure_code == "wall_time_deadline_exceeded"
    assert records[0].status is CaseStatus.LIVE_MODEL_NOT_RUN


def test_provider_workflow_is_not_entered_when_claim_persistence_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, config, case, live_limits = _live_config()
    clock = FakeClock()
    runner._monotonic = clock
    deadline = RunDeadline.after(3, clock=clock)
    runner._private_root = Path("/private-test-root")
    runner._private_cases = {
        case.id: SimpleNamespace(
            reference_solution=SimpleNamespace(path="reference.py", sha256="0" * 64)
        )
    }
    snapshot = runner._fixture_snapshot(case)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    monkeypatch.setattr(runner, "_has_private_artifacts", lambda _cases: True)
    monkeypatch.setattr(runner, "_docker_readiness", lambda *_args: _ready())
    monkeypatch.setattr(runner, "_fixture_snapshot", lambda _case: snapshot)
    monkeypatch.setattr(runner_module, "verify_artifact", lambda *_args: b"reference")

    async def _ready() -> None:
        return None

    async def score(*args: object) -> OracleScore:
        is_reference = args[3] == "preflight-reference"
        return OracleScore(is_reference, True, (), True, True)

    def failed_claim(*_args: object, **_kwargs: object) -> None:
        raise OSError("injected directory fsync failure")

    async def unexpected_scripted(*_args: object, **_kwargs: object) -> object:
        pytest.fail("provider construction must follow a successful durable claim")

    monkeypatch.setattr(runner, "_score", score)
    monkeypatch.setattr(runner_module, "claim_live_authorization_once", failed_claim)
    monkeypatch.setattr(runner, "_run_scripted", unexpected_scripted)
    records = []
    preflight = []

    asyncio.run(runner._run_live((case,), config, preflight, records, None, live_limits, deadline))

    assert records[0].failure_code == "live_authorization_claim_failed"
    assert records[0].provider_request_count == 0


def test_final_oracle_scoring_refuses_to_start_after_deadline() -> None:
    clock = FakeClock()
    deadline = RunDeadline.after(1, clock=clock)
    clock.value += 1

    score = asyncio.run(
        score_candidate_with_docker(
            snapshot=None,  # type: ignore[arg-type]
            case=None,  # type: ignore[arg-type]
            private_artifacts=None,  # type: ignore[arg-type]
            private_root=Path("/unavailable"),
            benchmark_root=Path("/unavailable"),
            image="unused",
            docker_context="rootless",
            run_id=uuid4(),
            deadline_at=deadline.expires_at,
            monotonic=clock,
        )
    )

    assert score.failure_code == "wall_time_deadline_exceeded"
    assert score.task_passed is False
    assert score.regression_passed is False
    assert _oracle_failure_category(score, "sha256:" + "d" * 64) == "budget"
    assert _oracle_failure_code(score, "sha256:" + "d" * 64) == "wall_time_deadline_exceeded"


def test_oracle_deadline_between_checks_stops_before_second_private_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = Path(__file__).resolve().parents[2]
    suite_root = repository / "benchmarks" / "suites" / "python-maintenance-v1"
    suite = load_manifest(suite_root / "manifest.json", benchmark_root=suite_root / "fixtures")
    case = suite.manifest.cases[0]
    snapshot = EvaluationRunner(suite, repo_revision="test")._fixture_snapshot(case)
    private_root = tmp_path / "private"
    private_root.mkdir()
    refs = []
    for role in ("task", "regression"):
        relative = f"{role}.py"
        content = b"# synthetic test-only oracle fixture\n"
        (private_root / relative).write_bytes(content)
        refs.append(
            OracleReference(
                role=role,
                path=relative,
                sha256=hashlib.sha256(content).hexdigest(),
            )
        )
    reference = ArtifactReference(path="reference.py", sha256="0" * 64)
    artifacts = PrivateCaseArtifacts(
        case_id=case.id,
        oracle_refs=tuple(refs),
        reference_solution=reference,
        scripted_candidate=reference,
    )
    clock = FakeClock()
    deadline = RunDeadline.after(1, clock=clock)
    image_digest = "sha256:" + "b" * 64
    invocations = 0

    class FakeRunner:
        is_trusted_real_backend = True

        def __init__(self) -> None:
            self.image_digest = image_digest

        async def run(
            self, request: object, *, timeout_seconds: float | None = None
        ) -> ExecutionResult:
            nonlocal invocations
            invocations += 1
            clock.value = deadline.expires_at
            return ExecutionResult(
                execution_id="synthetic",
                command=VerificationCommand.PYTEST,
                status=ExecutionStatus.PASSED,
                exit_code=0,
                duration_seconds=0.1,
                cleanup=CleanupStatus.REMOVED,
                real_container=True,
                isolation_inspected=True,
                image_digest=image_digest,
                workspace_sha256="c" * 64,
                container_created=True,
                execution_started=True,
                execution_duration_seconds=0.1,
            )

    monkeypatch.setattr(oracle_module, "_sandbox_runner", lambda *_args: FakeRunner())
    score = asyncio.run(
        score_candidate_with_docker(
            snapshot=snapshot,
            case=case,
            private_artifacts=artifacts,
            private_root=private_root,
            benchmark_root=suite_root / "fixtures",
            image=f"example/verifier@{image_digest}",
            docker_context="rootless",
            run_id=uuid4(),
            temp_root=tmp_path,
            deadline_at=deadline.expires_at,
            monotonic=clock,
        )
    )

    assert invocations == 1
    assert score.failure_code == "wall_time_deadline_exceeded"
    assert score.task_passed is False
    assert score.regression_passed is False
