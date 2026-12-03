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
from repopilot.application.repair_loop import RepairOutcome
from repopilot.evaluation.manifest import load_manifest
from repopilot.evaluation.metrics import aggregate_metrics
from repopilot.evaluation.models import (
    ArtifactReference,
    CaseStatus,
    EvaluationMode,
    OracleReference,
    PrivateCaseArtifacts,
)
from repopilot.evaluation.oracle import CandidateSnapshot, OracleScore, score_candidate_with_docker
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
    ExecutionTimeoutPhase,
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


def _run_final_oracle_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    scenario: str,
    *,
    live: bool = True,
) -> tuple[object, FakeClock, list[float | None], RunDeadline | None, object, list[str]]:
    runner, live_config, case, live_limits = _live_config()
    clock = FakeClock()
    runner._monotonic = clock
    deadline = RunDeadline.after(3, clock=clock) if live else None
    private_root = tmp_path / "private"
    private_root.mkdir()
    artifacts: dict[str, bytes] = {
        "task.py": b"# synthetic task oracle\n",
        "regression.py": b"# synthetic regression oracle\n",
        "reference.py": b"# synthetic reference\n",
        "scripted.py": b"# synthetic scripted candidate\n",
    }
    for path, content in artifacts.items():
        (private_root / path).write_bytes(content)
    oracle_refs = tuple(
        OracleReference(
            role=role,
            path=f"{role}.py",
            sha256=hashlib.sha256(artifacts[f"{role}.py"]).hexdigest(),
        )
        for role in ("task", "regression")
    )
    runner._private_root = private_root
    runner._private_cases = {
        case.id: PrivateCaseArtifacts(
            case_id=case.id,
            oracle_refs=oracle_refs,
            reference_solution=ArtifactReference(
                path="reference.py", sha256=hashlib.sha256(artifacts["reference.py"]).hexdigest()
            ),
            scripted_candidate=ArtifactReference(
                path="scripted.py", sha256=hashlib.sha256(artifacts["scripted.py"]).hexdigest()
            ),
        )
    }
    snapshot = runner._fixture_snapshot(case)
    assert isinstance(snapshot, CandidateSnapshot)
    monkeypatch.setattr(runner_module, "capture_final_candidate", lambda *_args: snapshot)

    repair = SimpleNamespace(
        outcome=RepairOutcome.VERIFIED_CHECKS_PASSED,
        attempts=(),
        real_backend_used=True,
        all_required_checks_passed=True,
        source_unchanged=True,
        candidate_count=1,
        repair_attempts=0,
        patch_proposals_submitted=1,
        verification_executions=2,
        failure_reason=None,
        failure_category=None,
        model_requests=1 if live else 0,
        initial_proposal_status=None,
        input_tokens=None,
        output_tokens=None,
        input_tokens_known_subtotal=None,
        output_tokens_known_subtotal=None,
        usage_reports=0,
        missing_usage_reports=0,
        input_missing_reports=0,
        output_missing_reports=0,
        provider_failure_stage=None,
    )

    class FakeRepairLoop:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def run(self, *_args: object, **_kwargs: object) -> SimpleNamespace:
            if scenario == "before_final_scoring":
                assert deadline is not None
                clock.value = deadline.expires_at
            return repair

    monkeypatch.setattr(runner_module, "RepairLoopOrchestrator", FakeRepairLoop)

    class FakeLiveSession:
        real_provider_request = True
        resolved_model_id = "test-model"

        async def __aenter__(self) -> FakeLiveSession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    if live:
        runner._live_session_factory = lambda *_args: FakeLiveSession()  # type: ignore[assignment]
        config = live_config
        monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
        monkeypatch.setattr(runner_module, "claim_live_authorization_once", lambda *_args: None)

        async def ready(*_args: object) -> None:
            return None

        runner._docker_readiness = ready  # type: ignore[method-assign]
    else:
        config = EvaluationConfig(
            mode=EvaluationMode.REAL_DOCKER,
            case_ids=(case.id,),
            image=live_config.image,
            docker_context="rootless",
        )

    timeouts: list[float | None] = []
    score_calls: list[str] = []

    class FakeOracleRunner:
        is_trusted_real_backend = True
        image_digest = live_config.image.split("@", maxsplit=1)[1]  # type: ignore[union-attr]
        calls = 0

        async def run(
            self, request: object, *, timeout_seconds: float | None = None
        ) -> ExecutionResult:
            self.calls += 1
            timeouts.append(timeout_seconds)
            status = ExecutionStatus.PASSED
            exit_code: int | None = 0
            timeout_phase = None
            if deadline is not None and scenario == "task_oracle_timeout" and self.calls == 1:
                clock.value = deadline.expires_at
                status = ExecutionStatus.TIMED_OUT
                exit_code = None
                timeout_phase = ExecutionTimeoutPhase.WORKLOAD_EXECUTION
            elif deadline is not None and scenario == "between_oracles" and self.calls == 1:
                clock.value = deadline.expires_at
            elif (
                deadline is not None and scenario == "regression_oracle_timeout" and self.calls == 2
            ):
                clock.value = deadline.expires_at
                status = ExecutionStatus.TIMED_OUT
                exit_code = None
                timeout_phase = ExecutionTimeoutPhase.WORKLOAD_EXECUTION
            elif deadline is not None:
                clock.value += 0.25
            return ExecutionResult(
                execution_id=f"synthetic-{self.calls}",
                command=request.command,  # type: ignore[attr-defined]
                status=status,
                exit_code=exit_code,
                duration_seconds=0.25,
                cleanup=CleanupStatus.REMOVED,
                real_container=True,
                isolation_inspected=True,
                image_digest=self.image_digest,
                workspace_sha256="c" * 64,
                container_created=True,
                execution_started=True,
                execution_duration_seconds=0.25,
                timeout_phase=timeout_phase,
            )

    monkeypatch.setattr(oracle_module, "_sandbox_runner", lambda *_args: FakeOracleRunner())
    original_score = runner._score

    async def score(*args: object, **kwargs: object) -> OracleScore:
        purpose = str(args[3])
        score_calls.append(purpose)
        if purpose == "preflight-baseline":
            return OracleScore(False, True, (), True, True)
        if purpose == "preflight-reference":
            return OracleScore(True, True, (), True, True)
        result = await original_score(*args, **kwargs)  # type: ignore[arg-type]
        if scenario == "deadline_before_reporting" and purpose == "candidate":
            assert deadline is not None
            clock.value = deadline.expires_at
        return result

    runner._score = score  # type: ignore[method-assign]
    original_estimated_cost = runner_module._estimated_cost

    def estimated_cost(*args: object, **kwargs: object) -> Decimal | None:
        result = original_estimated_cost(*args, **kwargs)  # type: ignore[arg-type]
        if scenario == "during_estimated_cost":
            assert deadline is not None
            clock.value = deadline.expires_at
        return result

    monkeypatch.setattr(runner_module, "_estimated_cost", estimated_cost)

    if live:
        original_scripted = runner._run_scripted

        async def scripted(*args: object, **kwargs: object) -> object:
            result = await original_scripted(*args, **kwargs)  # type: ignore[arg-type]
            if scenario == "before_final_completion_decision":
                assert deadline is not None
                clock.value = deadline.expires_at
            if scenario == "incomplete_final_oracle_evidence":
                return result.model_copy(  # type: ignore[attr-defined]
                    update={"regression_applicable": False, "regression_oracle_passed": None}
                )
            return result

        runner._run_scripted = scripted  # type: ignore[method-assign]
        records = []
        preflight = []
        asyncio.run(
            runner._run_live((case,), config, preflight, records, None, live_limits, deadline)
        )
        assert preflight[0].valid is True
        assert len(records) == 1
        result = records[0]
    else:
        result = asyncio.run(
            runner._run_scripted(
                case,
                config,
                0,
                None,
                None,
                live_authorization=None,
                live_limits=None,
                deadline=None,
            )
        )
    return result, clock, timeouts, deadline, case, score_calls


@pytest.mark.parametrize(
    ("scenario", "expected_oracle_calls", "expected_score_calls"),
    [
        ("before_final_scoring", 0, 0),
        ("task_oracle_timeout", 1, 1),
        ("between_oracles", 1, 1),
        ("regression_oracle_timeout", 2, 1),
        ("deadline_before_reporting", 2, 1),
        ("during_estimated_cost", 2, 1),
        ("before_final_completion_decision", 2, 1),
    ],
    ids=[
        "expired-before-final-scoring",
        "expires-during-task-oracle",
        "expires-between-task-and-regression",
        "expires-during-regression-oracle",
        "expires-before-success-reporting",
        "expires-during-estimated-cost",
        "expires-before-final-completion-decision",
    ],
)
def test_live_runner_never_reports_success_after_final_oracle_deadline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    scenario: str,
    expected_oracle_calls: int,
    expected_score_calls: int,
) -> None:
    result, _clock, timeouts, _deadline, _case, score_calls = _run_final_oracle_case(
        monkeypatch, tmp_path, scenario
    )

    assert result.failure_code == "wall_time_deadline_exceeded"
    assert result.task_oracle_passed is not True
    assert result.all_required_checks_passed is False
    assert result.live_attempt_status.value == "budget_exhausted"
    assert result.failure_category == "budget"
    assert len(timeouts) == expected_oracle_calls
    assert score_calls.count("candidate") == expected_score_calls
    if scenario in ("during_estimated_cost", "before_final_completion_decision"):
        assert result.regression_oracle_passed is True
        assert [check.status for check in result.checks[-2:]] == [
            ExecutionStatus.PASSED.value,
            ExecutionStatus.PASSED.value,
        ]
    metrics = aggregate_metrics((result,))
    live_rate = dict(metrics.population_task_success_rates)["live_model"]
    assert live_rate.numerator == 0


def test_final_oracle_checks_receive_remaining_deadline_and_can_succeed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result, _clock, timeouts, deadline, case, _score_calls = _run_final_oracle_case(
        monkeypatch, tmp_path, "success"
    )

    assert deadline is not None
    assert result.failure_code is None
    assert result.task_oracle_passed is True
    assert result.regression_oracle_passed is True
    assert result.all_required_checks_passed is True
    assert result.live_attempt_status.value == "completed"
    assert timeouts == [3.0, 2.75]
    assert all(value <= case.resource_limits.timeout_seconds for value in timeouts)
    metrics = aggregate_metrics((result,))
    live_rate = dict(metrics.population_task_success_rates)["live_model"]
    assert (live_rate.numerator, live_rate.denominator) == (1, 1)


def test_scripted_docker_scoring_without_live_deadline_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result, _clock, timeouts, deadline, _case, _score_calls = _run_final_oracle_case(
        monkeypatch, tmp_path, "success", live=False
    )

    assert deadline is None
    assert result.failure_code is None
    assert result.task_oracle_passed is True
    assert result.regression_oracle_passed is True
    assert result.all_required_checks_passed is True
    assert result.live_attempt_status is None
    assert timeouts == [None, None]


def test_live_runner_rejects_completed_result_with_incomplete_oracle_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result, _clock, _timeouts, _deadline, _case, _score_calls = _run_final_oracle_case(
        monkeypatch, tmp_path, "incomplete_final_oracle_evidence"
    )

    assert result.live_attempt_status.value == "failed"
    assert result.failure_code == "verification_not_complete"
    assert result.task_oracle_passed is False
    assert result.all_required_checks_passed is False
    metrics = aggregate_metrics((result,))
    live_rate = dict(metrics.population_task_success_rates)["live_model"]
    assert live_rate.numerator == 0
