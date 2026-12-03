"""Metric denominators and safe report serialization contracts."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from repopilot.evaluation.metrics import aggregate_metrics
from repopilot.evaluation.models import (
    CaseStatus,
    EvaluationCaseResult,
    EvaluationMode,
    EvaluationReport,
    LiveAttemptStatus,
    ReproducibilityMetadata,
)
from repopilot.evaluation.reporting import parse_report, report_json

pytestmark = pytest.mark.unit


def _case(
    case_id: str,
    *,
    status: CaseStatus = CaseStatus.COMPLETED,
    task: bool | None = True,
    regression: bool | None = True,
    public: bool | None = True,
    eligible: bool = False,
    proposals: int = 1,
    staged: int = 1,
    wall: float = 4.0,
    usage: tuple[int | None, int | None] = (10, 5),
    mode: EvaluationMode = EvaluationMode.REAL_DOCKER,
) -> EvaluationCaseResult:
    return EvaluationCaseResult(
        case_id=case_id,
        run_id=f"run-{case_id}",
        repetition_index=0,
        mode=mode,
        baseline_kind="scripted_agent",
        status=status,
        provider="scripted",
        model="benchmark-v1",
        candidate_count=staged,
        repair_attempts=int(eligible),
        proposals_submitted=proposals,
        staged_candidates=staged,
        verification_executions=4,
        fixture_sha256="b" * 64,
        final_candidate_sha256="a" * 64,
        public_checks_passed=public,
        task_oracle_passed=task,
        regression_oracle_passed=regression,
        regression_applicable=regression is not None,
        repair_recovery_eligible=eligible,
        real_backend_used=mode is EvaluationMode.REAL_DOCKER,
        all_required_checks_passed=public is True,
        source_unchanged=True,
        wall_time_seconds=wall,
        staging_outcome="staged" if staged else "not_staged",
        resource_limits={"timeout_seconds": 60},
        token_input=usage[0],
        token_output=usage[1],
        oracle_evaluated=task is not None,
    )


def test_metrics_use_independent_scores_and_exact_denominators() -> None:
    cases = (
        _case("case-001", eligible=True),
        _case("case-002", task=False, regression=True, public=False, eligible=True, wall=8.0),
        _case(
            "case-003",
            task=None,
            regression=None,
            public=False,
            eligible=False,
            usage=(None, 8),
            mode=EvaluationMode.SIMULATED,
        ),
        _case("case-004", status=CaseStatus.SKIPPED, task=None, regression=None, public=None),
    )

    metrics = aggregate_metrics(cases)

    assert metrics.task_success_rate.numerator == 1
    assert metrics.task_success_rate.denominator == 2
    assert metrics.public_verification_pass_rate.numerator == 1
    assert metrics.public_verification_pass_rate.denominator == 2
    assert metrics.repair_recovery_rate.numerator == 1
    assert metrics.repair_recovery_rate.denominator == 2
    assert metrics.patch_staging_rate.numerator == 3
    assert metrics.patch_staging_rate.denominator == 3
    assert metrics.regression_rate.numerator == 0
    assert metrics.regression_rate.denominator == 2
    assert metrics.median_wall_time_seconds == 4.0
    assert metrics.median_provider_tokens == 15.0
    assert metrics.attempted_cases == 3


def test_metrics_keep_empty_populations_unknown_and_simulated_not_successful() -> None:
    simulated = _case(
        "case-001",
        mode=EvaluationMode.SIMULATED,
        task=None,
        regression=None,
        public=None,
        eligible=False,
    )
    metrics = aggregate_metrics((simulated,))
    empty = aggregate_metrics(())

    assert metrics.task_success_rate.numerator == 0
    assert metrics.task_success_rate.denominator == 0
    assert metrics.task_success_rate.value is None
    assert metrics.median_wall_time_seconds == 4.0
    assert empty.task_success_rate.value is None
    assert empty.patch_staging_rate.value is None
    assert empty.median_wall_time_seconds is None


def test_simulated_rows_cannot_enter_real_verification_denominators() -> None:
    fabricated = _case(
        "case-001",
        mode=EvaluationMode.SIMULATED,
        task=True,
        regression=True,
        public=True,
        eligible=True,
    )

    metrics = aggregate_metrics((fabricated,))

    assert metrics.task_success_rate.denominator == 0
    assert metrics.task_success_rate.value is None
    assert metrics.public_verification_pass_rate.denominator == 0
    assert metrics.public_verification_pass_rate.value is None
    assert metrics.repair_recovery_rate.denominator == 0
    assert metrics.regression_rate.denominator == 0


def test_live_model_metrics_are_separate_from_baseline_and_scripted_populations() -> None:
    no_agent = _case("base", task=False).model_copy(
        update={"baseline_kind": "no_agent", "provider": "none", "model": "none"}
    )
    scripted = _case("scripted", task=True)
    live = _case("live", task=True, mode=EvaluationMode.LIVE_MODEL).model_copy(
        update={
            "baseline_kind": "live_model",
            "live_attempt_status": LiveAttemptStatus.COMPLETED,
            "provider": "openai",
            "model": "exact-live-model",
            "real_backend_used": True,
        }
    )

    metrics = aggregate_metrics((no_agent, scripted, live))
    populations = dict(metrics.population_task_success_rates)

    assert populations["no_agent"].numerator == 0
    assert populations["no_agent"].denominator == 1
    assert populations["scripted_agent"].numerator == 1
    assert populations["scripted_agent"].denominator == 1
    assert populations["live_model"].numerator == 1
    assert populations["live_model"].denominator == 1
    assert metrics.task_success_rate.denominator == 1


@pytest.mark.parametrize(
    ("case_status", "attempt_status", "all_required", "failure_category"),
    [
        (CaseStatus.COMPLETED, LiveAttemptStatus.BUDGET_EXHAUSTED, True, "budget"),
        (CaseStatus.FAILED, LiveAttemptStatus.FAILED, True, "verification"),
        (CaseStatus.INTERRUPTED, LiveAttemptStatus.CANCELLED, True, "cancelled"),
        (CaseStatus.COMPLETED, LiveAttemptStatus.STARTED, True, None),
        (CaseStatus.COMPLETED, LiveAttemptStatus.COMPLETED, False, None),
        (CaseStatus.FAILED, LiveAttemptStatus.FAILED, True, "blocked"),
    ],
    ids=["budget-exhausted", "failed", "cancelled", "incomplete", "checks-incomplete", "blocked"],
)
def test_live_population_does_not_count_ineligible_outcomes_as_success(
    case_status: CaseStatus,
    attempt_status: LiveAttemptStatus,
    all_required: bool,
    failure_category: str | None,
) -> None:
    live = _case("live-ineligible", task=True, regression=True, mode=EvaluationMode.LIVE_MODEL)
    live = live.model_copy(
        update={
            "status": case_status,
            "baseline_kind": "live_model",
            "live_attempt_status": attempt_status,
            "provider": "openai",
            "model": "exact-live-model",
            "real_backend_used": True,
            "all_required_checks_passed": all_required,
            "failure_category": failure_category,
        }
    )

    metrics = aggregate_metrics((live,))
    live_rate = dict(metrics.population_task_success_rates)["live_model"]

    assert live_rate.numerator == 0
    assert live_rate.denominator == 1


def test_live_population_requires_successful_task_and_regression_oracles() -> None:
    task_pass_without_regression = _case(
        "live-no-regression", task=True, regression=None, mode=EvaluationMode.LIVE_MODEL
    ).model_copy(
        update={
            "baseline_kind": "live_model",
            "live_attempt_status": LiveAttemptStatus.COMPLETED,
            "provider": "openai",
            "model": "exact-live-model",
            "real_backend_used": True,
            "all_required_checks_passed": True,
            "regression_applicable": False,
            "oracle_evaluated": True,
        }
    )

    metrics = aggregate_metrics((task_pass_without_regression,))
    live_rate = dict(metrics.population_task_success_rates)["live_model"]

    assert live_rate.numerator == 0
    assert live_rate.denominator == 1


def test_regression_failures_stay_in_the_applicable_denominator() -> None:
    failed_regression = _case("case-001", task=False, regression=False)

    metrics = aggregate_metrics((failed_regression,))

    assert failed_regression.regression_applicable is True
    assert metrics.regression_rate.numerator == 1
    assert metrics.regression_rate.denominator == 1
    assert metrics.regression_rate.value == 1.0


def test_report_json_round_trips_with_reproducibility_metadata() -> None:
    metadata = ReproducibilityMetadata(
        suite_id="python-maintenance",
        suite_version="1.0.0",
        manifest_sha256="b" * 64,
        repo_revision="abc123",
        python_version="3.12.1",
        evaluator_version="0.1.0",
        execution_mode=EvaluationMode.SIMULATED,
        provider="scripted",
        model="benchmark-v1",
        sandbox_image_digest=None,
        seed=13,
        repetition_index=0,
        budget_configuration={"max_repair_attempts": 1},
        started_at_utc=datetime.now(UTC),
    )
    report = EvaluationReport(
        schema_version=1,
        report_id="report-001",
        metadata=metadata,
        cases=(_case("case-001", task=None, regression=None, mode=EvaluationMode.SIMULATED),),
        metrics=aggregate_metrics(
            (_case("case-001", task=None, regression=None, mode=EvaluationMode.SIMULATED),)
        ),
    )

    encoded = report_json(report)
    decoded = parse_report(encoded)

    assert report_json(decoded) == encoded
    assert "oracle_sha256" not in encoded
    assert "stdout" not in encoded
    assert "oracle_failure_output" not in encoded
