"""Deterministic aggregate metrics with explicit populations and denominators."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from statistics import median

from repopilot.evaluation.models import (
    CaseStatus,
    EvaluationCaseResult,
    EvaluationMetrics,
    EvaluationMode,
    LiveAttemptStatus,
    MetricValue,
)

_ATTEMPTED = frozenset({CaseStatus.COMPLETED, CaseStatus.FAILED, CaseStatus.INTERRUPTED})


def aggregate_metrics(cases: Sequence[EvaluationCaseResult]) -> EvaluationMetrics:
    """Compute benchmark rates from valid attempted records, leaving empty rates unknown."""
    attempted = tuple(case for case in cases if case.status in _ATTEMPTED)
    task_scored = tuple(
        case
        for case in attempted
        if case.mode is EvaluationMode.REAL_DOCKER
        and case.baseline_kind == "scripted_agent"
        and case.real_backend_used
        and case.oracle_evaluated
        and case.task_oracle_passed is not None
    )
    successful = tuple(
        case
        for case in task_scored
        if case.task_oracle_passed is True and case.regression_oracle_passed is not False
    )
    public_scored = tuple(
        case
        for case in attempted
        if case.mode is EvaluationMode.REAL_DOCKER
        and case.real_backend_used
        and case.public_checks_passed is not None
    )
    public_passes = sum(case.public_checks_passed is True for case in public_scored)
    repair_eligible = tuple(case for case in task_scored if case.repair_recovery_eligible)
    recovered = sum(
        case.task_oracle_passed is True and case.regression_oracle_passed is not False
        for case in repair_eligible
    )
    proposals = sum(case.proposals_submitted for case in attempted)
    staged = sum(case.staged_candidates for case in attempted)
    regression = tuple(
        case
        for case in attempted
        if case.mode is EvaluationMode.REAL_DOCKER
        and case.real_backend_used
        and case.oracle_evaluated
        and case.regression_applicable
        and case.regression_oracle_passed is not None
    )
    regression_failures = sum(case.regression_oracle_passed is False for case in regression)
    populations: list[tuple[str, MetricValue]] = []
    for name in ("no_agent", "scripted_agent", "live_model"):
        rows = tuple(
            case
            for case in attempted
            if case.baseline_kind == name
            and case.mode in (EvaluationMode.REAL_DOCKER, EvaluationMode.LIVE_MODEL)
            and case.real_backend_used
            and case.oracle_evaluated
            and case.task_oracle_passed is not None
        )
        population_success = sum(_population_success(case, name) for case in rows)
        populations.append((name, _rate(population_success, len(rows))))
    known_usage = tuple(
        case.token_input + case.token_output
        for case in attempted
        if case.token_input is not None and case.token_output is not None
    )
    status_counts = Counter(case.status.value for case in cases)
    return EvaluationMetrics(
        task_success_rate=_rate(len(successful), len(task_scored)),
        public_verification_pass_rate=_rate(public_passes, len(public_scored)),
        repair_recovery_rate=_rate(recovered, len(repair_eligible)),
        patch_staging_rate=_rate(staged, proposals),
        regression_rate=_rate(regression_failures, len(regression)),
        median_wall_time_seconds=(
            float(median(case.wall_time_seconds for case in attempted)) if attempted else None
        ),
        median_provider_tokens=float(median(known_usage)) if known_usage else None,
        attempted_cases=len(attempted),
        case_status_counts=tuple(sorted(status_counts.items())),
        population_task_success_rates=tuple(populations),
    )


def _population_success(case: EvaluationCaseResult, population: str) -> bool:
    if population != "live_model":
        return case.task_oracle_passed is True and case.regression_oracle_passed is not False
    return (
        case.status is CaseStatus.COMPLETED
        and case.live_attempt_status is LiveAttemptStatus.COMPLETED
        and case.failure_code is None
        and case.failure_category is None
        and case.all_required_checks_passed is True
        and case.oracle_evaluated
        and case.regression_applicable
        and case.task_oracle_passed is True
        and case.regression_oracle_passed is True
    )


def _rate(numerator: int, denominator: int) -> MetricValue:
    return MetricValue(
        numerator=numerator,
        denominator=denominator,
        value=None if denominator == 0 else numerator / denominator,
    )
