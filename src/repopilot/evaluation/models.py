"""Strict public and evaluator-only contracts for versioned benchmark suites."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SHA256 = r"^[0-9a-f]{64}$"
_CATEGORIES = (
    "arithmetic",
    "empty_input",
    "boundary",
    "string_normalization",
    "off_by_one",
    "dictionary_aggregation",
    "sorting",
    "exception_handling",
    "cross_function",
    "stateful_processing",
)


def _relative_path(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.startswith(("/", "\\"))
        or "\\" in value
        or ":" in value
        or "\x00" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise ValueError("path must be normalized and relative")
    return value


def _paths_overlap(left: str, right: str) -> bool:
    return left == right or left.startswith(right + "/") or right.startswith(left + "/")


class ResourceLimits(BaseModel):
    """Manifest ceilings validated against the sandbox's trusted hard bounds."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    timeout_seconds: int = Field(ge=1, le=600)
    memory_bytes: int = Field(ge=16_777_216, le=4_294_967_296)
    cpu_count: int = Field(ge=1, le=4)
    pids: int = Field(ge=16, le=512)
    tmpfs_bytes: int = Field(ge=1_048_576, le=536_870_912)
    output_bytes: int = Field(ge=1_024, le=262_144)


class ArtifactReference(BaseModel):
    """Root-relative private artifact identity; never included in the agent task view."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    path: str = Field(min_length=1, max_length=512)
    sha256: str = Field(min_length=64, max_length=64)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        return _relative_path(value)

    @field_validator("sha256")
    @classmethod
    def validate_digest(cls, value: str) -> str:
        if re.fullmatch(_SHA256, value) is None:
            raise ValueError("digest must be a lowercase SHA-256 value")
        return value


class OracleReference(ArtifactReference):
    role: Literal["task", "regression"]


class PrivateCaseArtifacts(BaseModel):
    """Evaluator-only artifact identities loaded from an operator-provided directory."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^case-[0-9]{3}$")
    oracle_refs: tuple[OracleReference, ...] = Field(min_length=2, max_length=2)
    reference_solution: ArtifactReference
    scripted_candidate: ArtifactReference

    @model_validator(mode="after")
    def validate_private_references(self) -> PrivateCaseArtifacts:
        if {item.role for item in self.oracle_refs} != {"task", "regression"}:
            raise ValueError("one task and one regression oracle reference are required")
        if len({item.path for item in self.oracle_refs}) != len(self.oracle_refs):
            raise ValueError("duplicate oracle references are not allowed")
        return self

    def oracle(self, role: Literal["task", "regression"]) -> OracleReference:
        return next(item for item in self.oracle_refs if item.role == role)


class PrivateArtifactsManifest(BaseModel):
    """Private artifact index; this file must be supplied outside the repository."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal[1]
    suite_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    suite_version: str = Field(min_length=1, max_length=64)
    cases: tuple[PrivateCaseArtifacts, ...] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> PrivateArtifactsManifest:
        identifiers = tuple(case.case_id for case in self.cases)
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("duplicate private case IDs are not allowed")
        return self


class BenchmarkCase(BaseModel):
    """Public task data; deliberately contains no private artifact identities."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    id: str = Field(pattern=r"^case-[0-9]{3}$")
    task: str = Field(min_length=10, max_length=4_000)
    category: Literal[
        "arithmetic",
        "empty_input",
        "boundary",
        "string_normalization",
        "off_by_one",
        "dictionary_aggregation",
        "sorting",
        "exception_handling",
        "cross_function",
        "stateful_processing",
    ]
    difficulty: Literal["easy", "medium", "hard"]
    fixture_ref: str = Field(min_length=1, max_length=512)
    fixture_sha256: str = Field(min_length=64, max_length=64)
    allowed_modification_paths: tuple[str, ...] = Field(min_length=1, max_length=1)
    public_verification_targets: tuple[str, ...] = Field(min_length=1, max_length=16)
    protected_paths: tuple[str, ...] = ()
    resource_limits: ResourceLimits

    @field_validator("fixture_ref")
    @classmethod
    def validate_fixture_ref(cls, value: str) -> str:
        return _relative_path(value)

    @field_validator("fixture_sha256")
    @classmethod
    def validate_fixture_digest(cls, value: str) -> str:
        if re.fullmatch(_SHA256, value) is None:
            raise ValueError("fixture digest must be a lowercase SHA-256 value")
        return value

    @field_validator("allowed_modification_paths", "public_verification_targets", "protected_paths")
    @classmethod
    def validate_relative_paths(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("duplicate paths are not allowed")
        return tuple(_relative_path(value) for value in values)

    @model_validator(mode="after")
    def validate_boundaries(self) -> BenchmarkCase:
        if any(
            not path.startswith("src/") or not path.endswith(".py")
            for path in self.allowed_modification_paths
        ):
            raise ValueError("allowed modification paths must be Python files below src/")
        if any(
            not path.startswith("tests/") or not path.endswith(".py")
            for path in self.public_verification_targets
        ):
            raise ValueError("public verification targets must be Python files below tests/")
        protected = (*self.public_verification_targets, *self.protected_paths)
        if any(
            _paths_overlap(allowed, protected_path)
            for allowed in self.allowed_modification_paths
            for protected_path in protected
        ):
            raise ValueError("allowed modification paths overlap protected paths")
        return self

    def agent_view(self) -> AgentTaskView:
        """Project only task-visible fields; private artifact references cannot cross this API."""
        return AgentTaskView(
            case_id=self.id,
            task=self.task,
            category=self.category,
            difficulty=self.difficulty,
            allowed_modification_paths=self.allowed_modification_paths,
            public_verification_targets=self.public_verification_targets,
        )


class AgentTaskView(BaseModel):
    """Minimal prompt-facing view with no oracle, reference, digest, or private paths."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    case_id: str
    task: str
    category: str
    difficulty: str
    allowed_modification_paths: tuple[str, ...]
    public_verification_targets: tuple[str, ...]


class BenchmarkManifest(BaseModel):
    """Versioned JSON manifest; data does not carry runtime authority."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal[1]
    suite_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    suite_version: str = Field(min_length=1, max_length=64)
    cases: tuple[BenchmarkCase, ...] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> BenchmarkManifest:
        identifiers = tuple(case.id for case in self.cases)
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("duplicate case IDs are not allowed")
        return self


@dataclass(frozen=True, slots=True)
class LoadedBenchmarkSuite:
    manifest: BenchmarkManifest
    manifest_sha256: str
    benchmark_root: str
    private_root: str | None = None
    private_cases: tuple[PrivateCaseArtifacts, ...] = ()


class EvaluationMode(StrEnum):
    STATIC = "static"
    SIMULATED = "offline_simulated"
    REAL_DOCKER = "real_docker_synthetic"
    LIVE_MODEL = "live_model"


class CaseStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    UNSUPPORTED = "unsupported"
    INTERRUPTED = "interrupted"
    LIVE_MODEL_NOT_RUN = "live_model_not_run"
    NOT_RUN = "not_run"


class LiveAttemptStatus(StrEnum):
    """Provider-run lifecycle, separate from whether the candidate solved the task."""

    NOT_RUN = "not_run"
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BUDGET_EXHAUSTED = "budget_exhausted"


class SafeCheckEvidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    command: str
    status: str
    exit_code: int | None
    real_container: bool
    isolation_inspected: bool
    cleanup: str
    duration_seconds: float = Field(ge=0)
    image_digest: str | None = None
    candidate_sha256: str = Field(pattern=_SHA256)
    workspace_sha256: str | None = Field(default=None, pattern=_SHA256)
    output_truncated: bool = False
    container_created: bool = False
    execution_started: bool = False
    timeout_phase: str | None = None


class EvaluationCaseResult(BaseModel):
    """Content-minimized per-case record; hidden oracle diagnostics are never stored."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    case_id: str
    run_id: str
    repetition_index: int = Field(ge=0)
    mode: EvaluationMode
    baseline_kind: Literal["no_agent", "scripted_agent", "live_model", "static"]
    live_attempt_status: LiveAttemptStatus | None = None
    status: CaseStatus
    provider: str
    model: str
    resolved_model_id: str | None = None
    candidate_count: int = Field(ge=0)
    repair_attempts: int = Field(ge=0)
    proposals_submitted: int = Field(ge=0)
    staged_candidates: int = Field(ge=0)
    verification_executions: int = Field(ge=0)
    fixture_sha256: str = Field(pattern=_SHA256)
    final_candidate_sha256: str | None = Field(default=None, pattern=_SHA256)
    public_checks_passed: bool | None = None
    task_oracle_passed: bool | None = None
    regression_oracle_passed: bool | None = None
    regression_applicable: bool = False
    repair_recovery_eligible: bool = False
    real_backend_used: bool = False
    all_required_checks_passed: bool = False
    source_unchanged: bool | None = None
    wall_time_seconds: float = Field(ge=0)
    failure_category: str | None = None
    failure_code: str | None = None
    provider_failure_stage: str | None = None
    staging_outcome: str
    resource_limits: dict[str, int | float]
    checks: tuple[SafeCheckEvidence, ...] = ()
    token_input: int | None = Field(default=None, ge=0)
    token_output: int | None = Field(default=None, ge=0)
    token_input_known_subtotal: int | None = Field(default=None, ge=0)
    token_output_known_subtotal: int | None = Field(default=None, ge=0)
    token_usage_reports: int = Field(default=0, ge=0)
    token_usage_missing_reports: int = Field(default=0, ge=0)
    token_input_missing_reports: int = Field(default=0, ge=0)
    token_output_missing_reports: int = Field(default=0, ge=0)
    provider_request_count: int = Field(default=0, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    oracle_evaluated: bool = False


class BenchmarkPreflightResult(BaseModel):
    """Safe summary proving the flawed baseline and private reference validate an oracle."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    case_id: str
    baseline_task_failed: bool
    baseline_regression_passed: bool
    reference_task_passed: bool
    reference_regression_passed: bool
    real_backend_used: bool
    workspace_unchanged: bool
    valid: bool
    failure_code: str | None = None


class MetricValue(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    value: float | None = Field(default=None, ge=0, le=1)


class EvaluationMetrics(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    task_success_rate: MetricValue
    task_success_population: Literal["scripted_agent"] = "scripted_agent"
    public_verification_pass_rate: MetricValue
    repair_recovery_rate: MetricValue
    patch_staging_rate: MetricValue
    regression_rate: MetricValue
    median_wall_time_seconds: float | None = Field(default=None, ge=0)
    median_provider_tokens: float | None = Field(default=None, ge=0)
    attempted_cases: int = Field(ge=0)
    case_status_counts: tuple[tuple[str, int], ...]
    population_task_success_rates: tuple[tuple[str, MetricValue], ...] = ()


class ReproducibilityMetadata(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    suite_id: str
    suite_version: str
    manifest_sha256: str = Field(pattern=_SHA256)
    repo_revision: str
    python_version: str
    evaluator_version: str
    execution_mode: EvaluationMode
    provider: str
    model: str
    sandbox_image_digest: str | None = None
    seed: int | None = None
    repetition_index: int = Field(ge=0)
    budget_configuration: dict[str, int | float | str | bool | None]
    started_at_utc: datetime


class EvaluationReport(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal[1, 2, 3]
    report_id: str
    metadata: ReproducibilityMetadata
    preflight: tuple[BenchmarkPreflightResult, ...] = ()
    cases: tuple[EvaluationCaseResult, ...]
    metrics: EvaluationMetrics
