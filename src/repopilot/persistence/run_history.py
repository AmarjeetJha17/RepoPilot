"""Privacy-minimized immutable run-history contracts and repository protocol."""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import StrEnum
from typing import Protocol, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from repopilot.agent.budget import BudgetReasonCode
from repopilot.agent.multistep import MultiStepErrorCode
from repopilot.application.cli_workflow import (
    Mode,
    ModelId,
    SourcePath,
    VerificationStatus,
    WorkflowReport,
    WorkflowStatus,
)
from repopilot.providers.base import ProviderFailureCode, ToolCallFailureCode
from repopilot.sandbox.execution import ExecutionStatus
from repopilot.sandbox.patches import PatchFailure

MAX_HISTORY_LIST_LIMIT = 100


class _HistoryContract(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)


_WORKFLOW_REASON_CODES = frozenset(
    {
        "scope_preview",
        "execution_unavailable",
        "preflight_failed",
        "blocked",
        "cancelled",
        "consent_denied",
        "approval_unavailable",
        "consent_timeout",
        "consent_interrupted",
        "consent_invalidated",
        "consent_invalid",
        "patch_staged",
        "patch_staging_failed",
        "proposal_rejected",
        "provider_failure",
        "provider_scope_rejected",
        "tool_scope_rejected",
        "plain_text_response",
        "incomplete_response",
        "no_proposal",
        "proposal_only",
        "staged",
        "partial",
        "verification_passed",
        "repair_succeeded",
        "verification_failed",
        "verification_failed_repair_not_authorized",
        "repair_verification_failed",
        "repair_budget_exhausted",
        "repair_blocked",
        "repair_infrastructure_failed",
        "repair_incomplete",
        "verification_evidence_incomplete",
        "verification_timeout",
        "source_integrity_unconfirmed",
        "workspace_changed_during_verification",
        "candidate_revision_mismatch",
        "invalid_injected_provider",
        "workspace_changed_before_verification",
        "execution_failed",
        "timed_out",
        "failed",
        "verification_not_enabled",
        "repair_limit_zero",
        "patch_limit_mismatch",
        "modification_path_not_in_baseline",
        "workspace_not_clean",
        "trusted_test_targets_missing",
        "proposal_failed",
        "single_file_required",
        "path_not_in_baseline",
        "staged_candidate_digest_mismatch",
        "repair_disclosure_not_authorized",
        "incomplete_real_verification_evidence",
        "verification_passed_simulated",
        "simulated_verification_pass",
        "incomplete_verification",
        "command_failure_evidence_incomplete",
        "feedback_budget_exceeded",
        "provider_disclosure_disabled",
        "repair_provider_failed",
        "invalid_repair_response",
        "invalid_repair_call",
        "invalid_repair_proposal",
        "repair_stale_or_unauthorized",
        "repair_patch_limit",
        "repair_changed_line_limit",
        "repair_staging_failed",
        "readiness_timeout",
        "sandbox_unavailable",
        "image_digest_mismatch",
        "staged_candidate_changed",
        "workspace_integrity_failure",
        "verification_incomplete",
        "verification_target_unavailable",
        "approved_image_unavailable",
        "approved_image_mismatch",
        "source_integrity_failure",
        "workspace_failure",
        "internal_error",
        "wall_time_deadline_exceeded",
        "run_deadline_exceeded",
        "model_request_limit",
        "reported_input_token_limit",
        "reported_output_token_limit",
        "reported_token_limit_exceeded",
        "output_token_budget_exhausted",
        "input_token_budget_exceeded",
        "usage_unavailable",
        "repair_attempt_limit",
        "repair_budget_exceeded",
        "token_budget_exceeded",
        "provider_request_rejected",
        "provider_protocol_failure",
        "invalid_provider_response",
        "invalid_tool_call",
        "tool_result_mismatch",
        "continuation_unsupported",
        "repository_feedback_disabled",
        "feedback_limit",
        "conversation_limit",
        "response_limit",
        "tool_execution_failed",
        "policy_denied",
        "approval_required",
        "tool_cancelled",
        "feedback_serialization_failure",
        "provider_timeout",
        "provider_error",
        "provider_authentication",
        "provider_rate_limited",
        "provider_unavailable",
        "missing_thought_signature",
        "invalid_thought_signature",
        "mismatched_function_response",
        "invalid_tool_configuration",
        "unknown_function",
        "disallowed_function",
        "malformed_arguments",
        "disallowed_source_path",
        "scope_policy_rejected",
        "invalid_tool_continuation",
        "invalid_proposal",
        "limit_exceeded",
        "path_not_eligible",
        "workspace_mismatch",
        "source_changed",
        "staging_failed",
        "partial_failure",
        "invalid_text",
        "staged_content_mismatch",
        "sandbox_tests_failed",
        "demo_failure",
    }
    | {code.value for code in BudgetReasonCode}
    | {code.value for code in MultiStepErrorCode}
    | {code.value for code in ProviderFailureCode}
    | {code.value for code in ToolCallFailureCode}
    | {code.value for code in PatchFailure}
    | {code.value for code in ExecutionStatus}
)


class RunRecord(_HistoryContract):
    """Immutable persistence projection; intentionally excludes task and artifact content."""

    run_id: UUID
    recorded_at: datetime
    mode: Mode
    status: WorkflowStatus
    reason: str = Field(min_length=1, max_length=64)
    failure_code: str | None = Field(default=None, min_length=1, max_length=64)
    provider: str | None = Field(default=None, pattern=r"^openai$")
    model: ModelId | None = None
    provider_contacted: bool
    provider_request_count: int = Field(ge=0, le=4)
    source_path: SourcePath
    repository_identity: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    verification: VerificationStatus
    proposal_status: str = Field(pattern=r"^(not_run|proposed|rejected)$")
    staging: str = Field(pattern=r"^(not_run|staged|failed|partial)$")
    verified: bool
    source_unchanged: bool | None
    final_candidate_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    container_cleanup: str = Field(pattern=r"^(not_run|removed|failed)$")
    usage_status: str = Field(pattern=r"^(not_run|known|unknown)$")
    input_tokens: int | None = Field(default=None, ge=0, le=(1 << 63) - 1)
    output_tokens: int | None = Field(default=None, ge=0, le=(1 << 63) - 1)
    estimated_cost_usd: None = None
    max_requests: int = Field(ge=1, le=4)
    max_input_tokens: int = Field(ge=1, le=32000)
    max_output_tokens: int = Field(ge=16, le=8000)
    repair_enabled: bool
    max_repairs: int = Field(ge=0, le=2)
    repair_attempts: int = Field(ge=0, le=2)
    max_wall_seconds: int = Field(ge=1, le=300)

    @field_validator("recorded_at")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("timestamp_must_be_utc")
        return value

    @field_validator("reason", "failure_code")
    @classmethod
    def reason_is_known(cls, value: str | None) -> str | None:
        if value is not None and value not in _WORKFLOW_REASON_CODES:
            raise ValueError("unknown_workflow_reason")
        return value

    @model_validator(mode="after")
    def record_consistency(self) -> Self:
        if (self.provider is None) != (self.model is None):
            raise ValueError("provider_model_must_be_paired")
        if self.provider_contacted != (self.provider_request_count > 0):
            raise ValueError("provider_contact_must_match_request_count")
        if self.provider_request_count > self.max_requests:
            raise ValueError("provider_requests_exceed_configured_limit")
        if self.mode == "dry_run" and self.provider_contacted:
            raise ValueError("dry_run_cannot_contact_provider")
        if self.provider_request_count == 0:
            if (
                self.usage_status != "not_run"
                or self.input_tokens is not None
                or self.output_tokens is not None
            ):
                raise ValueError("usage_unavailable_without_provider_contact")
        elif self.usage_status == "known":
            if self.input_tokens is None or self.output_tokens is None:
                raise ValueError("known_usage_requires_both_totals")
        elif self.usage_status == "unknown":
            if self.input_tokens is not None or self.output_tokens is not None:
                raise ValueError("unknown_usage_cannot_have_totals")
        else:
            raise ValueError("provider_contact_requires_usage_state")
        if self.verified != (self.verification == "passed"):
            raise ValueError("verified_must_match_verification_status")
        if self.repair_attempts > self.max_repairs:
            raise ValueError("repair_attempts_exceed_configured_limit")
        return self


def project_workflow_report(report: WorkflowReport, *, recorded_at: datetime) -> RunRecord:
    """Revalidate and copy an explicit safe subset of a finalized workflow report."""
    if type(report) is not WorkflowReport:
        raise TypeError("workflow_report_required")
    try:
        validated = WorkflowReport.model_validate(report.model_dump(mode="python"))
    except (TypeError, ValueError) as error:
        raise ValueError("invalid_workflow_report") from error
    if validated.reason not in _WORKFLOW_REASON_CODES or (
        validated.failure_code is not None and validated.failure_code not in _WORKFLOW_REASON_CODES
    ):
        raise ValueError("unknown_workflow_reason")

    return RunRecord(
        run_id=validated.run_id,
        recorded_at=recorded_at,
        mode=validated.mode,
        status=validated.status,
        reason=validated.reason,
        failure_code=validated.failure_code,
        provider=validated.provider,
        model=validated.model,
        provider_contacted=validated.provider_contacted,
        provider_request_count=validated.provider_request_count,
        source_path=validated.source_path,
        repository_identity=validated.repository_identity,
        verification=validated.verification,
        proposal_status=validated.proposal_status,
        staging=validated.staging,
        verified=validated.verified,
        source_unchanged=validated.source_unchanged,
        final_candidate_sha256=validated.final_candidate_sha256,
        container_cleanup=validated.container_cleanup,
        usage_status=validated.usage_status,
        input_tokens=validated.input_tokens,
        output_tokens=validated.output_tokens,
        max_requests=validated.max_requests,
        max_input_tokens=validated.max_input_tokens,
        max_output_tokens=validated.max_output_tokens,
        repair_enabled=validated.repair_enabled,
        max_repairs=validated.max_repairs,
        repair_attempts=validated.repair_attempts,
        max_wall_seconds=validated.max_wall_seconds,
    )


class RunHistoryStatus(StrEnum):
    RECORD_INSERTED = "record_inserted"
    RECORD_FOUND = "record_found"
    RECORDS_LISTED = "records_listed"
    NOT_FOUND = "not_found"
    NO_DATABASE = "no_database"
    DUPLICATE_RUN_ID = "duplicate_run_id"
    INVALID_RECORD = "invalid_record"
    UNSAFE_STORAGE_PATH = "unsafe_storage_path"
    UNSUPPORTED_SCHEMA = "unsupported_schema"
    STORAGE_UNAVAILABLE = "storage_unavailable"
    DATABASE_CORRUPT_OR_LOCKED = "database_corrupt_or_locked"
    DATABASE_LOCKED = "database_locked"
    CORRUPT_DATABASE = "corrupt_database"
    INTERNAL_STORAGE_FAILURE = "internal_storage_failure"
    READ_ONLY = "read_only"


class RunHistoryResult(_HistoryContract):
    """Safe operation outcome; never carries backend exception text or filesystem paths."""

    status: RunHistoryStatus
    run_id: UUID | None = None
    record: RunRecord | None = None
    records: tuple[RunRecord, ...] = Field(default=(), max_length=MAX_HISTORY_LIST_LIMIT)
    requested_limit: int | None = Field(default=None, ge=1, le=MAX_HISTORY_LIST_LIMIT)

    @model_validator(mode="after")
    def shape_matches_status(self) -> Self:
        if self.status is RunHistoryStatus.RECORD_INSERTED:
            if self.record is None or self.run_id != self.record.run_id or self.records:
                raise ValueError("inserted_result_requires_matching_record")
        elif self.status is RunHistoryStatus.RECORD_FOUND:
            if self.record is None or self.run_id != self.record.run_id or self.records:
                raise ValueError("found_result_requires_matching_record")
        elif self.status is RunHistoryStatus.RECORDS_LISTED:
            if self.record is not None or self.run_id is not None or self.requested_limit is None:
                raise ValueError("listed_result_requires_bounded_limit")
        elif self.status is RunHistoryStatus.NOT_FOUND:
            if self.run_id is None or self.record is not None or self.records:
                raise ValueError("not_found_result_requires_run_id")
        elif self.status is RunHistoryStatus.DUPLICATE_RUN_ID:
            if self.run_id is None or self.record is not None or self.records:
                raise ValueError("duplicate_result_requires_run_id")
        elif self.record is not None or self.records or self.requested_limit is not None:
            raise ValueError("failure_result_cannot_include_records")
        if self.status is RunHistoryStatus.RECORDS_LISTED:
            if self.requested_limit is not None and len(self.records) > self.requested_limit:
                raise ValueError("listed_records_exceed_requested_limit")
            ordered = tuple(
                sorted(
                    self.records,
                    key=lambda item: (item.recorded_at, item.run_id.hex),
                    reverse=True,
                )
            )
            if ordered != self.records:
                raise ValueError("listed_records_must_be_newest_first")
        return self


class RunHistoryRepository(Protocol):
    """Narrow storage boundary. Implementations must be insert-only for existing run IDs."""

    def insert(self, record: RunRecord) -> RunHistoryResult:
        """Insert once; return duplicate_run_id without replacing an existing row."""

    def get(self, run_id: UUID) -> RunHistoryResult:
        """Retrieve one record, distinguishing not_found from no_database."""

    def list_recent(self, limit: int) -> RunHistoryResult:
        """List at most 100 records, newest recorded_at first with run_id tie-break."""

    def close(self) -> None:
        """Release database and filesystem resources after each bounded operation."""
