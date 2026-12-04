"""Local workflow preflight. The report contains only the disclosure scope and safe facts."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from repopilot.agent.budget import BudgetConfig
from repopilot.agent.multistep import (
    MultiStepConfig,
    MultiStepOutcome,
    MultiStepRunCancelled,
)
from repopilot.application.disclosure_consent import (
    ConsentDecision,
    ConsentGrantError,
    ConsentPreview,
    DisclosureGrantAuthority,
    build_consent_preview,
)
from repopilot.application.patch_approval import (
    PatchApprovalError,
    repository_identity_for_handle,
    verify_source_snapshot_for_handle,
)
from repopilot.application.patch_proposals import (
    PatchProposalOrchestrator,
    PatchProposalStatus,
    PatchProposalWorkflowResult,
)
from repopilot.application.patch_staging import PatchStager
from repopilot.application.repair_loop import (
    RepairDisclosureAuthorization,
    RepairLoopConfig,
    RepairLoopOrchestrator,
    RepairLoopResult,
    RepairOutcome,
    verification_evidence_complete,
)
from repopilot.context import RepositoryIntelligence
from repopilot.providers.base import (
    ContinuationUnsupportedError,
    ModelIdentifier,
    ModelProvider,
    ModelRequest,
    ModelResponse,
    ScopedContinuation,
)
from repopilot.sandbox.docker_backend import (
    DockerCliBackend,
    DockerContext,
    DockerReadiness,
    ReadinessStatus,
    diagnose_docker,
)
from repopilot.sandbox.execution import (
    CleanupStatus,
    ExecutionResult,
    ExecutionStatus,
    SandboxBackend,
    SandboxConfig,
    SandboxRequest,
    SandboxRunner,
    VerificationCommand,
)
from repopilot.sandbox.patches import PatchLimits, PatchStagingStatus
from repopilot.sandbox.workspace import (
    WorkspaceError,
    WorkspaceHandle,
    WorkspaceManager,
    _contains_known_secret,
    _is_excluded,
    workspace_identity_for_handle,
)
from repopilot.security.capabilities import Capability
from repopilot.security.policy import AuthorizationContext, DefaultPolicyEngine, ExecutionWorkspace
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.dispatcher import ReadOnlyToolDispatcher, ToolDispatchLimits


class _Contract(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)


def _eligible(path: str) -> str:
    if {"private", "private_oracles", "oracle_private"}.intersection(path.casefold().split("/")):
        raise ValueError("protected_path")
    if any(_is_excluded("/".join(path.split("/")[:i])) for i in range(1, len(path.split("/")) + 1)):
        raise ValueError("protected_path")
    return path


SourcePath = Annotated[
    str,
    Field(max_length=256, pattern=r"^src/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.py$"),
    AfterValidator(_eligible),
]
TestPath = Annotated[
    str,
    Field(max_length=256, pattern=r"^tests/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.py$"),
    AfterValidator(_eligible),
]
Mode = Literal["dry_run", "execute"]
ModelId = Annotated[
    str,
    Field(
        min_length=2,
        max_length=100,
        pattern=r"^(?:gpt-[A-Za-z0-9][A-Za-z0-9._-]*|o[1-9][A-Za-z0-9._-]*)$",
    ),
]
WorkflowReason = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,63}$")]
WorkflowStatus = Literal[
    "dry_run",
    "blocked",
    "cancelled",
    "provider_failed",
    "proposal_rejected",
    "staging_failed",
    "budget_exhausted",
    "staged",
    "verification_failed",
]
VerificationStatus = Literal[
    "not_requested",
    "not_run",
    "sandbox_unavailable",
    "passed",
    "failed",
    "incomplete",
    "timed_out",
    "cancelled",
]
ConsentStatus = Literal[
    "not_requested", "approved", "denied", "unavailable", "timed_out", "interrupted", "invalidated"
]


@dataclass(frozen=True, slots=True)
class ProviderSessionContext:
    """Run, model, workspace and disclosure bindings for a trusted injected session."""

    run_id: UUID
    model: ModelIdentifier
    workspace_binding: object = field(repr=False)
    source_path: str
    source_sha256: str
    max_requests: int
    max_input_tokens: int
    max_output_tokens: int
    max_wall_seconds: int
    max_repairs: int = 0
    repair_enabled: bool = False
    allow_verification_feedback: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.run_id, UUID)
            or not isinstance(self.model, ModelIdentifier)
            or self.model.provider_id != "openai"
            or self.workspace_binding is None
            or not isinstance(self.source_path, str)
            or re.fullmatch(r"src/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.py", self.source_path) is None
            or re.fullmatch(r"[a-f0-9]{64}", self.source_sha256) is None
            or type(self.max_requests) is not int
            or not 1 <= self.max_requests <= 4
            or type(self.max_input_tokens) is not int
            or not 1 <= self.max_input_tokens <= 32_000
            or type(self.max_output_tokens) is not int
            or not 16 <= self.max_output_tokens <= 8_000
            or type(self.max_wall_seconds) is not int
            or not 1 <= self.max_wall_seconds <= 180
            or type(self.max_repairs) is not int
            or not 0 <= self.max_repairs <= 2
            or type(self.allow_verification_feedback) is not bool
            or (self.max_repairs > 0) != self.allow_verification_feedback
        ):
            raise ValueError("Injected provider session scope is invalid.")


InjectedProviderFactory = Callable[
    [ProviderSessionContext], AbstractAsyncContextManager[ModelProvider]
]
ReadinessProbe = Callable[[SandboxConfig, Path, DockerContext], Awaitable[DockerReadiness]]
SandboxBackendFactory = Callable[[DockerContext], SandboxBackend]


async def _rootless_readiness_probe(
    config: SandboxConfig, staging_root: Path, context: DockerContext
) -> DockerReadiness:
    return await diagnose_docker(config, staging_root, docker_context=context)


def _verification_check(
    result: ExecutionResult, candidate_sha256: str | None = None
) -> VerificationCheck:
    status_map: dict[ExecutionStatus, Literal["passed", "failed", "timed_out", "cancelled"]] = {
        ExecutionStatus.PASSED: "passed",
        ExecutionStatus.COMMAND_FAILED: "failed",
        ExecutionStatus.TIMED_OUT: "timed_out",
        ExecutionStatus.CANCELLED: "cancelled",
    }
    return VerificationCheck(
        command=result.command.value,
        candidate_sha256=candidate_sha256,
        status=status_map.get(result.status, "incomplete"),
        exit_code=result.exit_code,
        duration_seconds=min(max(result.duration_seconds, 0.0), 300.0),
        cleanup=result.cleanup.value,
        real_container=result.real_container,
        isolation_inspected=result.isolation_inspected,
        image_digest=result.image_digest,
        workspace_sha256=result.workspace_sha256,
        container_created=result.container_created,
        execution_started=result.execution_started,
        output_truncated=result.output_truncated,
        timeout_phase=None if result.timeout_phase is None else result.timeout_phase.value,
    )


def _verification_timeout_report(
    report: WorkflowReport,
    checks: tuple[VerificationCheck, ...] = (),
    *,
    verification_requested: bool = True,
) -> WorkflowReport:
    return report.model_copy(
        update={
            "status": "budget_exhausted",
            "reason": "wall_time_deadline_exceeded",
            "failure_code": "wall_time_deadline_exceeded",
            "verification": "timed_out" if verification_requested else report.verification,
            "verification_checks": checks,
            "verified": False,
        }
    )


def _readiness_timeout_report(report: WorkflowReport, remaining_seconds: float) -> WorkflowReport:
    if remaining_seconds <= 0:
        return _verification_timeout_report(report)
    return report.model_copy(
        update={
            "status": "blocked",
            "reason": "readiness_timeout",
            "failure_code": "readiness_timeout",
            "verification": "sandbox_unavailable",
            "verified": False,
        }
    )


def _finalize_verification_report(
    report: WorkflowReport, *, verification_requested: bool
) -> WorkflowReport:
    """Keep the top-level outcome aligned with the requested verification result."""
    if not verification_requested:
        return report

    updates: dict[str, object] = {}
    if report.verification == "cancelled":
        updates.update(status="cancelled", reason="cancelled", failure_code="cancelled")
    elif (
        report.failure_code == "wall_time_deadline_exceeded"
        or report.reason == "wall_time_deadline_exceeded"
    ):
        updates.update(
            status="budget_exhausted",
            reason="wall_time_deadline_exceeded",
            failure_code="wall_time_deadline_exceeded",
        )
    elif report.verification == "failed":
        updates["status"] = "verification_failed"
        if report.failure_code is None:
            updates.update(reason="verification_failed", failure_code="verification_failed")
    elif report.verification == "sandbox_unavailable":
        updates["status"] = "blocked"
    elif report.verification in {"incomplete", "not_run"} and report.status == "staged":
        failure_code = report.failure_code or "verification_evidence_incomplete"
        updates.update(
            status="staging_failed",
            reason=report.reason
            if report.reason not in {"patch_staged", "verification_passed", "repair_succeeded"}
            else failure_code,
            failure_code=failure_code,
        )
    elif report.verification == "timed_out" and report.status == "staged":
        failure_code = report.failure_code or "verification_timeout"
        updates.update(
            status="verification_failed",
            reason=report.reason
            if report.reason not in {"patch_staged", "verification_passed", "repair_succeeded"}
            else failure_code,
            failure_code=failure_code,
        )

    if not updates:
        return report
    return WorkflowReport.model_validate(report.model_copy(update=updates).model_dump())


class _WorkflowResultReady(Exception):
    """Carry a completed candidate out through provider and workspace cleanup first."""

    def __init__(self, report: WorkflowReport) -> None:
        super().__init__()
        self.report = report


class _RunBoundInjectedProvider:
    """Require every injected request to retain its consumed run and workspace binding."""

    def __init__(self, provider: ModelProvider, context: ProviderSessionContext) -> None:
        self._provider = provider
        self._context = context
        self.request_count = 0
        self.supports_conversation_continuation = bool(provider.supports_conversation_continuation)
        self.allows_repository_feedback = bool(provider.allows_repository_feedback)

    def validate_scope(self, request: ModelRequest) -> None:
        self._validate_request(request)
        if isinstance(self._provider, ScopedContinuation):
            self._provider.validate_scope(request)

    async def next_action(self, request: ModelRequest) -> ModelResponse:
        self._validate_request(request)
        self.request_count += 1
        return await self._provider.next_action(request)

    def _validate_request(self, request: ModelRequest) -> None:
        names = (
            tuple(tool.get("name") if isinstance(tool, Mapping) else None for tool in request.tools)
            if isinstance(request, ModelRequest)
            else ()
        )
        valid_initial_tools = names == ("repo_read_text", "propose_patch")
        valid_repair_tools = (
            names == ("propose_patch",)
            and self._context.max_repairs > 0
            and self._context.allow_verification_feedback
        )
        if (
            not isinstance(request, ModelRequest)
            or request.run_id != self._context.run_id
            or request.model != self._context.model
            or request.workspace_binding is not self._context.workspace_binding
            or not (valid_initial_tools or valid_repair_tools)
        ):
            raise ContinuationUnsupportedError(failure_code="invalid_tool_continuation")


def _is_injected_provider(value: object) -> bool:
    return (
        callable(getattr(value, "next_action", None))
        and type(getattr(value, "supports_conversation_continuation", None)) is bool
        and type(getattr(value, "allows_repository_feedback", None)) is bool
    )


def _proposal_task(task: str, source_path: str, source_sha256: str) -> str:
    return (
        f"{task}\n\nTrusted application scope: inspect only {source_path}; its original "
        f"SHA-256 is {source_sha256}. A read is optional. If proposing a change, submit exactly "
        "one complete replacement for that same path using propose_patch and the original hash. "
        "No other file, command, or action is authorized."
    )


def _source_snapshot_unchanged(
    handle: WorkspaceHandle | None, relative_path: str, repository_identity: str | None
) -> bool | None:
    if handle is None or repository_identity is None:
        return None
    try:
        return (
            verify_source_snapshot_for_handle(handle, relative_path) is not None
            and repository_identity_for_handle(handle) == repository_identity
        )
    except (OSError, WorkspaceError, PatchApprovalError):
        return False


def _proposal_workflow_report(
    report_factory: Callable[..., WorkflowReport],
    request: WorkflowRequest,
    result: PatchProposalWorkflowResult,
) -> WorkflowReport:
    run = result.run
    snapshot = run.budget_snapshot
    request_count = snapshot.model_requests
    usage = snapshot.usage
    known_usage = usage.input_tokens is not None and usage.output_tokens is not None
    usage_status: Literal["not_run", "known", "unknown"] = (
        "not_run" if request_count == 0 else "known" if known_usage else "unknown"
    )
    input_tokens = usage.input_tokens if known_usage else None
    output_tokens = usage.output_tokens if known_usage else None
    proposal_status: Literal["not_run", "proposed", "rejected"] = (
        "not_run" if run.patch_proposal is None else "proposed"
    )
    if result.status is PatchProposalStatus.CANCELLED or run.outcome is MultiStepOutcome.CANCELLED:
        status: WorkflowStatus = "cancelled"
        reason = "cancelled"
    elif result.status is PatchProposalStatus.STAGED:
        status = "staged"
        reason = "patch_staged"
    elif result.status is PatchProposalStatus.STAGING_FAILED:
        status = "staging_failed"
        reason = "patch_staging_failed"
    elif result.status in {PatchProposalStatus.INVALID_PROPOSAL, PatchProposalStatus.PROPOSAL_ONLY}:
        status = "proposal_rejected"
        reason = "proposal_rejected"
        proposal_status = "rejected"
    elif run.outcome is MultiStepOutcome.LIMIT_EXCEEDED or (
        result.failure_code is not None and "budget" in result.failure_code
    ):
        status = "budget_exhausted"
        reason = result.failure_code or (
            run.budget_reason_code.value
            if run.budget_reason_code is not None
            else "budget_exhausted"
        )
    elif run.outcome is MultiStepOutcome.INVALID_TOOL_CALL:
        status = "proposal_rejected"
        reason = "proposal_rejected"
        proposal_status = "rejected"
    elif result.status is PatchProposalStatus.PARTIAL and result.failure_code in {
        "wall_time_deadline_exceeded",
        "run_deadline_exceeded",
        "reported_input_token_limit",
        "reported_output_token_limit",
        "model_request_limit",
        "usage_unavailable",
    }:
        status = "budget_exhausted"
        reason = result.failure_code
    elif result.status is PatchProposalStatus.PARTIAL:
        status = "staging_failed"
        reason = "patch_staging_failed"
    else:
        status = "provider_failed"
        reason = "provider_failure"

    staging_map: dict[PatchStagingStatus, Literal["staged", "failed", "partial"]] = {
        PatchStagingStatus.STAGED: "staged",
        PatchStagingStatus.FAILED: "failed",
        PatchStagingStatus.PARTIAL: "partial",
    }
    staging: Literal["not_run", "staged", "failed", "partial"] = "not_run"
    if result.staging is not None:
        staging = staging_map[result.staging.status]
    patch_diff = None
    diff_trust: Literal["untrusted_model_generated"] | None = None
    warnings: tuple[
        Literal["verification_not_performed", "diff_truncated", "diff_redacted"], ...
    ] = ("verification_not_performed",)
    if result.diff is not None and not result.diff.truncated:
        diff_bytes = result.diff.text.encode("utf-8")
        if _contains_known_secret(diff_bytes):
            warnings += ("diff_redacted",)
        elif len(diff_bytes) <= 32_768:
            patch_diff = result.diff.text
            diff_trust = "untrusted_model_generated"
        else:
            warnings += ("diff_truncated",)
    elif staging == "staged":
        warnings += ("diff_truncated",)
    failure_code = (
        result.failure_code
        or (run.budget_reason_code.value if run.budget_reason_code is not None else None)
        or (run.error_code.value if run.error_code is not None else None)
    )
    return report_factory(
        status,
        reason,
        proposal_status=proposal_status,
        staging=staging,
        provider_request_count=request_count,
        usage_status=usage_status,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        patch_diff=patch_diff,
        diff_trust=diff_trust,
        failure_code=failure_code,
        warnings=warnings,
    )


def _repair_workflow_report(
    report_factory: Callable[..., WorkflowReport],
    request: WorkflowRequest,
    result: RepairLoopResult,
) -> WorkflowReport:
    """Map only the repair loop's final-candidate evidence into the bounded public report."""
    final_attempt = result.attempts[-1] if result.attempts else None
    records = () if final_attempt is None else final_attempt.check_records
    candidate_evidence_matches = (
        final_attempt is not None
        and result.final_candidate_sha256 is not None
        and final_attempt.candidate_sha256 == result.final_candidate_sha256
        and bool(records)
        and all(record.candidate_sha256 == result.final_candidate_sha256 for record in records)
    )
    complete_final_evidence = (
        len(records) == 2
        and tuple(record.command for record in records)
        == (VerificationCommand.PYTHON_SYNTAX, VerificationCommand.PYTEST)
        and result.image_digest is not None
        and all(
            record.status is ExecutionStatus.PASSED
            and record.exit_code == 0
            and record.duration_seconds >= 0
            and record.cleanup is CleanupStatus.REMOVED
            and record.real_container
            and record.isolation_inspected
            and record.container_created
            and record.execution_started
            and not record.output_truncated
            and record.timeout_phase is None
            and record.image_digest == result.image_digest
            and record.workspace_sha256 is not None
            for record in records
        )
        and records[0].workspace_sha256 == records[1].workspace_sha256
        and result.cleanup_status is CleanupStatus.REMOVED
        and result.source_unchanged is True
    )
    verified_outcome = (
        result.outcome is RepairOutcome.VERIFIED_CHECKS_PASSED
        and result.all_required_checks_passed
        and result.real_backend_used
        and candidate_evidence_matches
        and complete_final_evidence
    )
    candidate_revision_mismatch = (
        result.outcome is RepairOutcome.VERIFIED_CHECKS_PASSED and not candidate_evidence_matches
    )
    check_status: dict[ExecutionStatus, Literal["passed", "failed", "timed_out", "cancelled"]] = {
        ExecutionStatus.PASSED: "passed",
        ExecutionStatus.COMMAND_FAILED: "failed",
        ExecutionStatus.TIMED_OUT: "timed_out",
        ExecutionStatus.CANCELLED: "cancelled",
    }
    checks = tuple(
        VerificationCheck(
            command=record.command.value,
            candidate_sha256=record.candidate_sha256,
            status=check_status.get(record.status, "incomplete"),
            exit_code=record.exit_code,
            duration_seconds=min(max(record.duration_seconds, 0.0), 300.0),
            cleanup=record.cleanup.value,
            real_container=record.real_container,
            isolation_inspected=record.isolation_inspected,
            image_digest=record.image_digest,
            workspace_sha256=record.workspace_sha256,
            container_created=record.container_created,
            execution_started=record.execution_started,
            output_truncated=record.output_truncated,
            timeout_phase=record.timeout_phase,
        )
        for record in records
    )
    status: WorkflowStatus
    verification: VerificationStatus
    reason: WorkflowReason
    if candidate_revision_mismatch:
        status = "verification_failed"
        verification = "incomplete"
        reason = "candidate_revision_mismatch"
    elif result.outcome is RepairOutcome.VERIFIED_CHECKS_PASSED and not verified_outcome:
        status = "verification_failed"
        verification = "incomplete"
        reason = "verification_evidence_incomplete"
    elif verified_outcome:
        status = "staged"
        verification = "passed"
        reason = "repair_succeeded" if result.repair_attempts else "verification_passed"
    elif result.outcome in (RepairOutcome.VERIFICATION_FAILED, RepairOutcome.REPAIR_EXHAUSTED):
        status = "verification_failed"
        verification = "failed"
        if result.outcome is RepairOutcome.REPAIR_EXHAUSTED:
            reason = "repair_budget_exhausted"
        elif not request.repair_enabled:
            reason = "verification_failed_repair_not_authorized"
        elif result.repair_attempts:
            reason = "repair_verification_failed"
        else:
            reason = "verification_failed"
    elif result.outcome is RepairOutcome.CANCELLED:
        status = "cancelled"
        verification = "cancelled"
        reason = "cancelled"
    elif result.outcome is RepairOutcome.BLOCKED:
        status = (
            "staging_failed"
            if result.failure_reason is not None and "workspace_changed" in result.failure_reason
            else "blocked"
        )
        verification = "incomplete" if records else "not_run"
        reason = result.failure_reason or "repair_blocked"
    elif result.outcome is RepairOutcome.INFRASTRUCTURE_FAILED:
        failure_category = (
            None if result.failure_category is None else result.failure_category.value
        )
        status = "provider_failed" if failure_category == "provider" else "staging_failed"
        verification = (
            "failed"
            if any(item.status is ExecutionStatus.COMMAND_FAILED for item in (records or ()))
            else "incomplete"
            if records
            else "sandbox_unavailable"
        )
        reason = result.failure_reason or "repair_infrastructure_failed"
    elif result.outcome is RepairOutcome.PARTIAL and result.failure_reason in {
        "wall_time_deadline_exceeded",
        "run_deadline_exceeded",
        "model_request_limit",
        "repair_budget_exceeded",
        "token_budget_exceeded",
    }:
        status = "budget_exhausted"
        verification = (
            "timed_out"
            if "deadline" in result.failure_reason
            else ("failed" if records else "not_run")
        )
        reason = result.failure_reason
    else:
        status = "staged" if result.candidate_count else "provider_failed"
        verification = (
            "incomplete"
            if records
            else "not_run"
            if not result.verification_executions
            else "incomplete"
        )
        reason = result.failure_reason or (
            "verification_evidence_incomplete" if records else "repair_incomplete"
        )

    usage_known = result.input_tokens is not None and result.output_tokens is not None
    usage_status: Literal["not_run", "known", "unknown"] = (
        "not_run" if result.model_requests == 0 else "known" if usage_known else "unknown"
    )
    patch_diff = None
    diff_trust: Literal["untrusted_model_generated"] | None = None
    warnings: tuple[
        Literal["verification_not_performed", "diff_truncated", "diff_redacted"], ...
    ] = ()
    if result.diff is not None and not result.diff.truncated:
        encoded_diff = result.diff.text.encode("utf-8")
        if _contains_known_secret(encoded_diff):
            warnings += ("diff_redacted",)
        elif len(encoded_diff) <= 32_768:
            patch_diff = result.diff.text
            diff_trust = "untrusted_model_generated"
        else:
            warnings += ("diff_truncated",)
    elif result.candidate_count:
        warnings += ("diff_truncated",)
    if not result.candidate_count:
        warnings += ("verification_not_performed",)

    cleanup: Literal["not_run", "removed", "failed"] = (
        "removed"
        if result.cleanup_status is CleanupStatus.REMOVED
        else "failed"
        if result.cleanup_status is CleanupStatus.FAILED
        else "not_run"
    )
    return report_factory(
        status,
        reason,
        proposal_status=(
            "not_run"
            if result.initial_proposal_status is None
            else "proposed"
            if result.candidate_count
            else "rejected"
        ),
        staging="staged" if result.candidate_count else "not_run",
        provider_request_count=result.model_requests,
        usage_status=usage_status,
        input_tokens=result.input_tokens if usage_known else None,
        output_tokens=result.output_tokens if usage_known else None,
        source_unchanged=result.source_unchanged,
        verification=verification,
        verification_checks=checks,
        verified=verified_outcome,
        repair_attempts=result.repair_attempts,
        final_candidate_sha256=result.final_candidate_sha256,
        container_cleanup=cleanup,
        patch_diff=patch_diff,
        diff_trust=diff_trust,
        failure_code=None if verified_outcome else result.failure_reason or reason,
        warnings=warnings,
    )


class VerificationCheck(_Contract):
    """Redacted evidence for one fixed sandbox check; raw output is never part of reports."""

    command: Literal["python-syntax", "pytest"]
    candidate_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None
    status: Literal["passed", "failed", "timed_out", "cancelled", "incomplete"]
    exit_code: int | None = Field(default=None, ge=-255, le=255)
    duration_seconds: float = Field(ge=0, le=300)
    cleanup: Literal["not_created", "removed", "failed"]
    real_container: bool
    isolation_inspected: bool
    image_digest: Annotated[str, Field(pattern=r"^sha256:[a-f0-9]{64}$")] | None = None
    workspace_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None
    container_created: bool = False
    execution_started: bool = False
    output_truncated: bool = False
    timeout_phase: WorkflowReason | None = None


class VerificationPlan(_Contract):
    image: Annotated[str, Field(max_length=256)]
    test_paths: tuple[TestPath, ...] = Field(min_length=1, max_length=64)
    context: Literal["rootless"] = "rootless"

    @field_validator("image")
    @classmethod
    def pinned(cls, value: str) -> str:
        SandboxConfig(value)
        return value

    @field_validator("test_paths")
    @classmethod
    def unique_test_paths(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("verification test paths must be unique")
        return value


class WorkflowRequest(_Contract):
    repository: Path = Field(repr=False, exclude=True)
    task: Annotated[str, Field(min_length=1, max_length=4096, repr=False, exclude=True)]
    source_path: SourcePath
    mode: Mode = "dry_run"
    provider: Literal["openai"] | None = None
    model: ModelId | None = None
    max_requests: int = Field(default=4, ge=1, le=4)
    max_input_tokens: int = Field(default=12000, ge=1, le=32000)
    max_output_tokens: int = Field(default=4000, ge=16, le=8000)
    max_wall_seconds: int = Field(default=180, ge=1, le=300)
    max_repairs: int = Field(default=0, ge=0, le=2)
    repair_enabled: bool = False
    allow_verification_feedback: bool = False
    verification: VerificationPlan | None = None
    output_format: Literal["rich", "json"] = "rich"

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (
            not self.task.strip()
            or not self.repository.is_absolute()
            or ".." in self.repository.parts
        ):
            raise ValueError("invalid_workflow_request")
        if (self.provider is None) != (self.model is None):
            raise ValueError("provider_model_required")
        if self.mode == "execute" and self.provider is None:
            raise ValueError("provider_model_required")
        if self.repair_enabled and (
            self.mode != "execute"
            or self.provider is None
            or self.verification is None
            or not self.allow_verification_feedback
            or not 1 <= self.max_repairs <= 2
            or self.max_requests < self.max_repairs + 2
        ):
            raise ValueError("invalid_repair_budget")
        if not self.repair_enabled and (self.max_repairs != 0 or self.allow_verification_feedback):
            raise ValueError("repair_feedback_requires_explicit_repair")
        return self


class WorkflowReport(_Contract):
    max_requests: int = Field(ge=1, le=4)
    max_input_tokens: int = Field(ge=1, le=32000)
    max_output_tokens: int = Field(ge=16, le=8000)
    max_repairs: int = Field(ge=0, le=2)
    repair_enabled: bool = False
    repair_attempts: int = Field(default=0, ge=0, le=2)
    max_wall_seconds: int = Field(ge=1, le=300)
    planned_disclosure: Literal["task_and_selected_source"] = "task_and_selected_source"
    run_id: UUID
    repository_identity: Annotated[str, Field(pattern=r"^sha256:[a-f0-9]{64}$")] | None
    task_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    mode: Mode
    status: WorkflowStatus
    reason: WorkflowReason
    source_path: SourcePath
    provider: Literal["openai"] | None
    model: ModelId | None
    consent_status: ConsentStatus = "not_requested"
    proposal_status: Literal["not_run", "proposed", "rejected"] = "not_run"
    staging: Literal["not_run", "staged", "failed", "partial"] = "not_run"
    verification: VerificationStatus = "not_requested"
    verified: bool = False
    final_candidate_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None
    container_cleanup: Literal["not_run", "removed", "failed"] = "not_run"
    verification_checks: tuple[VerificationCheck, ...] = Field(default=(), max_length=2)
    provider_contacted: bool = False
    provider_request_count: int = Field(default=0, ge=0, le=4)
    usage_status: Literal["not_run", "known", "unknown"] = "not_run"
    input_tokens: int | None = Field(default=None, ge=0, le=(1 << 63) - 1)
    output_tokens: int | None = Field(default=None, ge=0, le=(1 << 63) - 1)
    estimated_cost_usd: None = None
    source_unchanged: bool | None = None
    patch_diff: Annotated[str, Field(max_length=32_768)] | None = None
    diff_trust: Literal["untrusted_model_generated"] | None = None
    failure_code: WorkflowReason | None = None
    warnings: tuple[
        Literal["verification_not_performed", "diff_truncated", "diff_redacted"], ...
    ] = Field(default=(), max_length=2)

    @field_validator("patch_diff")
    @classmethod
    def diff_is_byte_bounded(cls, value: str | None) -> str | None:
        if value is not None and len(value.encode("utf-8")) > 32_768:
            raise ValueError("diff exceeds report byte limit")
        return value

    @model_validator(mode="after")
    def reporting_consistency(self) -> Self:
        if self.provider_contacted != (self.provider_request_count > 0):
            raise ValueError("provider request count and contact flag must agree")
        if self.provider_request_count == 0:
            if self.usage_status != "not_run" or any(
                value is not None for value in (self.input_tokens, self.output_tokens)
            ):
                raise ValueError("usage is unavailable before provider requests")
        elif self.usage_status == "known":
            if self.input_tokens is None or self.output_tokens is None:
                raise ValueError("complete usage requires both token counts")
        elif self.usage_status == "unknown":
            if self.input_tokens is not None or self.output_tokens is not None:
                raise ValueError("unknown usage cannot carry token totals")
        else:
            raise ValueError("contacted provider usage must be known or unknown")
        if (self.patch_diff is None) != (self.diff_trust is None):
            raise ValueError("diff content and trust label must be reported together")
        if (
            self.staging == "staged"
            and self.patch_diff is None
            and not {"diff_truncated", "diff_redacted"}.intersection(self.warnings)
        ):
            raise ValueError("staged report must contain a bounded diff or truncation warning")
        if self.verified != (self.verification == "passed"):
            raise ValueError("verified status must agree with complete verification")
        if self.repair_attempts > self.max_repairs or (
            self.repair_attempts > 0 and not self.repair_enabled
        ):
            raise ValueError("repair attempts exceed the authorized request")
        if self.verification == "passed":
            checks = self.verification_checks
            if (
                self.status != "staged"
                or self.staging != "staged"
                or self.source_unchanged is not True
                or self.final_candidate_sha256 is None
                or self.container_cleanup != "removed"
                or len(checks) != 2
                or tuple(item.command for item in checks) != ("python-syntax", "pytest")
                or any(item.candidate_sha256 != self.final_candidate_sha256 for item in checks)
                or any(
                    item.status != "passed"
                    or item.exit_code != 0
                    or item.cleanup != "removed"
                    or not item.real_container
                    or not item.isolation_inspected
                    or not item.container_created
                    or not item.execution_started
                    or item.output_truncated
                    or item.timeout_phase is not None
                    or item.image_digest is None
                    or item.workspace_sha256 is None
                    for item in checks
                )
                or len({item.image_digest for item in checks}) != 1
                or len({item.workspace_sha256 for item in checks}) != 1
            ):
                raise ValueError(
                    "verified report requires complete matching real-container evidence"
                )
        return self


class WorkflowFacade:
    """Prepare a disposable local snapshot and return a metadata-only scope preview."""

    def __init__(
        self,
        workspace: Callable[[], WorkspaceManager] = WorkspaceManager,
        run_id: Callable[[], UUID] = uuid4,
        consent_presenter: Callable[[ConsentPreview], ConsentDecision] | None = None,
        grant_authority: DisclosureGrantAuthority | None = None,
        monotonic_clock: Callable[[], float] = time.monotonic,
        approved_verification_image: str | None = None,
        readiness_probe: ReadinessProbe = _rootless_readiness_probe,
        sandbox_backend_factory: SandboxBackendFactory = DockerCliBackend,
    ) -> None:
        self._workspace = workspace
        self._run_id = run_id
        self._consent_presenter = consent_presenter
        self.grant_authority = grant_authority or DisclosureGrantAuthority()
        self._monotonic = monotonic_clock
        if approved_verification_image is not None:
            SandboxConfig(approved_verification_image)
        self.approved_verification_image = approved_verification_image
        self._readiness_probe = readiness_probe
        self._sandbox_backend_factory = sandbox_backend_factory

    async def _verify_staged_candidate(
        self,
        *,
        request: WorkflowRequest,
        report: WorkflowReport,
        manager: WorkspaceManager,
        handle: WorkspaceHandle,
        run_id: UUID,
        identity: str,
        source_sha256: str,
        staged_source_sha256: str,
        deadline_at: float,
    ) -> WorkflowReport:
        """Run only fixed rootless checks and accept evidence from the trusted Docker backend."""
        plan = request.verification
        if plan is None:
            return report

        def remaining() -> float:
            return deadline_at - self._monotonic()

        def staged_scope_is_intact() -> tuple[bool, bool]:
            try:
                source_unchanged = (
                    verify_source_snapshot_for_handle(handle, request.source_path) == source_sha256
                    and repository_identity_for_handle(handle) == identity
                )
                candidate = manager.read_access(handle).read_bytes(
                    request.source_path,
                    max_bytes=16_384,
                )
                source_matches_candidate = (
                    hashlib.sha256(candidate.content).hexdigest() == staged_source_sha256
                )
                changes = manager.check_integrity(handle).changes
                workspace_scope_intact = bool(changes) and all(
                    change.kind.value == "modified" and change.path == request.source_path
                    for change in changes
                )
                return source_unchanged, source_matches_candidate and workspace_scope_intact
            except (OSError, WorkspaceError, PatchApprovalError, ValueError):
                return False, False

        def cancelled_report(checks: tuple[VerificationCheck, ...] = ()) -> WorkflowReport:
            self.grant_authority.invalidate(run_id)
            return report.model_copy(
                update={
                    "status": "cancelled",
                    "reason": "cancelled",
                    "failure_code": "cancelled",
                    "verification": "cancelled",
                    "verification_checks": checks,
                    "verified": False,
                }
            )

        if remaining() <= 0:
            return _verification_timeout_report(report)

        config = SandboxConfig(plan.image)
        source_unchanged, staged_scope_ok = staged_scope_is_intact()
        if not source_unchanged or not staged_scope_ok:
            return report.model_copy(
                update={
                    "verification": "incomplete",
                    "verified": False,
                    "source_unchanged": source_unchanged,
                    "reason": "staged_candidate_changed",
                    "failure_code": "staged_candidate_changed",
                }
            )
        readiness_remaining = remaining()
        try:
            readiness = await asyncio.wait_for(
                self._readiness_probe(config, handle.staging_root, DockerContext.ROOTLESS),
                timeout=min(30.0, readiness_remaining),
            )
        except asyncio.CancelledError:
            return cancelled_report()
        except TimeoutError:
            return _readiness_timeout_report(report, remaining())
        except Exception:
            return report.model_copy(
                update={
                    "verification": "sandbox_unavailable",
                    "verified": False,
                    "reason": "sandbox_unavailable",
                    "failure_code": "sandbox_unavailable",
                }
            )

        if remaining() <= 0:
            return _verification_timeout_report(report)
        expected_digest = plan.image.split("@", maxsplit=1)[1]
        if (
            not isinstance(readiness, DockerReadiness)
            or readiness.status is not ReadinessStatus.READY
        ):
            return report.model_copy(
                update={
                    "verification": "sandbox_unavailable",
                    "verified": False,
                    "reason": "sandbox_unavailable",
                    "failure_code": "sandbox_unavailable",
                }
            )
        if readiness.image_digest != expected_digest:
            return report.model_copy(
                update={
                    "verification": "sandbox_unavailable",
                    "verified": False,
                    "reason": "image_digest_mismatch",
                    "failure_code": "image_digest_mismatch",
                }
            )
        if remaining() <= 0:
            return _verification_timeout_report(report)
        source_unchanged, staged_scope_ok = staged_scope_is_intact()
        if not source_unchanged or not staged_scope_ok:
            return report.model_copy(
                update={
                    "verification": "incomplete",
                    "verified": False,
                    "source_unchanged": source_unchanged,
                    "reason": "staged_candidate_changed",
                    "failure_code": "staged_candidate_changed",
                }
            )

        authorization = AuthorizationContext(
            run_id=str(run_id),
            workspace_root=handle.staging_root,
            workspace=ExecutionWorkspace.SANDBOX,
            workspace_identity=workspace_identity_for_handle(handle),
            allowed_capabilities=frozenset({Capability.SANDBOXED_TEST_EXECUTION}),
        )
        try:
            backend = self._sandbox_backend_factory(DockerContext.ROOTLESS)
            runner = SandboxRunner(
                manager,
                handle,
                authorization,
                config,
                backend,
            )
        except Exception:
            return report.model_copy(
                update={
                    "verification": "sandbox_unavailable",
                    "verified": False,
                    "reason": "sandbox_unavailable",
                    "failure_code": "sandbox_unavailable",
                }
            )
        checks: list[ExecutionResult] = []
        expected_workspace_sha256: str | None = None
        commands = (
            SandboxRequest(VerificationCommand.PYTHON_SYNTAX, (request.source_path,)),
            SandboxRequest(VerificationCommand.PYTEST, plan.test_paths),
        )
        for command in commands:
            allowance = remaining()
            if allowance <= 0:
                return _verification_timeout_report(
                    report,
                    tuple(_verification_check(item, staged_source_sha256) for item in checks),
                )
            try:
                candidate_source = manager.read_access(handle).read_bytes(
                    request.source_path,
                    max_bytes=16_384,
                )
                source_matches_candidate = (
                    hashlib.sha256(candidate_source.content).hexdigest() == staged_source_sha256
                )
                changes_before = manager.check_integrity(handle).changes
                workspace_scope_intact = bool(changes_before) and all(
                    change.kind.value == "modified" and change.path == request.source_path
                    for change in changes_before
                )
                expected_workspace_sha256 = runner.workspace_sha256()
            except (OSError, WorkspaceError, PatchApprovalError, ValueError):
                source_matches_candidate = False
                workspace_scope_intact = False
                expected_workspace_sha256 = None
            if not source_matches_candidate or not workspace_scope_intact:
                return report.model_copy(
                    update={
                        "verification": "incomplete",
                        "verified": False,
                        "reason": "staged_candidate_changed",
                        "failure_code": "staged_candidate_changed",
                    }
                )
            if expected_workspace_sha256 is None:
                return report.model_copy(
                    update={
                        "verification": "incomplete",
                        "verified": False,
                        "reason": "workspace_integrity_failure",
                        "failure_code": "workspace_integrity_failure",
                    }
                )
            try:
                result = await asyncio.wait_for(
                    runner.run(
                        command,
                        timeout_seconds=min(runner.limits.timeout_seconds, allowance),
                    ),
                    timeout=allowance,
                )
            except asyncio.CancelledError:
                return cancelled_report(
                    tuple(_verification_check(item, staged_source_sha256) for item in checks)
                )
            except TimeoutError:
                return _verification_timeout_report(
                    report,
                    tuple(_verification_check(item, staged_source_sha256) for item in checks),
                )
            except Exception:
                prior = tuple(_verification_check(item, staged_source_sha256) for item in checks)
                return report.model_copy(
                    update={
                        "verification": "incomplete",
                        "verification_checks": prior,
                        "verified": False,
                        "reason": "verification_incomplete",
                        "failure_code": "verification_incomplete",
                    }
                )
            checks.append(result)
            if remaining() <= 0:
                return _verification_timeout_report(
                    report,
                    tuple(_verification_check(item, staged_source_sha256) for item in checks),
                )
            try:
                source_unchanged = (
                    verify_source_snapshot_for_handle(handle, request.source_path) == source_sha256
                    and repository_identity_for_handle(handle) == identity
                )
                changes = manager.check_integrity(handle).changes
                workspace_scope_intact = bool(changes) and all(
                    change.kind.value == "modified" and change.path == request.source_path
                    for change in changes
                )
                candidate_source = manager.read_access(handle).read_bytes(
                    request.source_path,
                    max_bytes=16_384,
                )
                source_matches_candidate = (
                    hashlib.sha256(candidate_source.content).hexdigest() == staged_source_sha256
                )
                workspace_matches = (
                    result.workspace_sha256 == expected_workspace_sha256
                    and runner.workspace_sha256() == expected_workspace_sha256
                )
            except (OSError, WorkspaceError, PatchApprovalError):
                source_unchanged = False
                workspace_scope_intact = False
                source_matches_candidate = False
                workspace_matches = False
            if (
                not source_unchanged
                or not workspace_scope_intact
                or not source_matches_candidate
                or not workspace_matches
            ):
                return report.model_copy(
                    update={
                        "verification": "incomplete",
                        "verification_checks": tuple(
                            _verification_check(item, staged_source_sha256) for item in checks
                        ),
                        "verified": False,
                        "source_unchanged": source_unchanged,
                        "status": "staging_failed",
                        "reason": "workspace_integrity_failure",
                        "failure_code": "workspace_integrity_failure",
                    }
                )
            if result.status is not ExecutionStatus.PASSED:
                status: VerificationStatus = (
                    "failed"
                    if result.status is ExecutionStatus.COMMAND_FAILED
                    else "timed_out"
                    if result.status is ExecutionStatus.TIMED_OUT
                    else "cancelled"
                    if result.status is ExecutionStatus.CANCELLED
                    else "incomplete"
                )
                return report.model_copy(
                    update={
                        "verification": status,
                        "verification_checks": tuple(
                            _verification_check(item, staged_source_sha256) for item in checks
                        ),
                        "verified": False,
                        "reason": "verification_failed"
                        if status == "failed"
                        else "verification_incomplete",
                        "failure_code": "verification_failed"
                        if status == "failed"
                        else "verification_incomplete",
                    }
                )

        try:
            source_unchanged = (
                verify_source_snapshot_for_handle(handle, request.source_path) == source_sha256
                and repository_identity_for_handle(handle) == identity
            )
            changes = manager.check_integrity(handle).changes
            integrity_clean = bool(changes) and all(
                change.kind.value == "modified" and change.path == request.source_path
                for change in changes
            )
            candidate_source = manager.read_access(handle).read_bytes(
                request.source_path,
                max_bytes=16_384,
            )
            source_matches_candidate = (
                hashlib.sha256(candidate_source.content).hexdigest() == staged_source_sha256
            )
            workspace_matches = (
                checks[0].workspace_sha256 == expected_workspace_sha256
                and runner.workspace_sha256() == expected_workspace_sha256
            )
        except (OSError, WorkspaceError, PatchApprovalError):
            source_unchanged = False
            integrity_clean = False
            source_matches_candidate = False
            workspace_matches = False
        if (
            not source_unchanged
            or not integrity_clean
            or not source_matches_candidate
            or not workspace_matches
        ):
            return report.model_copy(
                update={
                    "verification": "incomplete",
                    "verification_checks": tuple(
                        _verification_check(item, staged_source_sha256) for item in checks
                    ),
                    "verified": False,
                    "source_unchanged": source_unchanged,
                    "status": "staging_failed",
                    "reason": "workspace_integrity_failure",
                    "failure_code": "workspace_integrity_failure",
                }
            )

        if remaining() <= 0:
            return _verification_timeout_report(
                report,
                tuple(_verification_check(item, staged_source_sha256) for item in checks),
            )
        if expected_workspace_sha256 is None:
            return report.model_copy(
                update={
                    "verification": "incomplete",
                    "verification_checks": tuple(
                        _verification_check(item, staged_source_sha256) for item in checks
                    ),
                    "verified": False,
                    "reason": "workspace_integrity_failure",
                    "failure_code": "workspace_integrity_failure",
                }
            )
        complete = verification_evidence_complete(
            tuple(checks),
            trusted_real_backend=runner.is_trusted_real_backend,
            expected_image_digest=runner.image_digest,
            expected_workspace_sha256=expected_workspace_sha256,
        )
        if not complete:
            return report.model_copy(
                update={
                    "verification": "incomplete",
                    "verification_checks": tuple(
                        _verification_check(item, staged_source_sha256) for item in checks
                    ),
                    "verified": False,
                    "reason": "verification_evidence_incomplete",
                    "failure_code": "verification_evidence_incomplete",
                }
            )
        completed = report.model_copy(
            update={
                "verification": "passed",
                "verification_checks": tuple(
                    _verification_check(item, staged_source_sha256) for item in checks
                ),
                "verified": True,
                "reason": "verification_passed",
                "failure_code": None,
            }
        )
        if remaining() <= 0:
            return _verification_timeout_report(
                completed,
                tuple(_verification_check(item, staged_source_sha256) for item in checks),
            )
        return completed

    def prepare(self, request: WorkflowRequest) -> WorkflowReport:
        run_id = self._run_id()
        if request.mode == "execute":
            return self._prepare_execution(request, run_id)

        reason: Literal["scope_preview", "execution_unavailable", "preflight_failed"] = (
            "preflight_failed"
        )
        identity = None
        try:
            with self._workspace() as manager:
                handle = manager.prepare(request.repository)
                identity = repository_identity_for_handle(handle)
                paths = {entry.path for entry in handle.baseline.files}
                if request.source_path in paths and (
                    not request.verification or set(request.verification.test_paths) <= paths
                ):
                    reason = "scope_preview"
        except (OSError, WorkspaceError, PatchApprovalError):
            reason = "preflight_failed"
        return WorkflowReport(
            max_requests=request.max_requests,
            max_input_tokens=request.max_input_tokens,
            max_output_tokens=request.max_output_tokens,
            max_repairs=request.max_repairs,
            repair_enabled=request.repair_enabled,
            max_wall_seconds=request.max_wall_seconds,
            run_id=run_id,
            repository_identity=identity,
            task_sha256=hashlib.sha256(request.task.encode()).hexdigest(),
            mode=request.mode,
            status="dry_run" if reason == "scope_preview" else "blocked",
            reason=reason,
            source_path=request.source_path,
            provider=request.provider,
            model=request.model,
            verification="not_requested" if request.verification is None else "not_run",
        )

    async def execute_injected(
        self,
        request: WorkflowRequest,
        *,
        provider_factory: InjectedProviderFactory | None = None,
    ) -> WorkflowReport:
        """Run a consent-bound injected provider proposal; production CLI never calls this."""
        run_id = self._run_id()
        if (
            request.mode != "execute"
            or request.provider != "openai"
            or request.model is None
            or request.max_wall_seconds > 180
        ):
            return self._blocked_report(request, run_id, "execution_unavailable", "not_requested")
        if provider_factory is None:
            return self._blocked_report(request, run_id, "execution_unavailable", "not_requested")
        if self._consent_presenter is None:
            return self._blocked_report(request, run_id, "approval_unavailable", "unavailable")

        started = self._monotonic()
        deadline_at = started + request.max_wall_seconds
        identity: str | None = None
        handle: WorkspaceHandle | None = None
        provider: _RunBoundInjectedProvider | None = None
        provider_factory_started = False
        consent_status: ConsentStatus = "not_requested"

        def report(
            status: WorkflowStatus,
            reason: str,
            *,
            proposal_status: Literal["not_run", "proposed", "rejected"] = "not_run",
            staging: Literal["not_run", "staged", "failed", "partial"] = "not_run",
            provider_request_count: int = 0,
            repair_attempts: int = 0,
            final_candidate_sha256: str | None = None,
            container_cleanup: Literal["not_run", "removed", "failed"] = "not_run",
            usage_status: Literal["not_run", "known", "unknown"] = "not_run",
            input_tokens: int | None = None,
            output_tokens: int | None = None,
            source_unchanged: bool | None = None,
            verification: VerificationStatus | None = None,
            verified: bool | None = None,
            verification_checks: tuple[VerificationCheck, ...] = (),
            patch_diff: str | None = None,
            diff_trust: Literal["untrusted_model_generated"] | None = None,
            failure_code: str | None = None,
            warnings: tuple[
                Literal["verification_not_performed", "diff_truncated", "diff_redacted"], ...
            ] = (),
        ) -> WorkflowReport:
            return WorkflowReport(
                max_requests=request.max_requests,
                max_input_tokens=request.max_input_tokens,
                max_output_tokens=request.max_output_tokens,
                max_repairs=request.max_repairs,
                repair_enabled=request.repair_enabled,
                repair_attempts=repair_attempts,
                max_wall_seconds=request.max_wall_seconds,
                run_id=run_id,
                repository_identity=identity,
                task_sha256=hashlib.sha256(request.task.encode()).hexdigest(),
                mode=request.mode,
                status=status,
                reason=reason,
                source_path=request.source_path,
                provider="openai",
                model=request.model,
                consent_status=consent_status,
                proposal_status=proposal_status,
                staging=staging,
                verification=verification
                or ("not_requested" if request.verification is None else "not_run"),
                verification_checks=verification_checks,
                verified=(verification == "passed") if verified is None else verified,
                final_candidate_sha256=final_candidate_sha256,
                container_cleanup=container_cleanup,
                provider_contacted=provider_request_count > 0,
                provider_request_count=provider_request_count,
                usage_status=usage_status,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                source_unchanged=source_unchanged,
                patch_diff=patch_diff,
                diff_trust=diff_trust,
                failure_code=failure_code,
                warnings=warnings,
            )

        try:
            with self._workspace() as manager:
                handle = manager.prepare(request.repository)
                identity = repository_identity_for_handle(handle)
                source = next(
                    (item for item in handle.baseline.files if item.path == request.source_path),
                    None,
                )
                if source is None:
                    return report("blocked", "preflight_failed")
                if request.verification is not None:
                    baseline_paths = {item.path for item in handle.baseline.files}
                    if not set(request.verification.test_paths) <= baseline_paths:
                        return report(
                            "blocked",
                            "verification_target_unavailable",
                            verification="sandbox_unavailable",
                            failure_code="verification_target_unavailable",
                        )
                    if self.approved_verification_image is None:
                        return report(
                            "blocked",
                            "approved_image_unavailable",
                            verification="sandbox_unavailable",
                            failure_code="approved_image_unavailable",
                        )
                    if request.verification.image != self.approved_verification_image:
                        return report(
                            "blocked",
                            "approved_image_mismatch",
                            verification="sandbox_unavailable",
                            failure_code="approved_image_mismatch",
                        )
                verify_source_snapshot_for_handle(handle, request.source_path)
                if self._monotonic() >= deadline_at:
                    consent_status = "not_requested"
                    return report(
                        "budget_exhausted",
                        "wall_time_deadline_exceeded",
                        source_unchanged=True,
                        failure_code="wall_time_deadline_exceeded",
                    )
                preview = build_consent_preview(
                    request,
                    run_id=run_id,
                    repository_identity=identity,
                    source_sha256=source.sha256,
                )
                decision = self._consent_presenter(preview)
                if not isinstance(decision, ConsentDecision):
                    decision = ConsentDecision.UNAVAILABLE
                if decision is not ConsentDecision.APPROVED:
                    denied = self._decision_report(request, run_id, identity, decision)
                    return denied.model_copy(update={"source_unchanged": True})
                consent_status = "approved"
                if self._monotonic() >= deadline_at:
                    return report(
                        "budget_exhausted",
                        "wall_time_deadline_exceeded",
                        source_unchanged=True,
                        failure_code="wall_time_deadline_exceeded",
                    )
                current_source = verify_source_snapshot_for_handle(handle, request.source_path)
                if (
                    current_source != source.sha256
                    or manager.check_integrity(handle).changes
                    or repository_identity_for_handle(handle) != identity
                ):
                    consent_status = "invalidated"
                    return report(
                        "blocked",
                        "consent_invalidated",
                        source_unchanged=current_source == source.sha256,
                        failure_code="consent_invalidated",
                    )
                self.grant_authority.issue(
                    request,
                    preview,
                    approval=decision,
                    run_id=run_id,
                    manager=manager,
                    handle=handle,
                )
                grant = self.grant_authority.grant_for_run(run_id)
                if grant is None:
                    consent_status = "invalidated"
                    return report(
                        "blocked",
                        "consent_invalidated",
                        source_unchanged=True,
                        failure_code="consent_invalidated",
                    )
                # Consumption is the final authorization check before injected session creation.
                self.grant_authority.validate_and_consume(
                    grant,
                    request,
                    run_id=run_id,
                    manager=manager,
                    handle=handle,
                )
                if self._monotonic() >= deadline_at:
                    return report(
                        "budget_exhausted",
                        "wall_time_deadline_exceeded",
                        source_unchanged=True,
                        failure_code="wall_time_deadline_exceeded",
                    )

                registry = create_readonly_tool_registry(allowed_names=("repo_read_text",))
                authorization = AuthorizationContext(
                    run_id=str(run_id),
                    workspace_root=handle.staging_root,
                    workspace=ExecutionWorkspace.STAGING,
                    workspace_identity=workspace_identity_for_handle(handle),
                    allowed_capabilities=frozenset(
                        {Capability.REPOSITORY_READ, Capability.STAGED_FILE_MODIFICATION}
                    ),
                )
                dispatcher = ReadOnlyToolDispatcher(
                    registry=registry,
                    policy_engine=DefaultPolicyEngine(registry),
                    authorization=authorization,
                    manager=manager,
                    handle=handle,
                    intelligence=RepositoryIntelligence(manager, handle),
                    limits=ToolDispatchLimits(
                        max_output_bytes=16_384,
                        max_result_items=10,
                        max_calls=1,
                        max_execution_seconds=5.0,
                    ),
                    allowed_paths=frozenset({request.source_path}),
                    monotonic=self._monotonic,
                )
                patch_limits = PatchLimits(
                    max_files=1,
                    max_file_bytes=16_384,
                    max_total_bytes=16_384,
                    max_changed_lines=2_000,
                    max_diff_bytes=32_768,
                    max_diff_lines=4_000,
                )
                stager = PatchStager(manager, handle, authorization, limits=patch_limits)
                sandbox_runner: SandboxRunner | None = None
                if request.verification is not None:
                    if self._monotonic() >= deadline_at:
                        return report(
                            "budget_exhausted",
                            "wall_time_deadline_exceeded",
                            source_unchanged=True,
                            failure_code="wall_time_deadline_exceeded",
                        )
                    sandbox_config = SandboxConfig(request.verification.image)
                    ready_source_sha256: str | None = None
                    readiness_remaining = deadline_at - self._monotonic()
                    try:
                        readiness = await asyncio.wait_for(
                            self._readiness_probe(
                                sandbox_config,
                                handle.staging_root,
                                DockerContext.ROOTLESS,
                            ),
                            timeout=min(30.0, readiness_remaining),
                        )
                    except asyncio.CancelledError:
                        raise
                    except TimeoutError:
                        return _readiness_timeout_report(
                            report(
                                "blocked",
                                "readiness_timeout",
                                verification="sandbox_unavailable",
                                source_unchanged=True,
                                failure_code="readiness_timeout",
                            ),
                            deadline_at - self._monotonic(),
                        )
                    except Exception:
                        return report(
                            "blocked",
                            "sandbox_unavailable",
                            verification="sandbox_unavailable",
                            source_unchanged=True,
                            failure_code="sandbox_unavailable",
                        )
                    if self._monotonic() >= deadline_at:
                        return _verification_timeout_report(
                            report(
                                "budget_exhausted",
                                "wall_time_deadline_exceeded",
                                source_unchanged=True,
                                failure_code="wall_time_deadline_exceeded",
                            )
                        )
                    expected_digest = request.verification.image.split("@", maxsplit=1)[1]
                    if (
                        not isinstance(readiness, DockerReadiness)
                        or readiness.status is not ReadinessStatus.READY
                        or readiness.image_digest != expected_digest
                    ):
                        return report(
                            "blocked",
                            "sandbox_unavailable",
                            verification="sandbox_unavailable",
                            source_unchanged=True,
                            failure_code=(
                                "image_digest_mismatch"
                                if isinstance(readiness, DockerReadiness)
                                and readiness.status is ReadinessStatus.READY
                                else "sandbox_unavailable"
                            ),
                        )
                    try:
                        ready_source_sha256 = verify_source_snapshot_for_handle(
                            handle, request.source_path
                        )
                        ready_source_intact = (
                            ready_source_sha256 == source.sha256
                            and repository_identity_for_handle(handle) == identity
                            and manager.check_integrity(handle).matches_baseline
                        )
                    except (OSError, WorkspaceError, PatchApprovalError):
                        ready_source_intact = False
                    if not ready_source_intact:
                        return report(
                            "blocked",
                            "workspace_integrity_failure",
                            verification="incomplete",
                            source_unchanged=ready_source_sha256 == source.sha256,
                            failure_code="workspace_integrity_failure",
                        )
                    sandbox_authorization = AuthorizationContext(
                        run_id=str(run_id),
                        workspace_root=handle.staging_root,
                        workspace=ExecutionWorkspace.SANDBOX,
                        workspace_identity=workspace_identity_for_handle(handle),
                        allowed_capabilities=frozenset({Capability.SANDBOXED_TEST_EXECUTION}),
                    )
                    try:
                        sandbox_runner = SandboxRunner(
                            manager,
                            handle,
                            sandbox_authorization,
                            sandbox_config,
                            self._sandbox_backend_factory(DockerContext.ROOTLESS),
                        )
                    except Exception:
                        return report(
                            "blocked",
                            "sandbox_unavailable",
                            verification="sandbox_unavailable",
                            source_unchanged=True,
                            failure_code="sandbox_unavailable",
                        )
                context = ProviderSessionContext(
                    run_id=run_id,
                    model=ModelIdentifier("openai", request.model),
                    workspace_binding=dispatcher.disclosure_binding,
                    source_path=request.source_path,
                    source_sha256=source.sha256,
                    max_requests=request.max_requests,
                    max_input_tokens=request.max_input_tokens,
                    max_output_tokens=request.max_output_tokens,
                    max_wall_seconds=request.max_wall_seconds,
                    max_repairs=request.max_repairs,
                    allow_verification_feedback=request.allow_verification_feedback,
                )
                if self._monotonic() >= deadline_at:
                    return _verification_timeout_report(
                        report(
                            "budget_exhausted",
                            "wall_time_deadline_exceeded",
                            source_unchanged=True,
                            verification="timed_out" if request.verification is not None else None,
                            failure_code="wall_time_deadline_exceeded",
                        ),
                        verification_requested=request.verification is not None,
                    )
                provider_factory_started = True
                async with provider_factory(context) as raw_provider:
                    if not _is_injected_provider(raw_provider):
                        return report(
                            "provider_failed",
                            "provider_failure",
                            source_unchanged=True,
                            failure_code="invalid_injected_provider",
                        )
                    provider = _RunBoundInjectedProvider(raw_provider, context)
                    if request.verification is not None:
                        if sandbox_runner is None:
                            raise RuntimeError("verification_runner_unavailable")
                        if self._monotonic() >= deadline_at:
                            return report(
                                "budget_exhausted",
                                "wall_time_deadline_exceeded",
                                source_unchanged=True,
                                failure_code="wall_time_deadline_exceeded",
                            )
                        loop_config = MultiStepConfig(
                            task=_proposal_task(request.task, request.source_path, source.sha256),
                            model=context.model,
                            run_id=run_id,
                            allow_repository_feedback=True,
                            require_complete_usage=True,
                            budget_limits=BudgetConfig(
                                max_model_requests=request.max_requests,
                                max_run_seconds=float(request.max_wall_seconds),
                                max_tool_calls_per_response=1,
                                max_total_tool_calls=request.max_requests,
                                max_repair_attempts=request.max_repairs,
                                max_reported_input_tokens=request.max_input_tokens,
                                max_reported_output_tokens=request.max_output_tokens,
                                deadline_at=deadline_at,
                            ),
                            request_timeout_seconds=min(30.0, float(request.max_wall_seconds)),
                            max_feedback_bytes=8_192,
                            max_conversation_bytes=65_536,
                        )
                        repair_limits = RepairLoopConfig(
                            allow_staged_writes=True,
                            verification_enabled=True,
                            repair_enabled=request.repair_enabled,
                            max_repair_attempts=request.max_repairs,
                            max_model_requests=request.max_requests,
                            max_tool_proposals=request.max_requests,
                            max_run_seconds=float(request.max_wall_seconds),
                            max_verification_seconds=float(request.max_wall_seconds),
                            request_timeout_seconds=min(30.0, float(request.max_wall_seconds)),
                            max_feedback_bytes=8_192,
                            max_input_tokens=request.max_input_tokens,
                            max_output_tokens=request.max_output_tokens,
                            max_generated_patch_bytes=16_384,
                            max_changed_lines=2_000,
                            test_paths=request.verification.test_paths,
                            allowed_modification_paths=(request.source_path,),
                            deadline_at=deadline_at,
                        )
                        disclosure = (
                            RepairDisclosureAuthorization(
                                run_id=run_id,
                                workspace_identity=workspace_identity_for_handle(handle),
                                allowed_paths=frozenset({request.source_path}),
                                allow_candidate_source=True,
                                allow_patch_disclosure=True,
                                allow_verification_output=True,
                                max_feedback_bytes=8_192,
                                verification_feedback_contract="safe-verification-v1",
                            )
                            if request.repair_enabled
                            else None
                        )
                        repair_result = await RepairLoopOrchestrator(
                            provider=provider,
                            registry=registry,
                            dispatcher=dispatcher,
                            manager=manager,
                            handle=handle,
                            stager=stager,
                            sandbox=sandbox_runner,
                            monotonic=self._monotonic,
                        ).run(
                            loop_config,
                            repair_limits,
                            disclosure_authorization=disclosure,
                        )
                        candidate_report = _repair_workflow_report(report, request, repair_result)
                        source_unchanged = (
                            verify_source_snapshot_for_handle(handle, request.source_path)
                            == source.sha256
                            and repository_identity_for_handle(handle) == identity
                        )
                        try:
                            integrity = stager.compare_to_baseline()
                            expected_changes = (
                                {request.source_path} if repair_result.candidate_count else set()
                            )
                            stage_integrity = (
                                not integrity.added_paths
                                and not integrity.deleted_paths
                                and set(integrity.changed_paths) == expected_changes
                            )
                        except (OSError, WorkspaceError, PatchApprovalError, ValueError):
                            source_unchanged = False
                            stage_integrity = False
                        if not source_unchanged:
                            candidate_report = candidate_report.model_copy(
                                update={
                                    "status": "provider_failed",
                                    "reason": "source_integrity_failure",
                                    "failure_code": "source_integrity_failure",
                                    "source_unchanged": False,
                                    "verified": False,
                                    "verification": "incomplete",
                                }
                            )
                        elif not stage_integrity:
                            candidate_report = candidate_report.model_copy(
                                update={
                                    "status": "staging_failed",
                                    "reason": "workspace_integrity_failure",
                                    "failure_code": "workspace_integrity_failure",
                                    "staging": "partial",
                                    "source_unchanged": True,
                                    "verified": False,
                                    "verification": "incomplete",
                                }
                            )
                        else:
                            candidate_report = candidate_report.model_copy(
                                update={"source_unchanged": True}
                            )
                        raise _WorkflowResultReady(candidate_report)
                    workflow = PatchProposalOrchestrator(
                        provider=provider,
                        registry=registry,
                        dispatcher=dispatcher,
                        manager=manager,
                        handle=handle,
                        stager=stager,
                        monotonic=self._monotonic,
                    )
                    config = MultiStepConfig(
                        task=_proposal_task(request.task, request.source_path, source.sha256),
                        model=context.model,
                        run_id=run_id,
                        allow_repository_feedback=True,
                        require_complete_usage=True,
                        budget_limits=BudgetConfig(
                            max_model_requests=request.max_requests,
                            max_run_seconds=float(request.max_wall_seconds),
                            max_tool_calls_per_response=1,
                            max_total_tool_calls=2,
                            max_repair_attempts=0,
                            max_reported_input_tokens=request.max_input_tokens,
                            max_reported_output_tokens=request.max_output_tokens,
                            deadline_at=deadline_at,
                        ),
                        request_timeout_seconds=min(30.0, float(request.max_wall_seconds)),
                        max_feedback_bytes=16_384,
                        max_conversation_bytes=65_536,
                        max_events=64,
                        max_event_bytes=16_384,
                    )
                    if self._monotonic() >= deadline_at:
                        return report(
                            "budget_exhausted",
                            "wall_time_deadline_exceeded",
                            source_unchanged=True,
                            failure_code="wall_time_deadline_exceeded",
                        )
                    try:
                        result = await workflow.run(
                            config,
                            allow_staged_writes=True,
                            max_generated_patch_bytes=16_384,
                            max_changed_lines=2_000,
                            allowed_paths=(request.source_path,),
                        )
                    except MultiStepRunCancelled as cancelled:
                        result = PatchProposalWorkflowResult(
                            cancelled.result,
                            PatchProposalStatus.CANCELLED,
                            cancelled=True,
                        )
                    candidate_report = _proposal_workflow_report(
                        report,
                        request,
                        result,
                    )
                    try:
                        source_unchanged = (
                            verify_source_snapshot_for_handle(handle, request.source_path)
                            == source.sha256
                            and repository_identity_for_handle(handle) == identity
                        )
                        comparison = stager.compare_to_baseline()
                        expected_changes = (
                            {item.path for item in result.staging.applied}
                            if result.staging is not None
                            else set()
                        )
                        stage_integrity = (
                            not comparison.added_paths
                            and not comparison.deleted_paths
                            and set(comparison.changed_paths) == expected_changes
                            and expected_changes <= {request.source_path}
                        )
                    except (OSError, WorkspaceError, PatchApprovalError, ValueError):
                        source_unchanged = False
                        stage_integrity = False
                    if not source_unchanged:
                        return candidate_report.model_copy(
                            update={
                                "status": "provider_failed",
                                "reason": "source_integrity_failure",
                                "failure_code": "source_integrity_failure",
                                "source_unchanged": False,
                            }
                        )
                    if not stage_integrity:
                        return candidate_report.model_copy(
                            update={
                                "status": "staging_failed",
                                "reason": "workspace_integrity_failure",
                                "failure_code": "workspace_integrity_failure",
                                "staging": "partial",
                                "source_unchanged": True,
                            }
                        )
                    candidate_report = candidate_report.model_copy(
                        update={"source_unchanged": True}
                    )
                    if request.verification is not None and candidate_report.staging == "staged":
                        staged_changes = () if result.staging is None else result.staging.applied
                        if (
                            len(staged_changes) != 1
                            or staged_changes[0].path != request.source_path
                        ):
                            candidate_report = candidate_report.model_copy(
                                update={
                                    "verification": "incomplete",
                                    "verified": False,
                                    "reason": "staged_candidate_changed",
                                    "failure_code": "staged_candidate_changed",
                                }
                            )
                            raise _WorkflowResultReady(candidate_report)
                        candidate_report = await self._verify_staged_candidate(
                            request=request,
                            report=candidate_report,
                            manager=manager,
                            handle=handle,
                            run_id=run_id,
                            identity=identity,
                            source_sha256=source.sha256,
                            staged_source_sha256=staged_changes[0].after_sha256,
                            deadline_at=deadline_at,
                        )
                    raise _WorkflowResultReady(candidate_report)
        except _WorkflowResultReady as completed:
            if self._monotonic() >= deadline_at:
                return _verification_timeout_report(
                    completed.report,
                    completed.report.verification_checks,
                    verification_requested=request.verification is not None,
                )
            return _finalize_verification_report(
                completed.report,
                verification_requested=request.verification is not None,
            )
        except KeyboardInterrupt:
            self.grant_authority.invalidate(run_id)
            raise
        except asyncio.CancelledError:
            self.grant_authority.invalidate(run_id)
            count = 0 if provider is None else provider.request_count
            return report(
                "cancelled",
                "cancelled",
                provider_request_count=count,
                usage_status="unknown" if count else "not_run",
                source_unchanged=(
                    _source_snapshot_unchanged(handle, request.source_path, identity)
                    if handle is not None
                    else None
                ),
                failure_code="cancelled",
                verification="cancelled" if request.verification is not None else None,
            )
        except ConsentGrantError as error:
            self.grant_authority.invalidate(run_id)
            consent_status = "invalidated"
            return report(
                "blocked",
                "consent_invalidated",
                source_unchanged=(
                    _source_snapshot_unchanged(handle, request.source_path, identity)
                    if handle is not None
                    else None
                ),
                failure_code=error.reason,
            )
        except (OSError, WorkspaceError, PatchApprovalError):
            self.grant_authority.invalidate(run_id)
            return report(
                "blocked" if provider is None else "staging_failed",
                "preflight_failed" if provider is None else "patch_staging_failed",
                provider_request_count=0 if provider is None else provider.request_count,
                usage_status="not_run"
                if provider is None or provider.request_count == 0
                else "unknown",
                source_unchanged=(
                    _source_snapshot_unchanged(handle, request.source_path, identity)
                    if handle is not None
                    else None
                ),
                failure_code="workspace_failure",
            )
        except Exception:
            self.grant_authority.invalidate(run_id)
            count = 0 if provider is None else provider.request_count
            return report(
                "provider_failed" if provider_factory_started else "blocked",
                "provider_failure" if provider_factory_started else "preflight_failed",
                provider_request_count=count,
                usage_status="unknown" if count else "not_run",
                source_unchanged=(
                    _source_snapshot_unchanged(handle, request.source_path, identity)
                    if handle is not None
                    else None
                ),
                failure_code="internal_error",
            )

    def _prepare_execution(self, request: WorkflowRequest, run_id: UUID) -> WorkflowReport:
        if self._consent_presenter is None:
            return self._blocked_report(request, run_id, "approval_unavailable", "unavailable")
        grant_issued = False
        approved_report: WorkflowReport | None = None
        try:
            with self._workspace() as manager:
                handle = manager.prepare(request.repository)
                identity = repository_identity_for_handle(handle)
                source = next(
                    (entry for entry in handle.baseline.files if entry.path == request.source_path),
                    None,
                )
                if source is None:
                    return self._blocked_report(
                        request, run_id, "preflight_failed", "not_requested", identity
                    )
                preview = build_consent_preview(
                    request,
                    run_id=run_id,
                    repository_identity=identity,
                    source_sha256=source.sha256,
                )
                verify_source_snapshot_for_handle(handle, request.source_path)
                decision = self._consent_presenter(preview)
                if not isinstance(decision, ConsentDecision):
                    decision = ConsentDecision.UNAVAILABLE
                if decision is not ConsentDecision.APPROVED:
                    return self._decision_report(request, run_id, identity, decision)
                try:
                    current_source_sha256 = verify_source_snapshot_for_handle(
                        handle, request.source_path
                    )
                    workspace_stale = bool(manager.check_integrity(handle).changes)
                    repository_changed = repository_identity_for_handle(handle) != identity
                except (OSError, WorkspaceError, PatchApprovalError):
                    workspace_stale = True
                    repository_changed = True
                    current_source_sha256 = ""
                if workspace_stale or repository_changed or current_source_sha256 != source.sha256:
                    return self._blocked_report(
                        request, run_id, "consent_invalidated", "invalidated", identity
                    )
                self.grant_authority.issue(
                    request,
                    preview,
                    approval=decision,
                    run_id=run_id,
                    manager=manager,
                    handle=handle,
                )
                grant_issued = True
                approved_report = self._blocked_report(
                    request, run_id, "execution_unavailable", "approved", identity
                )
        except KeyboardInterrupt:
            self.grant_authority.invalidate(run_id)
            raise
        except ConsentGrantError:
            if grant_issued:
                self.grant_authority.invalidate(run_id)
            return self._blocked_report(request, run_id, "consent_invalidated", "invalidated")
        except (OSError, WorkspaceError, PatchApprovalError):
            if grant_issued:
                self.grant_authority.invalidate(run_id)
            return self._blocked_report(request, run_id, "preflight_failed", "not_requested")
        if grant_issued:
            self.grant_authority.invalidate(run_id)
        if approved_report is None:
            return self._blocked_report(request, run_id, "preflight_failed", "not_requested")
        return approved_report

    @staticmethod
    def _decision_report(
        request: WorkflowRequest,
        run_id: UUID,
        identity: str,
        decision: ConsentDecision,
    ) -> WorkflowReport:
        reason_by_decision: dict[ConsentDecision, tuple[WorkflowReason, ConsentStatus]] = {
            ConsentDecision.DENIED: ("consent_denied", "denied"),
            ConsentDecision.UNAVAILABLE: ("approval_unavailable", "unavailable"),
            ConsentDecision.TIMED_OUT: ("consent_timeout", "timed_out"),
            ConsentDecision.INTERRUPTED: ("consent_interrupted", "interrupted"),
            ConsentDecision.APPROVED: ("execution_unavailable", "approved"),
        }
        reason, consent_status = reason_by_decision[decision]
        report = WorkflowFacade._blocked_report(request, run_id, reason, consent_status, identity)
        return (
            report.model_copy(update={"status": "cancelled"})
            if decision is ConsentDecision.INTERRUPTED
            else report
        )

    @staticmethod
    def _blocked_report(
        request: WorkflowRequest,
        run_id: UUID,
        reason: WorkflowReason,
        consent_status: ConsentStatus,
        identity: str | None = None,
    ) -> WorkflowReport:
        return WorkflowReport(
            max_requests=request.max_requests,
            max_input_tokens=request.max_input_tokens,
            max_output_tokens=request.max_output_tokens,
            max_repairs=request.max_repairs,
            repair_enabled=request.repair_enabled,
            max_wall_seconds=request.max_wall_seconds,
            run_id=run_id,
            repository_identity=identity,
            task_sha256=hashlib.sha256(request.task.encode()).hexdigest(),
            mode=request.mode,
            status="blocked",
            reason=reason,
            source_path=request.source_path,
            provider=request.provider,
            model=request.model,
            consent_status=consent_status,
            verification="not_requested" if request.verification is None else "not_run",
        )
