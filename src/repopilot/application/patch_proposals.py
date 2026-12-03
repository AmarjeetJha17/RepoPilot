"""Trusted application workflow for validating and optionally staging one model proposal."""

from __future__ import annotations

import asyncio
import difflib
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from repopilot.agent.multistep import (
    MultiStepAgentOrchestrator,
    MultiStepConfig,
    MultiStepRunResult,
)
from repopilot.application.patch_staging import PatchStager
from repopilot.providers.base import ModelProvider, ProviderFailureCode, ToolCallFailureCode
from repopilot.sandbox.patches import (
    DiffPreview,
    FileChangeSummary,
    PatchFailure,
    PatchStagingResult,
    PatchStagingStatus,
    PatchValidationResult,
)
from repopilot.sandbox.workspace import WorkspaceHandle, WorkspaceManager
from repopilot.tools import ToolRegistry
from repopilot.tools.dispatcher import ReadOnlyToolDispatcher
from repopilot.tools.proposals import create_patch_proposal_registry


class PatchProposalStatus(StrEnum):
    """Proposal workflow result without implying independent verification."""

    NO_PROPOSAL = "no_proposal"
    INVALID_PROPOSAL = "invalid_proposal"
    PROPOSAL_ONLY = "proposal_only"
    STAGED = "staged"
    PARTIAL = "partial"
    STAGING_FAILED = "staging_failed"
    CANCELLED = "cancelled"


class PatchProposalWorkflowError(ValueError):
    """Safe failure raised before provider use when trusted bindings do not match."""

    def __init__(self, reason: PatchFailure) -> None:
        self.reason = reason
        super().__init__(reason.value)


@dataclass(frozen=True, slots=True)
class PatchProposalWorkflowResult:
    """Safe staging metadata; proposal content remains only in the in-memory run result."""

    run: MultiStepRunResult
    status: PatchProposalStatus
    staging: PatchStagingResult | None = None
    diff: DiffPreview | None = None
    diff_trust: str | None = None
    failure_code: str | None = None
    cancelled: bool = False

    @property
    def changed_files(self) -> tuple[FileChangeSummary, ...]:
        """Return relative paths and before/after digests, never replacement bytes."""
        return () if self.staging is None else self.staging.applied


class PatchProposalOrchestrator:
    """Run bounded inspection/proposal and let trusted application code decide to stage."""

    def __init__(
        self,
        *,
        provider: ModelProvider,
        registry: ToolRegistry,
        dispatcher: ReadOnlyToolDispatcher,
        manager: WorkspaceManager,
        handle: WorkspaceHandle,
        stager: PatchStager,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._dispatcher = dispatcher
        self._manager = manager
        self._handle = handle
        self._stager = stager
        self._monotonic = monotonic
        self._agent = MultiStepAgentOrchestrator(
            provider=provider,
            registry=registry,
            dispatcher=dispatcher,
            proposal_registry=create_patch_proposal_registry(),
            monotonic=monotonic,
        )

    async def run(
        self,
        config: MultiStepConfig,
        *,
        allow_staged_writes: bool = False,
        max_generated_patch_bytes: int | None = None,
        max_changed_lines: int | None = None,
        allowed_paths: tuple[str, ...] | None = None,
    ) -> PatchProposalWorkflowResult:
        """Validate a proposed replacement and stage it only after trusted opt-in."""
        if not isinstance(allow_staged_writes, bool):
            raise TypeError("Staged-write permission must be a boolean.")
        if max_generated_patch_bytes is not None and (
            type(max_generated_patch_bytes) is not int
            or not 1
            <= max_generated_patch_bytes
            <= getattr(getattr(self._stager, "limits", None), "max_file_bytes", 1_000_000)
        ):
            raise ValueError("Generated patch byte limit is outside trusted staging limits.")
        if max_changed_lines is not None and (
            type(max_changed_lines) is not int or not 1 <= max_changed_lines <= 20_000
        ):
            raise ValueError("Changed-line limit is outside trusted application limits.")
        if allowed_paths is not None and (
            not isinstance(allowed_paths, tuple)
            or not allowed_paths
            or len(allowed_paths) != len(set(allowed_paths))
            or any(
                not isinstance(path, str)
                or not path.startswith("src/")
                or not path.endswith(".py")
                or "\\" in path
                or ":" in path
                or "\x00" in path
                or any(part in {"", ".", ".."} for part in path.split("/"))
                for path in allowed_paths
            )
        ):
            raise ValueError("Modification allowlist must contain normalized src Python paths.")
        if not self._dispatcher.is_bound_to(
            self._manager, self._handle, config.run_id
        ) or not self._stager.is_bound_to_run(self._manager, self._handle, str(config.run_id)):
            raise PatchProposalWorkflowError(PatchFailure.WORKSPACE_MISMATCH)
        try:
            integrity = self._stager.compare_to_baseline()
        except Exception as error:
            raise PatchProposalWorkflowError(PatchFailure.WORKSPACE_MISMATCH) from error
        if integrity.changed_paths or integrity.added_paths or integrity.deleted_paths:
            raise PatchProposalWorkflowError(PatchFailure.WORKSPACE_MISMATCH)

        workflow_started = self._monotonic()
        run = await self._agent.run(config)
        proposal = run.patch_proposal
        if proposal is None:
            final_reason = run.run.transition_history[-1].reason_code
            tool_failure_codes = {item.value for item in ToolCallFailureCode}
            provider_failure_codes = {item.value for item in ProviderFailureCode}
            outcome_codes = {
                "text_response": "plain_text_response",
                "incomplete_response": "incomplete_response",
                "invalid_tool_call": (
                    final_reason
                    if final_reason in tool_failure_codes
                    else ToolCallFailureCode.MALFORMED_ARGUMENTS.value
                ),
                "continuation_unsupported": (
                    final_reason
                    if final_reason
                    in {
                        *tool_failure_codes,
                        "reported_token_limit_exceeded",
                        "output_token_budget_exhausted",
                        "input_token_budget_exceeded",
                        "repository_feedback_disabled",
                    }
                    else ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value
                ),
                "provider_error": (
                    final_reason
                    if final_reason in (tool_failure_codes | provider_failure_codes)
                    else run.error_code.value
                    if run.error_code is not None
                    else "provider_failure"
                ),
                "limit_exceeded": (run.run.transition_history[-1].reason_code or "no_proposal"),
            }
            return PatchProposalWorkflowResult(
                run,
                PatchProposalStatus.NO_PROPOSAL,
                failure_code=outcome_codes.get(run.outcome.value, "no_proposal"),
            )
        workflow_elapsed = self._monotonic() - workflow_started
        remaining = config.budget_limits.max_run_seconds - workflow_elapsed
        if config.budget_limits.deadline_at is not None:
            remaining = min(remaining, config.budget_limits.deadline_at - self._monotonic())
        if remaining <= 0:
            return PatchProposalWorkflowResult(
                run,
                PatchProposalStatus.PARTIAL,
                failure_code="wall_time_deadline_exceeded",
            )
        baseline_hashes = {item.path: item.sha256 for item in self._handle.baseline.files}
        if any(
            baseline_hashes.get(replacement.path) != replacement.expected_sha256
            for replacement in proposal.replacements
        ):
            return PatchProposalWorkflowResult(
                run,
                PatchProposalStatus.INVALID_PROPOSAL,
                PatchStagingResult(PatchStagingStatus.FAILED, reason=PatchFailure.SOURCE_CHANGED),
                failure_code=PatchFailure.SOURCE_CHANGED.value,
            )
        if allowed_paths is not None and any(
            replacement.path not in allowed_paths for replacement in proposal.replacements
        ):
            reason = PatchFailure.PATH_NOT_ELIGIBLE
            return PatchProposalWorkflowResult(
                run,
                PatchProposalStatus.INVALID_PROPOSAL,
                PatchStagingResult(PatchStagingStatus.FAILED, reason=reason),
                failure_code=ToolCallFailureCode.DISALLOWED_SOURCE_PATH.value,
            )
        validation = self._stager.validate_proposal(proposal)
        if validation.valid and max_generated_patch_bytes is not None:
            replacement_bytes = len(proposal.replacements[0].content.encode("utf-8"))
            if replacement_bytes > max_generated_patch_bytes:
                validation = type(validation)(False, PatchFailure.LIMIT_EXCEEDED)
        if validation.valid and max_changed_lines is not None:
            replacement = proposal.replacements[0]
            baseline = self._manager.baseline_content(self._handle, replacement.path)
            before = baseline.decode("utf-8", errors="strict").splitlines()
            after = replacement.content.splitlines()
            matcher = difflib.SequenceMatcher(a=before, b=after)
            changed_lines = sum(
                (old_end - old_start) + (new_end - new_start)
                for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes()
                if tag != "equal"
            )
            if changed_lines > max_changed_lines:
                validation = type(validation)(False, PatchFailure.LIMIT_EXCEEDED)
        if not isinstance(validation, PatchValidationResult) or not validation.valid:
            reason = (
                validation.reason or PatchFailure.INVALID_PROPOSAL
                if isinstance(validation, PatchValidationResult)
                else PatchFailure.INVALID_PROPOSAL
            )
            return PatchProposalWorkflowResult(
                run,
                PatchProposalStatus.INVALID_PROPOSAL,
                PatchStagingResult(PatchStagingStatus.FAILED, reason=reason),
                failure_code=reason.value,
            )
        if not allow_staged_writes:
            return PatchProposalWorkflowResult(run, PatchProposalStatus.PROPOSAL_ONLY)
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            return PatchProposalWorkflowResult(run, PatchProposalStatus.CANCELLED, cancelled=True)

        remaining = config.budget_limits.max_run_seconds - (self._monotonic() - workflow_started)
        if config.budget_limits.deadline_at is not None:
            remaining = min(remaining, config.budget_limits.deadline_at - self._monotonic())
        if remaining <= 0:
            return PatchProposalWorkflowResult(
                run,
                PatchProposalStatus.PARTIAL,
                failure_code="wall_time_deadline_exceeded",
            )

        try:
            staging = self._stager.stage(proposal)
        except Exception:
            staging = PatchStagingResult(
                PatchStagingStatus.FAILED, reason=PatchFailure.STAGING_FAILED
            )
        cancelled = False
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            cancelled = True
        if staging.status is PatchStagingStatus.STAGED:
            status = PatchProposalStatus.STAGED
        elif staging.status is PatchStagingStatus.PARTIAL:
            status = PatchProposalStatus.PARTIAL
        else:
            status = PatchProposalStatus.STAGING_FAILED
        diff: DiffPreview | None = None
        failure_code = None if staging.reason is None else staging.reason.value
        if staging.applied:
            try:
                diff = self._stager.generate_diff()
            except Exception:
                failure_code = PatchFailure.STAGING_FAILED.value
        return PatchProposalWorkflowResult(
            run,
            status,
            staging,
            diff,
            "untrusted_model_generated" if diff is not None else None,
            failure_code,
            cancelled,
        )
