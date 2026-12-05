"""Apply one freshly verified and exactly approved staged Python replacement."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from uuid import UUID

from repopilot.agent.deadline import RunDeadline
from repopilot.application.patch_approval import (
    ApprovalOutcome,
    PatchApprovalService,
    repository_identity_for_handle,
)
from repopilot.application.patch_staging import PatchStager
from repopilot.application.repair_loop import RepairLoopResult
from repopilot.application.source_application import (
    ApplicationApprovalState,
    ApplicationDurabilityState,
    ApplicationMutationState,
    ApplicationVerificationState,
    SourceApplicationReport,
    SourceApplicationStatus,
    SourceIntegrityState,
)
from repopilot.application.source_identity import (
    SourceIdentitySnapshot,
    revalidate_source_identity,
)
from repopilot.application.source_writer import (
    SourceFileWriter,
    SourceWriteResult,
    _trusted_source_write_intent,
)
from repopilot.application.verification_evidence import (
    VerificationEvidenceError,
    VerifiedCandidateEvidence,
    current_workspace_sha256,
)
from repopilot.sandbox.docker_backend import DockerContext
from repopilot.sandbox.execution import SandboxRunner
from repopilot.sandbox.patches import (
    PatchProposal,
    PatchStagingResult,
    PatchStagingStatus,
)
from repopilot.sandbox.workspace import (
    WorkspaceCleanupState,
    WorkspaceError,
    WorkspaceHandle,
    WorkspaceManager,
    workspace_identity_for_handle,
)
from repopilot.security.approval import (
    ApprovalConsumptionState,
    ApprovalReasonCode,
    ReviewedPatchManifest,
)

_IMAGE_DIGEST = re.compile(r"^sha256:[a-f0-9]{64}$")


class VerifiedSourceApplicationService:
    """Application-only composition boundary for one verified, consented source write."""

    def __init__(
        self,
        *,
        manager: WorkspaceManager,
        handle: WorkspaceHandle,
        stager: PatchStager,
        approval_service: PatchApprovalService,
        writer: SourceFileWriter,
        sandbox: SandboxRunner,
        run_id: UUID,
        source_path: str,
        approved_image_digest: str,
        deadline: RunDeadline,
        is_cancelled: Callable[[], bool],
    ) -> None:
        self._manager = manager
        self._handle = handle
        self._stager = stager
        self._approval = approval_service
        self._writer = writer
        self._sandbox = sandbox
        self._run_id = run_id
        self._source_path = source_path
        self._approved_image_digest = approved_image_digest
        self._deadline = deadline
        self._is_cancelled = is_cancelled

    def apply_verified_candidate(
        self,
        *,
        operation_id: str,
        proposal: PatchProposal,
        staging_result: PatchStagingResult,
        verification_result: RepairLoopResult,
    ) -> SourceApplicationReport:
        """Require fresh evidence and consent, then invoke the bound writer once."""
        evidence: VerifiedCandidateEvidence | None = None
        snapshot: SourceIdentitySnapshot | None = None
        manifest: ReviewedPatchManifest | None = None
        approval_state = ApplicationApprovalState.NOT_REQUESTED

        try:
            initial_gate = self._preflight_reason(proposal, staging_result, verification_result)
        except Exception:
            initial_gate = "source_application_preflight_failed"
        if initial_gate is not None:
            verification_state = (
                ApplicationVerificationState.NOT_RUN
                if initial_gate in {"workflow_cancelled", "wall_time_deadline_exceeded"}
                else ApplicationVerificationState.INCOMPLETE
            )
            return self._rejected(initial_gate, verification=verification_state)

        try:
            candidate_revision = verification_result.attempts[-1].attempt
            candidate_sha = verification_result.final_candidate_sha256
            assert candidate_sha is not None
            evidence = VerifiedCandidateEvidence.capture(
                verification_result,
                self._sandbox,
                self._manager,
                self._handle,
                expected_candidate_sha256=candidate_sha,
                expected_candidate_revision=candidate_revision,
                expected_approved_image_digest=self._approved_image_digest,
            )
        except VerificationEvidenceError as error:
            return self._rejected(error.reason, verification=ApplicationVerificationState.FAILED)
        except Exception:
            return self._rejected(
                "verification_evidence_unavailable",
                verification=ApplicationVerificationState.FAILED,
            )

        try:
            snapshot = SourceIdentitySnapshot.capture(
                self._manager, self._handle, self._source_path
            )
        except Exception:
            return self._rejected(
                "source_identity_unavailable", verification=ApplicationVerificationState.FAILED
            )

        try:
            if not self._candidate_and_stage_match(proposal, staging_result, evidence):
                return self._rejected(
                    "candidate_changed", verification=ApplicationVerificationState.FAILED
                )
        except Exception:
            return self._rejected(
                "candidate_state_unavailable", verification=ApplicationVerificationState.FAILED
            )

        reason = self._stop_reason()
        if reason is not None:
            return self._rejected(reason)

        try:
            approval: ApprovalOutcome = self._approval.request_source_application_approval(
                proposal,
                staging_result,
                operation_id=operation_id,
                verification_evidence=evidence,
            )
        except Exception:
            try:
                revoked = self._approval.revoke_operation(operation_id)
            except Exception:
                revoked = False
            return self._rejected(
                "approval_request_failed",
                approval=(
                    ApplicationApprovalState.REVOKED
                    if revoked
                    else ApplicationApprovalState.UNKNOWN
                ),
                verification=ApplicationVerificationState.PASSED,
                evidence=evidence,
                snapshot=snapshot,
            )
        if not approval.approved or approval.manifest is None:
            return self._rejected(
                _approval_reason(approval.reason),
                approval=_approval_state(approval.reason, approval.state),
                verification=ApplicationVerificationState.PASSED,
                evidence=evidence,
                snapshot=snapshot,
            )
        manifest = approval.manifest
        approval_state = ApplicationApprovalState.APPROVED

        try:
            reason = self._stop_reason()
            if reason is not None:
                approval_revoked = self._revoke_operation_safely(operation_id)
                return self._rejected(
                    reason,
                    approval=approval_revoked,
                    verification=ApplicationVerificationState.PASSED,
                    evidence=evidence,
                    snapshot=approval.source_snapshot or snapshot,
                )
            if (
                approval.source_snapshot is None
                or snapshot is None
                or approval.source_snapshot.digest != snapshot.digest
                or not self._manifest_matches(
                    manifest,
                    operation_id,
                    proposal,
                    staging_result,
                    verification_result,
                    evidence,
                    approval.source_snapshot,
                )
                or not self._current_state_matches(
                    proposal,
                    staging_result,
                    verification_result,
                    evidence,
                    approval.source_snapshot,
                    manifest,
                )
            ):
                approval_revoked = self._revoke_operation_safely(operation_id)
                return self._rejected(
                    "preapplication_revalidation_failed",
                    approval=approval_revoked,
                    verification=ApplicationVerificationState.PASSED,
                    evidence=evidence,
                    snapshot=approval.source_snapshot or snapshot,
                )
        except Exception:
            approval_revoked = self._revoke_operation_safely(operation_id)
            return self._rejected(
                "preapplication_revalidation_failed",
                approval=approval_revoked,
                verification=ApplicationVerificationState.PASSED,
                evidence=evidence,
                snapshot=approval.source_snapshot or snapshot,
            )

        # Recheck as close as possible to the one-use boundary; no operation follows a timeout.
        reason = self._stop_reason()
        if reason is not None:
            approval_revoked = self._revoke_operation_safely(operation_id)
            return self._rejected(
                reason,
                approval=approval_revoked,
                verification=ApplicationVerificationState.PASSED,
                evidence=evidence,
                snapshot=approval.source_snapshot,
            )

        try:
            consumed = self._approval.consume_source_application_approval(manifest)
        except Exception:
            return self._rejected(
                "approval_consumption_failed",
                approval=ApplicationApprovalState.UNKNOWN,
                verification=ApplicationVerificationState.PASSED,
                evidence=evidence,
                snapshot=approval.source_snapshot,
            )
        if not consumed.valid:
            return self._rejected(
                _approval_reason(consumed.reason),
                approval=_approval_state(consumed.reason, consumed.state),
                verification=ApplicationVerificationState.PASSED,
                evidence=evidence,
                snapshot=approval.source_snapshot,
            )
        approval_state = ApplicationApprovalState.CONSUMED

        try:
            replacement = proposal.replacements[0].content.encode("utf-8", errors="strict")
            entry = manifest.entries[0]
            intent = _trusted_source_write_intent(
                approval.source_snapshot,
                entry.path,
                entry.expected_source_sha256,
                entry.replacement_sha256,
                replacement,
            )
        except Exception:
            return self._rejected(
                "trusted_intent_construction_failed",
                approval=ApplicationApprovalState.CONSUMED,
                verification=ApplicationVerificationState.PASSED,
                evidence=evidence,
                snapshot=approval.source_snapshot,
                candidate_sha256=evidence.candidate_sha256,
                candidate_revision=evidence.candidate_revision,
            )

        try:
            if (
                approval.source_snapshot is None
                or not self._manifest_matches(
                    manifest,
                    operation_id,
                    proposal,
                    staging_result,
                    verification_result,
                    evidence,
                    approval.source_snapshot,
                )
                or not self._current_state_matches(
                    proposal,
                    staging_result,
                    verification_result,
                    evidence,
                    approval.source_snapshot,
                    manifest,
                )
            ):
                return self._rejected(
                    "preapplication_revalidation_failed",
                    approval=ApplicationApprovalState.CONSUMED,
                    verification=ApplicationVerificationState.PASSED,
                    evidence=evidence,
                    snapshot=approval.source_snapshot,
                    candidate_sha256=evidence.candidate_sha256,
                    candidate_revision=evidence.candidate_revision,
                )
        except Exception:
            return self._rejected(
                "preapplication_revalidation_failed",
                approval=ApplicationApprovalState.CONSUMED,
                verification=ApplicationVerificationState.PASSED,
                evidence=evidence,
                snapshot=approval.source_snapshot,
                candidate_sha256=evidence.candidate_sha256,
                candidate_revision=evidence.candidate_revision,
            )

        reason = self._stop_reason()
        if reason is not None:
            return self._rejected(
                reason,
                approval=ApplicationApprovalState.CONSUMED,
                verification=ApplicationVerificationState.PASSED,
                evidence=evidence,
                snapshot=approval.source_snapshot,
                candidate_sha256=evidence.candidate_sha256,
                candidate_revision=evidence.candidate_revision,
            )

        try:
            result = self._writer.replace(intent, is_cancelled=self._is_cancelled)
        except Exception:
            return SourceApplicationReport(
                status=SourceApplicationStatus.MUTATION_ATTEMPTED_UNKNOWN,
                approval=ApplicationApprovalState.CONSUMED,
                verification=ApplicationVerificationState.PASSED,
                mutation=ApplicationMutationState.UNKNOWN,
                source_integrity=SourceIntegrityState.UNKNOWN,
                durability=ApplicationDurabilityState.UNKNOWN,
                cancelled=self._cancelled_safely(),
                source_path=entry.path,
                source_sha256=entry.expected_source_sha256,
                replacement_sha256=entry.replacement_sha256,
                source_snapshot_digest=approval.source_snapshot.digest,
                candidate_revision=evidence.candidate_revision,
                candidate_sha256=evidence.candidate_sha256,
                verification_evidence_digest=evidence.digest,
                reason_code="source_write_unexpected_failure",
                writer_invoked=True,
                replacement_operation_attempted=None,
            )
        try:
            return self._writer_report(result, manifest, evidence, approval_state)
        except Exception:
            return SourceApplicationReport(
                status=SourceApplicationStatus.MUTATION_ATTEMPTED_UNKNOWN,
                approval=ApplicationApprovalState.CONSUMED,
                verification=ApplicationVerificationState.PASSED,
                mutation=ApplicationMutationState.UNKNOWN,
                source_integrity=SourceIntegrityState.UNKNOWN,
                durability=ApplicationDurabilityState.UNKNOWN,
                cancelled=self._cancelled_safely(),
                source_path=entry.path,
                source_sha256=entry.expected_source_sha256,
                replacement_sha256=entry.replacement_sha256,
                source_snapshot_digest=approval.source_snapshot.digest,
                candidate_revision=evidence.candidate_revision,
                candidate_sha256=evidence.candidate_sha256,
                verification_evidence_digest=evidence.digest,
                reason_code="source_write_result_invalid",
                writer_invoked=True,
                replacement_operation_attempted=None,
            )

    def _preflight_reason(
        self,
        proposal: PatchProposal,
        staging_result: PatchStagingResult,
        verification_result: RepairLoopResult,
    ) -> str | None:
        stop = self._stop_reason()
        if stop is not None:
            return stop
        if (
            not isinstance(proposal, PatchProposal)
            or not isinstance(staging_result, PatchStagingResult)
            or not isinstance(verification_result, RepairLoopResult)
            or not isinstance(self._run_id, UUID)
            or not isinstance(self._deadline, RunDeadline)
            or not isinstance(self._manager, WorkspaceManager)
            or not isinstance(self._handle, WorkspaceHandle)
            or not isinstance(self._stager, PatchStager)
            or not isinstance(self._approval, PatchApprovalService)
            or not isinstance(self._writer, SourceFileWriter)
            or not isinstance(self._sandbox, SandboxRunner)
            or not self._stager.is_bound_to(self._manager, self._handle)
            or not self._approval.is_bound_to_source_application(
                self._manager, self._handle, self._stager, str(self._run_id)
            )
            or not self._writer.is_bound_to(self._manager, self._handle)
            or not self._sandbox.is_bound_to_run(self._manager, self._handle, str(self._run_id))
            or self._sandbox.docker_context != DockerContext.ROOTLESS.value
            or _IMAGE_DIGEST.fullmatch(self._approved_image_digest) is None
            or verification_result.run_id != self._run_id
            or staging_result.status is not PatchStagingStatus.STAGED
            or len(proposal.replacements) != 1
            or proposal.replacements[0].path != self._source_path
            or verification_result.changed_paths != (self._source_path,)
        ):
            return "source_application_scope_rejected"
        try:
            if self._manager.cleanup_state(self._handle) is not WorkspaceCleanupState.ACTIVE:
                return "source_workspace_inactive"
        except WorkspaceError:
            return "source_workspace_unavailable"
        return None

    def _candidate_and_stage_match(
        self,
        proposal: PatchProposal,
        staging_result: PatchStagingResult,
        evidence: VerifiedCandidateEvidence,
    ) -> bool:
        replacement = proposal.replacements[0]
        candidate_bytes = replacement.content.encode("utf-8", errors="strict")
        candidate_sha = hashlib.sha256(candidate_bytes).hexdigest()
        if (
            evidence.run_id != str(self._run_id)
            or evidence.candidate_path != self._source_path
            or evidence.candidate_sha256 != candidate_sha
            or evidence.docker_context != DockerContext.ROOTLESS.value
            or evidence.image_digest != self._approved_image_digest
            or len(staging_result.applied) != 1
            or staging_result.applied[0].path != self._source_path
            or staging_result.applied[0].before_sha256 != replacement.expected_sha256
            or staging_result.applied[0].after_sha256 != candidate_sha
        ):
            return False
        reader = self._manager.read_access(self._handle)
        staged = reader.read_bytes(self._source_path, max_bytes=reader.max_file_bytes)
        return (
            not staged.truncated
            and hashlib.sha256(staged.content).hexdigest() == candidate_sha
            and current_workspace_sha256(self._manager, self._handle) == evidence.workspace_sha256
        )

    def _manifest_matches(
        self,
        manifest: ReviewedPatchManifest,
        operation_id: str,
        proposal: PatchProposal,
        staging_result: PatchStagingResult,
        result: RepairLoopResult,
        evidence: VerifiedCandidateEvidence,
        snapshot: SourceIdentitySnapshot,
    ) -> bool:
        try:
            diff = self._stager.generate_diff()
            comparison = self._stager.compare_to_baseline()
            replacement = proposal.replacements[0]
            candidate_sha = hashlib.sha256(replacement.content.encode("utf-8")).hexdigest()
            return (
                manifest.version == 2
                and manifest.run_id == str(self._run_id)
                and manifest.operation_id == operation_id
                and manifest.operation_id.strip() == manifest.operation_id
                and manifest.repository_identity == repository_identity_for_handle(self._handle)
                and manifest.staging_workspace_identity
                == workspace_identity_for_handle(self._handle)
                and len(manifest.entries) == 1
                and manifest.entries[0].path == self._source_path
                and manifest.entries[0].expected_source_sha256 == replacement.expected_sha256
                and manifest.entries[0].replacement_sha256 == candidate_sha
                and manifest.diff_digest
                == f"sha256:{hashlib.sha256(diff.text.encode('utf-8')).hexdigest()}"
                and not diff.truncated
                and manifest.limits == self._stager.limits.as_tuple()
                and manifest.source_snapshot_digest == snapshot.digest
                and manifest.candidate_revision == evidence.candidate_revision
                and manifest.candidate_revision == result.attempts[-1].attempt
                and manifest.verification_evidence_digest == evidence.digest
                and comparison.changed_paths == (self._source_path,)
                and not comparison.added_paths
                and not comparison.deleted_paths
                and staging_result.status is PatchStagingStatus.STAGED
            )
        except (IndexError, OSError, ValueError, WorkspaceError):
            return False

    def _current_state_matches(
        self,
        proposal: PatchProposal,
        staging_result: PatchStagingResult,
        result: RepairLoopResult,
        evidence: VerifiedCandidateEvidence,
        snapshot: SourceIdentitySnapshot,
        manifest: ReviewedPatchManifest,
    ) -> bool:
        source_valid = revalidate_source_identity(self._manager, self._handle, snapshot)
        if not source_valid.valid:
            return False
        current_evidence = VerifiedCandidateEvidence.capture(
            result,
            self._sandbox,
            self._manager,
            self._handle,
            expected_candidate_sha256=evidence.candidate_sha256,
            expected_candidate_revision=evidence.candidate_revision,
            expected_approved_image_digest=self._approved_image_digest,
        )
        return (
            current_evidence.digest == evidence.digest
            and self._candidate_and_stage_match(proposal, staging_result, evidence)
            and manifest.verification_evidence_digest == current_evidence.digest
        )

    def _revoke_operation_safely(self, operation_id: str) -> ApplicationApprovalState:
        try:
            revoked = self._approval.revoke_operation(operation_id)
        except Exception:
            revoked = False
        return ApplicationApprovalState.REVOKED if revoked else ApplicationApprovalState.UNKNOWN

    def _stop_reason(self) -> str | None:
        if self._cancelled_safely():
            return "workflow_cancelled"
        try:
            if self._deadline.expired:
                return "wall_time_deadline_exceeded"
        except Exception:
            return "wall_time_deadline_exceeded"
        return None

    def _cancelled_safely(self) -> bool:
        try:
            return bool(self._is_cancelled())
        except Exception:
            return True

    def _rejected(
        self,
        reason: str,
        *,
        approval: ApplicationApprovalState = ApplicationApprovalState.NOT_REQUESTED,
        verification: ApplicationVerificationState = ApplicationVerificationState.NOT_RUN,
        evidence: VerifiedCandidateEvidence | None = None,
        snapshot: SourceIdentitySnapshot | None = None,
        candidate_sha256: str | None = None,
        candidate_revision: int | None = None,
    ) -> SourceApplicationReport:
        safe_reason = (
            reason if re.fullmatch(r"[a-z][a-z0-9_]{0,63}", reason) else "application_rejected"
        )
        return SourceApplicationReport(
            status=SourceApplicationStatus.REJECTED,
            approval=approval,
            verification=verification,
            mutation=ApplicationMutationState.NOT_ATTEMPTED,
            source_integrity=SourceIntegrityState.UNKNOWN,
            durability=ApplicationDurabilityState.NOT_APPLICABLE,
            cancelled=safe_reason in {"workflow_cancelled", "cancelled"},
            source_path=self._source_path,
            source_sha256=(snapshot.content_sha256 if snapshot is not None else None),
            replacement_sha256=(
                evidence.candidate_sha256 if evidence is not None else candidate_sha256
            ),
            source_snapshot_digest=(snapshot.digest if snapshot is not None else None),
            candidate_revision=(
                evidence.candidate_revision if evidence is not None else candidate_revision
            ),
            candidate_sha256=(
                evidence.candidate_sha256 if evidence is not None else candidate_sha256
            ),
            verification_evidence_digest=(evidence.digest if evidence is not None else None),
            reason_code=safe_reason,
            replacement_operation_attempted=False,
        )

    @staticmethod
    def _writer_report(
        result: SourceWriteResult,
        manifest: ReviewedPatchManifest,
        evidence: VerifiedCandidateEvidence,
        approval: ApplicationApprovalState,
    ) -> SourceApplicationReport:
        return SourceApplicationReport(
            status=result.status,
            approval=approval,
            verification=ApplicationVerificationState.PASSED,
            mutation=result.mutation,
            source_integrity=result.source_integrity,
            durability=result.durability,
            cancelled=result.cancelled,
            source_path=result.source_path or manifest.entries[0].path,
            source_sha256=result.source_sha256 or manifest.entries[0].expected_source_sha256,
            replacement_sha256=(
                result.replacement_sha256 or manifest.entries[0].replacement_sha256
            ),
            observed_source_sha256=result.observed_source_sha256,
            source_snapshot_digest=manifest.source_snapshot_digest,
            candidate_revision=evidence.candidate_revision,
            candidate_sha256=evidence.candidate_sha256,
            verification_evidence_digest=evidence.digest,
            reason_code=result.reason_code,
            writer_invoked=True,
            replacement_operation_attempted=result.replacement_operation_attempted,
            replacement_operation_observed=result.replacement_operation_observed,
            readback_confirmed=result.readback_confirmed,
            file_fsync_completed=result.file_fsync_completed,
            directory_fsync_completed=result.directory_fsync_completed,
            temporary_cleanup_succeeded=result.temporary_cleanup_succeeded,
            owned_descriptors_closed=result.owned_descriptors_closed,
        )


def _approval_reason(reason: ApprovalReasonCode | None) -> str:
    return reason.value if reason is not None else "approval_denied"


def _approval_state(
    reason: ApprovalReasonCode | None,
    state: ApprovalConsumptionState | None = None,
) -> ApplicationApprovalState:
    if state is ApprovalConsumptionState.REVOKED:
        return ApplicationApprovalState.REVOKED
    if state is ApprovalConsumptionState.UNKNOWN:
        return ApplicationApprovalState.UNKNOWN
    if reason is ApprovalReasonCode.EXPIRED or state is ApprovalConsumptionState.EXPIRED:
        return ApplicationApprovalState.EXPIRED
    if reason is ApprovalReasonCode.CANCELLED:
        return ApplicationApprovalState.CANCELLED
    return ApplicationApprovalState.DENIED
