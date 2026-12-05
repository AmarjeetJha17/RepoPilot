"""Synthetic contract tests for verified, consented single-file source application."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from uuid import uuid4

import pytest

from repopilot.agent.deadline import RunDeadline
from repopilot.application.repair_loop import RepairOutcome
from repopilot.application.source_application import (
    ApplicationApprovalState,
    ApplicationDurabilityState,
    ApplicationMutationState,
    ApplicationVerificationState,
    SourceApplicationStatus,
    SourceIntegrityState,
)
from repopilot.application.source_writer import SourceFileWriter, SourceWriterLimits
from repopilot.application.verified_source_application import VerifiedSourceApplicationService
from repopilot.security.approval import (
    ApprovalReasonCode,
    TrustedApprovalDecision,
)
from tests.integration.test_verified_patch_approval_contract import _system

pytestmark = pytest.mark.integration

_ORIGINAL = b"VALUE = 1\n"
_REPLACEMENT = b"VALUE = 2\n"


def _application(
    tmp_path: Path,
    *,
    clock=None,
    is_cancelled=lambda: False,
    confirmer=None,
    writer_operations=None,
):
    values = _system(tmp_path, confirmer, include_runtime=True)
    (
        source,
        target,
        manager,
        handle,
        stager,
        approval_service,
        confirmer,
        ledger,
        proposal,
        staged,
        evidence,
        verification_result,
        sandbox,
    ) = values
    writer = SourceFileWriter(
        manager,
        handle,
        SourceWriterLimits(max_original_bytes=1_000_000, max_replacement_bytes=1_000_000),
        operations=writer_operations,
    )
    clock_fn = clock or (lambda: 100.0)
    deadline = RunDeadline.after(30, clock=clock_fn)
    service = VerifiedSourceApplicationService(
        manager=manager,
        handle=handle,
        stager=stager,
        approval_service=approval_service,
        writer=writer,
        sandbox=sandbox,
        run_id=verification_result.run_id,
        source_path="src/target.py",
        approved_image_digest=sandbox.image_digest,
        deadline=deadline,
        is_cancelled=is_cancelled,
    )
    return (
        source,
        target,
        manager,
        handle,
        approval_service,
        confirmer,
        ledger,
        proposal,
        staged,
        verification_result,
        service,
        stager,
        sandbox,
    )


def test_verified_candidate_is_applied_once_after_exact_approval(tmp_path: Path) -> None:
    (
        source,
        target,
        manager,
        handle,
        _approval_service,
        confirmer,
        ledger,
        proposal,
        staged,
        verification_result,
        service,
        *_runtime,
    ) = _application(tmp_path)
    unrelated_before = (source / "tests" / "test_public.py").read_bytes()
    git_head_before = (source / ".git" / "HEAD").read_bytes()
    try:
        report = service.apply_verified_candidate(
            operation_id="apply-once",
            proposal=proposal,
            staging_result=staged,
            verification_result=verification_result,
        )

        assert report.status is SourceApplicationStatus.APPLIED_CONFIRMED
        assert report.approval is ApplicationApprovalState.CONSUMED
        assert report.verification is ApplicationVerificationState.PASSED
        assert report.mutation is ApplicationMutationState.APPLIED
        assert report.source_integrity is SourceIntegrityState.MATCHES_REPLACEMENT
        assert report.durability is ApplicationDurabilityState.SYNCED
        assert report.source_path == "src/target.py"
        assert report.source_sha256 == hashlib.sha256(_ORIGINAL).hexdigest()
        assert report.replacement_sha256 == hashlib.sha256(_REPLACEMENT).hexdigest()
        assert report.observed_source_sha256 == report.replacement_sha256
        assert report.readback_confirmed is True
        assert report.file_fsync_completed is True
        assert report.directory_fsync_completed is True
        assert target.read_bytes() == _REPLACEMENT
        assert (source / "tests" / "test_public.py").read_bytes() == unrelated_before
        assert (source / ".git" / "HEAD").read_bytes() == git_head_before
        assert confirmer.calls == 1
        assert ledger.audit_records[-1].status.value == "consumed"
        assert report.source_path == "src/target.py"
        assert str(source) not in report.model_dump_json()
        assert _ORIGINAL.decode() not in report.model_dump_json()
        assert _REPLACEMENT.decode() not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_expired_deadline_prevents_consent_and_source_application(tmp_path: Path) -> None:
    now = [0.0]
    values = _application(tmp_path, clock=lambda: now[0])
    source, target, manager, handle, _, confirmer, _, proposal, staged, result, service, *_ = values
    now[0] = 30.0
    try:
        report = service.apply_verified_candidate(
            operation_id="expired-before-consent",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.verification is ApplicationVerificationState.NOT_RUN
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert report.reason_code == "wall_time_deadline_exceeded"
        assert report.approval is ApplicationApprovalState.NOT_REQUESTED
        assert confirmer.calls == 0
        assert target.read_bytes() == _ORIGINAL
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_incomplete_final_verification_never_requests_approval(tmp_path: Path) -> None:
    from dataclasses import replace

    values = _application(tmp_path)
    source, target, manager, handle, _, confirmer, _, proposal, staged, result, service, *_ = values
    failed = replace(result, outcome=RepairOutcome.VERIFICATION_FAILED)
    try:
        report = service.apply_verified_candidate(
            operation_id="failed-verification",
            proposal=proposal,
            staging_result=staged,
            verification_result=failed,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.verification is ApplicationVerificationState.FAILED
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert report.reason_code == "verification_incomplete_or_stale"
        assert confirmer.calls == 0
        assert target.read_bytes() == _ORIGINAL
    finally:
        manager.cleanup(handle)


def test_candidate_changed_after_verification_is_rejected_before_consent(tmp_path: Path) -> None:
    from repopilot.sandbox.write_access import WorkspaceWriteAccess

    values = _application(tmp_path)
    (
        source,
        target,
        manager,
        handle,
        _,
        confirmer,
        _,
        proposal,
        staged,
        result,
        service,
        _,
        _,
    ) = values
    try:
        WorkspaceWriteAccess(manager, handle).replace_bytes(
            "src/target.py",
            expected_sha256=hashlib.sha256(_REPLACEMENT).hexdigest(),
            content=b"VALUE = 3\n",
            max_original_bytes=1_000_000,
            max_replacement_bytes=1_000_000,
        )
        report = service.apply_verified_candidate(
            operation_id="candidate-changed",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.reason_code == "verification_candidate_mismatch"
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert confirmer.calls == 0
        assert target.read_bytes() == _ORIGINAL
        assert (handle.staging_root / "src" / "target.py").read_bytes() == b"VALUE = 3\n"
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_stage_changed_during_consent_is_rejected_and_receipt_revoked(tmp_path: Path) -> None:
    from repopilot.sandbox.write_access import WorkspaceWriteAccess

    class MutateStage:
        manager = None
        handle = None
        manifest = None

        def confirm(self, manifest, diff, *, truncated, repository_label):
            assert not truncated
            self.manifest = manifest
            WorkspaceWriteAccess(self.manager, self.handle).replace_bytes(
                "src/target.py",
                expected_sha256=hashlib.sha256(_REPLACEMENT).hexdigest(),
                content=b"VALUE = 3\n",
                max_original_bytes=1_000_000,
                max_replacement_bytes=1_000_000,
            )
            return TrustedApprovalDecision(True)

    confirmer = MutateStage()
    values = _application(tmp_path, confirmer=confirmer)
    (
        source,
        target,
        manager,
        handle,
        approval_service,
        _,
        ledger,
        proposal,
        staged,
        result,
        service,
        *_rest,
    ) = values
    confirmer.manager = manager
    confirmer.handle = handle
    try:
        report = service.apply_verified_candidate(
            operation_id="stage-changed-during-consent",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.reason_code == "preapplication_revalidation_failed"
        assert report.approval is ApplicationApprovalState.REVOKED
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert target.read_bytes() == _ORIGINAL
        assert (handle.staging_root / "src" / "target.py").read_bytes() == b"VALUE = 3\n"
        assert ledger.audit_records[-1].status.value == "revoked"
        assert (
            approval_service.consume_source_application_approval(confirmer.manifest).reason
            is ApprovalReasonCode.CANCELLED
        )
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_deadline_expiring_during_consent_revokes_unused_receipt(tmp_path: Path) -> None:
    now = [0.0]

    class ExpireDuringConsent:
        def confirm(self, manifest, diff, *, truncated, repository_label):
            assert not truncated
            now[0] = 30.0
            return TrustedApprovalDecision(True)

    values = _application(
        tmp_path,
        clock=lambda: now[0],
        confirmer=ExpireDuringConsent(),
    )
    source, target, manager, handle, _, _, ledger, proposal, staged, result, service, *_ = values
    try:
        report = service.apply_verified_candidate(
            operation_id="deadline-during-consent",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.reason_code == "wall_time_deadline_exceeded"
        assert report.approval is ApplicationApprovalState.REVOKED
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert ledger.audit_records[-1].status.value == "revoked"
        assert target.read_bytes() == _ORIGINAL
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_cancelled_workflow_does_not_request_approval(tmp_path: Path) -> None:
    values = _application(tmp_path, is_cancelled=lambda: True)
    source, target, manager, handle, _, confirmer, _, proposal, staged, result, service, *_ = values
    try:
        report = service.apply_verified_candidate(
            operation_id="cancel-before-consent",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.cancelled is True
        assert report.reason_code == "workflow_cancelled"
        assert confirmer.calls == 0
        assert target.read_bytes() == _ORIGINAL
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_writer_exception_after_receipt_consumption_reports_unknown_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _application(tmp_path)
    (
        source,
        target,
        manager,
        handle,
        _,
        confirmer,
        ledger,
        proposal,
        staged,
        result,
        service,
        *_rest,
    ) = values
    calls = 0

    def fail_after_call(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise OSError("private test failure must not be reported")

    monkeypatch.setattr(service._writer, "replace", fail_after_call)
    try:
        report = service.apply_verified_candidate(
            operation_id="writer-raises",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.MUTATION_ATTEMPTED_UNKNOWN
        assert report.approval is ApplicationApprovalState.CONSUMED
        assert report.mutation is ApplicationMutationState.UNKNOWN
        assert report.source_integrity is SourceIntegrityState.UNKNOWN
        assert report.reason_code == "source_write_unexpected_failure"
        assert report.temporary_cleanup_succeeded is None
        assert calls == 1
        assert confirmer.calls == 1
        assert ledger.audit_records[-1].status.value == "consumed"
        assert target.read_bytes() == _ORIGINAL
        assert str(source) not in report.model_dump_json()
        assert "private test failure" not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_directory_fsync_failure_is_reported_as_applied_with_uncertain_durability(
    tmp_path: Path,
) -> None:
    from repopilot.application.source_writer import _SystemSourceWriterOperations

    class DirectorySyncFailure(_SystemSourceWriterOperations):
        @staticmethod
        def fsync(descriptor: int) -> None:
            if stat.S_ISDIR(os.fstat(descriptor).st_mode):
                raise OSError("synthetic directory sync failure")
            os.fsync(descriptor)

    values = _application(tmp_path, writer_operations=DirectorySyncFailure())
    source, target, manager, handle, _, _, _, proposal, staged, result, service, *_ = values
    try:
        report = service.apply_verified_candidate(
            operation_id="directory-fsync-failure",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.APPLIED_DURABILITY_UNCERTAIN
        assert report.approval is ApplicationApprovalState.CONSUMED
        assert report.mutation is ApplicationMutationState.APPLIED
        assert report.source_integrity is SourceIntegrityState.MATCHES_REPLACEMENT
        assert report.durability is ApplicationDurabilityState.UNCERTAIN
        assert report.readback_confirmed is True
        assert report.file_fsync_completed is True
        assert report.directory_fsync_completed is False
        assert target.read_bytes() == _REPLACEMENT
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_deadline_expiring_during_intent_construction_skips_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import repopilot.application.verified_source_application as application

    now = [0.0]
    values = _application(tmp_path, clock=lambda: now[0])
    (
        source,
        target,
        manager,
        handle,
        _,
        confirmer,
        ledger,
        proposal,
        staged,
        result,
        service,
        *_rest,
    ) = values
    make_intent = application._trusted_source_write_intent

    def expire_while_constructing(*args, **kwargs):
        now[0] = 30.0
        return make_intent(*args, **kwargs)

    monkeypatch.setattr(application, "_trusted_source_write_intent", expire_while_constructing)
    try:
        report = service.apply_verified_candidate(
            operation_id="deadline-before-writer",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.reason_code == "wall_time_deadline_exceeded"
        assert report.approval is ApplicationApprovalState.CONSUMED
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert confirmer.calls == 1
        assert ledger.audit_records[-1].status.value == "consumed"
        assert target.read_bytes() == _ORIGINAL
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_wrong_verification_run_is_rejected_without_approval(tmp_path: Path) -> None:
    from dataclasses import replace

    values = _application(tmp_path)
    source, target, manager, handle, _, confirmer, _, proposal, staged, result, service, *_ = values
    foreign = replace(result, run_id=uuid4())
    try:
        report = service.apply_verified_candidate(
            operation_id="wrong-run",
            proposal=proposal,
            staging_result=staged,
            verification_result=foreign,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.reason_code == "source_application_scope_rejected"
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert confirmer.calls == 0
        assert target.read_bytes() == _ORIGINAL
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_mismatched_approval_service_binding_is_rejected_before_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _application(tmp_path)
    (
        source,
        target,
        manager,
        handle,
        approval_service,
        confirmer,
        _,
        proposal,
        staged,
        result,
        service,
        *_rest,
    ) = values
    monkeypatch.setattr(approval_service, "is_bound_to_source_application", lambda *_args: False)
    try:
        report = service.apply_verified_candidate(
            operation_id="foreign-approval-service",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.reason_code == "source_application_scope_rejected"
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert confirmer.calls == 0
        assert target.read_bytes() == _ORIGINAL
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_denied_human_consent_never_invokes_writer(tmp_path: Path) -> None:
    class Deny:
        calls = 0

        def confirm(self, manifest, diff, *, truncated, repository_label):
            self.calls += 1
            return TrustedApprovalDecision(False, ApprovalReasonCode.USER_DENIED)

    confirmer = Deny()
    values = _application(tmp_path, confirmer=confirmer)
    source, target, manager, handle, _, _, _, proposal, staged, result, service, *_ = values
    try:
        report = service.apply_verified_candidate(
            operation_id="explicit-no",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.approval is ApplicationApprovalState.DENIED
        assert report.reason_code == "user_denied"
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert confirmer.calls == 1
        assert target.read_bytes() == _ORIGINAL
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_unexpected_approval_failure_is_redacted_and_revokes_issued_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _application(tmp_path)
    (
        source,
        target,
        manager,
        handle,
        approval_service,
        _,
        _,
        proposal,
        staged,
        result,
        service,
        *_,
    ) = values
    unrelated_before = (source / "tests" / "test_public.py").read_bytes()
    original_request = approval_service.request_source_application_approval
    operation_id = "approval-fault"

    def issue_then_fail(*args, **kwargs):
        outcome = original_request(*args, **kwargs)
        assert outcome.approved
        raise RuntimeError("private provider data /home/operator/secret")

    monkeypatch.setattr(approval_service, "request_source_application_approval", issue_then_fail)
    try:
        report = service.apply_verified_candidate(
            operation_id=operation_id,
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.approval is ApplicationApprovalState.REVOKED
        assert report.reason_code == "approval_request_failed"
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert operation_id not in approval_service._receipts
        assert "private provider data" not in report.model_dump_json()
        assert "/home/operator" not in report.model_dump_json()
        assert target.read_bytes() == _ORIGINAL
        assert (source / "tests" / "test_public.py").read_bytes() == unrelated_before
    finally:
        manager.cleanup(handle)


def test_unexpected_verification_projection_failure_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import repopilot.application.verified_source_application as application

    values = _application(tmp_path)
    source, target, manager, handle, _, confirmer, _, proposal, staged, result, service, *_ = values

    def fail_projection(*_args, **_kwargs):
        raise RuntimeError("private verifier output /home/operator/trace")

    monkeypatch.setattr(application.VerifiedCandidateEvidence, "capture", fail_projection)
    try:
        report = service.apply_verified_candidate(
            operation_id="verification-projection-fault",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.verification is ApplicationVerificationState.FAILED
        assert report.reason_code == "verification_evidence_unavailable"
        assert confirmer.calls == 0
        assert target.read_bytes() == _ORIGINAL
        assert "private verifier output" not in report.model_dump_json()
        assert "/home/operator" not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_unexpected_source_snapshot_failure_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import repopilot.application.verified_source_application as application

    values = _application(tmp_path)
    source, target, manager, handle, _, confirmer, _, proposal, staged, result, service, *_ = values

    def fail_snapshot(*_args, **_kwargs):
        raise RuntimeError("private source path /home/operator/repository")

    monkeypatch.setattr(application.SourceIdentitySnapshot, "capture", fail_snapshot)
    try:
        report = service.apply_verified_candidate(
            operation_id="source-snapshot-fault",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.reason_code == "source_identity_unavailable"
        assert confirmer.calls == 0
        assert target.read_bytes() == _ORIGINAL
        assert "private source path" not in report.model_dump_json()
        assert "/home/operator" not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_unexpected_postconsent_diff_failure_revokes_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _application(tmp_path)
    (
        source,
        target,
        manager,
        handle,
        approval_service,
        _,
        _,
        proposal,
        staged,
        result,
        service,
        stager,
        _,
    ) = values
    original_request = approval_service.request_source_application_approval
    operation_id = "diff-fault-after-consent"

    def approve_then_fault(*args, **kwargs):
        outcome = original_request(*args, **kwargs)
        assert outcome.approved

        def fail_diff(*_diff_args, **_diff_kwargs):
            raise RuntimeError("private diff /home/operator/source")

        monkeypatch.setattr(stager, "generate_diff", fail_diff)
        return outcome

    monkeypatch.setattr(approval_service, "request_source_application_approval", approve_then_fault)
    try:
        report = service.apply_verified_candidate(
            operation_id=operation_id,
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.reason_code == "preapplication_revalidation_failed"
        assert report.approval is ApplicationApprovalState.REVOKED
        assert operation_id not in approval_service._receipts
        assert target.read_bytes() == _ORIGINAL
        assert "private diff" not in report.model_dump_json()
        assert "/home/operator" not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_unexpected_receipt_consumption_failure_does_not_invoke_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _application(tmp_path)
    source, target, manager, handle, _, confirmer, ledger, proposal, staged, result, service, *_ = (
        values
    )
    original_consume = ledger.consume

    def consume_then_fail(receipt, manifest, now):
        original_consume(receipt, manifest, now)
        raise RuntimeError("private ledger state /home/operator")

    monkeypatch.setattr(ledger, "consume", consume_then_fail)
    try:
        report = service.apply_verified_candidate(
            operation_id="receipt-consumption-fault",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.approval is ApplicationApprovalState.UNKNOWN
        assert report.reason_code == "approval_consumption_failed"
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert confirmer.calls == 1
        assert target.read_bytes() == _ORIGINAL
        assert "private ledger state" not in report.model_dump_json()
        assert "/home/operator" not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_unexpected_receipt_issue_failure_revokes_ledger_side_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _application(tmp_path)
    (
        source,
        target,
        manager,
        handle,
        approval_service,
        confirmer,
        ledger,
        proposal,
        staged,
        result,
        service,
        *_,
    ) = values
    original_issue = ledger._issue
    issued: list[tuple[object, object]] = []

    def issue_then_fail(manifest, now):
        receipt = original_issue(manifest, now)
        issued.append((receipt, manifest))
        raise RuntimeError("private receipt /home/operator")

    monkeypatch.setattr(ledger, "_issue", issue_then_fail)
    try:
        report = service.apply_verified_candidate(
            operation_id="receipt-issuance-fault",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.approval is ApplicationApprovalState.REVOKED
        assert report.reason_code == "receipt_issue_failed"
        assert len(issued) == 1
        receipt, manifest = issued[0]
        result_after_fault = ledger.consume(receipt, manifest, manifest.created_at)
        assert not result_after_fault.valid
        assert result_after_fault.state.value == "revoked"
        assert target.read_bytes() == _ORIGINAL
        assert "private receipt" not in report.model_dump_json()
        assert "/home/operator" not in report.model_dump_json()
        assert confirmer.calls == 1
        assert not approval_service._receipts
    finally:
        manager.cleanup(handle)


def test_receipt_issue_value_error_after_side_effect_is_revoked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _application(tmp_path)
    (
        source,
        target,
        manager,
        handle,
        approval_service,
        confirmer,
        ledger,
        proposal,
        staged,
        result,
        service,
        *_,
    ) = values
    original_issue = ledger._issue
    issued: list[tuple[object, object]] = []

    def issue_then_raise_value_error(manifest, now):
        receipt = original_issue(manifest, now)
        issued.append((receipt, manifest))
        raise ValueError("untrusted ledger detail")

    monkeypatch.setattr(ledger, "_issue", issue_then_raise_value_error)
    try:
        report = service.apply_verified_candidate(
            operation_id="receipt-value-error",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.approval is ApplicationApprovalState.REVOKED
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert len(issued) == 1
        receipt, manifest = issued[0]
        consumed = ledger.consume(receipt, manifest, manifest.created_at)
        assert not consumed.valid
        assert consumed.state.value == "revoked"
        assert "untrusted ledger detail" not in report.model_dump_json()
        assert target.read_bytes() == _ORIGINAL
        assert not approval_service._receipts
    finally:
        manager.cleanup(handle)


def test_failed_receipt_revocation_blocks_all_service_consumption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]

    class ExpireDuringConsent:
        manifest = None

        def confirm(self, manifest, diff, *, truncated, repository_label):
            self.manifest = manifest
            now[0] = 30.0
            return TrustedApprovalDecision(True)

    confirmer = ExpireDuringConsent()
    values = _application(tmp_path, clock=lambda: now[0], confirmer=confirmer)
    (
        source,
        target,
        manager,
        handle,
        approval_service,
        _,
        ledger,
        proposal,
        staged,
        result,
        service,
        *_,
    ) = values

    def fail_revoke(*_args, **_kwargs):
        raise RuntimeError("private ledger state")

    monkeypatch.setattr(ledger, "revoke", fail_revoke)
    monkeypatch.setattr(ledger, "revoke_outstanding", fail_revoke)
    try:
        report = service.apply_verified_candidate(
            operation_id="revoke-failure",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.reason_code == "wall_time_deadline_exceeded"
        assert report.approval is ApplicationApprovalState.UNKNOWN
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert confirmer.manifest is not None
        consumed = approval_service.consume_source_application_approval(confirmer.manifest)
        assert not consumed.valid
        assert consumed.state.value == "revoked"
        legacy = approval_service.apply_approved(confirmer.manifest)
        assert not legacy.applied
        assert legacy.consumption.state.value == "revoked"
        assert target.read_bytes() == _ORIGINAL
        assert "private ledger state" not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_unexpected_write_intent_failure_is_bounded_after_consumption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import repopilot.application.verified_source_application as application

    values = _application(tmp_path)
    source, target, manager, handle, _, confirmer, ledger, proposal, staged, result, service, *_ = (
        values
    )

    def fail_intent(*_args, **_kwargs):
        raise RuntimeError("private source payload /home/operator")

    monkeypatch.setattr(application, "_trusted_source_write_intent", fail_intent)
    try:
        report = service.apply_verified_candidate(
            operation_id="intent-construction-fault",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.approval is ApplicationApprovalState.CONSUMED
        assert report.reason_code == "trusted_intent_construction_failed"
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert confirmer.calls == 1
        assert ledger.audit_records[-1].status.value == "consumed"
        assert target.read_bytes() == _ORIGINAL
        assert "private source payload" not in report.model_dump_json()
        assert "/home/operator" not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


def test_cancellation_during_confirmation_revokes_late_affirmative_decision(
    tmp_path: Path,
) -> None:
    class CancelThenApprove:
        approval_service = None

        def confirm(self, manifest, diff, *, truncated, repository_label):
            assert not truncated
            self.approval_service.cancel()
            return TrustedApprovalDecision(True)

    confirmer = CancelThenApprove()
    values = _application(tmp_path, confirmer=confirmer)
    (
        source,
        target,
        manager,
        handle,
        approval_service,
        _,
        _,
        proposal,
        staged,
        result,
        service,
        *_rest,
    ) = values
    confirmer.approval_service = approval_service
    try:
        report = service.apply_verified_candidate(
            operation_id="cancel-during-consent",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.REJECTED
        assert report.approval is ApplicationApprovalState.CANCELLED
        assert report.cancelled is True
        assert report.reason_code == "cancelled"
        assert report.mutation is ApplicationMutationState.NOT_ATTEMPTED
        assert target.read_bytes() == _ORIGINAL
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)
