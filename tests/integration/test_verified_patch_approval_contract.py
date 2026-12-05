"""Synthetic injected-evidence tests for the non-mutating verified approval contract."""

from __future__ import annotations

import asyncio
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from repopilot.application.patch_approval import (
    PatchApprovalService,
    repository_identity_for_handle,
)
from repopilot.application.patch_proposals import PatchProposalStatus
from repopilot.application.patch_staging import PatchStager
from repopilot.application.repair_loop import (
    RepairAttemptRecord,
    RepairCheckRecord,
    RepairLoopResult,
    RepairOutcome,
    RepairState,
)
from repopilot.application.verification_evidence import VerifiedCandidateEvidence
from repopilot.providers.base import ModelIdentifier
from repopilot.sandbox.docker_backend import DockerCliBackend, DockerContext
from repopilot.sandbox.execution import (
    BackendExecution,
    CleanupStatus,
    ExecutionStatus,
    SandboxConfig,
    SandboxRequest,
    SandboxRunner,
    VerificationCommand,
)
from repopilot.sandbox.patches import FileReplacement, PatchProposal, PatchStagingStatus
from repopilot.sandbox.workspace import WorkspaceManager, workspace_identity_for_handle
from repopilot.security.approval import (
    ApprovalConsumptionState,
    ApprovalLedger,
    ApprovalReasonCode,
    TrustedApprovalDecision,
)
from repopilot.security.capabilities import Capability
from repopilot.security.policy import AuthorizationContext, ExecutionWorkspace

pytestmark = pytest.mark.integration

_IMAGE = "test.invalid/repopilot@sha256:" + "a" * 64


class _Confirm:
    def __init__(self, source: Path | None = None, *, block: bool = False) -> None:
        self.source = source
        self.block = block
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def confirm(self, manifest, diff, *, truncated, repository_label):
        self.calls += 1
        self.entered.set()
        if self.block:
            assert self.release.wait(timeout=2)
        if self.source is not None:
            target = self.source / "src" / "target.py"
            moved = target.with_name("old-target.py")
            target.rename(moved)
            target.write_text(moved.read_text(encoding="utf-8"), encoding="utf-8")
        return TrustedApprovalDecision(True)


def _system(
    tmp_path: Path,
    confirmer: _Confirm | None = None,
    *,
    include_runtime: bool = False,
):
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    target = source / "src" / "target.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")
    (source / "tests").mkdir()
    (source / "tests" / "test_public.py").write_text(
        "def test_placeholder():\n    assert True\n", encoding="utf-8"
    )
    (source / ".git").mkdir()
    (source / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    manager = WorkspaceManager(temp_root=staging)
    handle = manager.prepare(source)
    run_id = uuid4()
    stage_context = AuthorizationContext(
        run_id=str(run_id),
        workspace_root=handle.staging_root,
        workspace=ExecutionWorkspace.STAGING,
        workspace_identity=workspace_identity_for_handle(handle),
        allowed_capabilities=frozenset({Capability.STAGED_FILE_MODIFICATION}),
    )
    stager = PatchStager(manager, handle, stage_context)
    source_context = AuthorizationContext(
        run_id=str(run_id),
        workspace_root=source,
        workspace=ExecutionWorkspace.SOURCE,
        workspace_identity=repository_identity_for_handle(handle),
        allowed_capabilities=frozenset({Capability.LIVE_REPOSITORY_MODIFICATION}),
    )
    confirmation = _Confirm() if confirmer is None else confirmer
    ledger = ApprovalLedger()
    service = PatchApprovalService(manager, handle, stager, source_context, confirmation, ledger)
    proposal = PatchProposal(
        replacements=(
            FileReplacement(
                path="src/target.py",
                operation="replace_text",
                expected_sha256=hashlib.sha256(b"VALUE = 1\n").hexdigest(),
                content="VALUE = 2\n",
            ),
        )
    )
    staged = stager.stage(proposal)
    assert staged.status is PatchStagingStatus.STAGED
    sandbox_context = AuthorizationContext(
        run_id=str(run_id),
        workspace_root=handle.staging_root,
        workspace=ExecutionWorkspace.SANDBOX,
        workspace_identity=workspace_identity_for_handle(handle),
        allowed_capabilities=frozenset({Capability.SANDBOXED_TEST_EXECUTION}),
    )
    sandbox = SandboxRunner(
        manager,
        handle,
        sandbox_context,
        SandboxConfig(_IMAGE),
        DockerCliBackend(DockerContext.ROOTLESS),
    )
    candidate_hash = hashlib.sha256(b"VALUE = 2\n").hexdigest()

    # This fixture validates the application contract only; the patched backend runs no Docker.
    async def create(self, spec):
        return "synthetic-container"

    async def execute(self, container_id, max_runtime, output_limit):
        return BackendExecution(
            0,
            "",
            "",
            real_container=True,
            isolation_inspected=True,
            execution_started=True,
            execution_duration_seconds=0.25,
        )

    async def cleanup(self, container_id, max_runtime):
        return True

    sandbox.begin_verification_sequence()
    with (
        patch.object(DockerCliBackend, "create", create),
        patch.object(DockerCliBackend, "execute", execute),
        patch.object(DockerCliBackend, "cleanup", cleanup),
    ):

        async def run_checks() -> None:
            for command in (VerificationCommand.PYTHON_SYNTAX, VerificationCommand.PYTEST):
                paths = (
                    ("src/target.py",)
                    if command is VerificationCommand.PYTHON_SYNTAX
                    else ("tests/test_public.py",)
                )
                check = await sandbox.run(SandboxRequest(command, paths))
                assert check.status is ExecutionStatus.PASSED

        asyncio.run(run_checks())
    checks = tuple(
        RepairCheckRecord(
            command=item.command,
            relative_paths=item.relative_paths,
            candidate_sha256=candidate_hash,
            status=item.status,
            exit_code=item.exit_code,
            workspace_sha256=item.workspace_sha256,
            cleanup=item.cleanup,
            output_truncated=item.output_truncated,
            real_container=item.real_container,
            isolation_inspected=item.isolation_inspected,
            image_digest=item.image_digest,
            container_created=item.container_created,
            execution_started=item.execution_started,
            duration_seconds=item.duration_seconds,
            timeout_phase=(None if item.timeout_phase is None else item.timeout_phase.value),
        )
        for item in sandbox._verification_results
    )
    attempt = RepairAttemptRecord(
        attempt=0,
        baseline_sha256=hashlib.sha256(b"VALUE = 1\n").hexdigest(),
        candidate_sha256=candidate_hash,
        previous_sha256=None,
        staging_status=PatchStagingStatus.STAGED,
        check_records=checks,
        status="verified",
    )
    repair_result = RepairLoopResult(
        run_id=run_id,
        model=ModelIdentifier("test", "model"),
        outcome=RepairOutcome.VERIFIED_CHECKS_PASSED,
        final_state=RepairState.VERIFIED,
        initial_proposal_status=PatchProposalStatus.STAGED,
        candidate_count=1,
        repair_attempts=0,
        verification_executions=2,
        attempts=(attempt,),
        changed_paths=("src/target.py",),
        final_candidate_sha256=candidate_hash,
        diff=None,
        real_backend_used=True,
        image_digest=sandbox.image_digest,
        cleanup_status=CleanupStatus.REMOVED,
        all_required_checks_passed=True,
        source_unchanged=True,
    )
    evidence = VerifiedCandidateEvidence.capture(
        repair_result,
        sandbox,
        manager,
        handle,
        expected_candidate_sha256=candidate_hash,
        expected_candidate_revision=0,
        expected_approved_image_digest=sandbox.image_digest,
    )
    values = (
        source,
        target,
        manager,
        handle,
        stager,
        service,
        confirmation,
        ledger,
        proposal,
        staged,
        evidence,
    )
    if include_runtime:
        return (*values, repair_result, sandbox)
    return values


def test_verified_approval_manifest_binds_source_and_final_evidence_without_mutating_source(
    tmp_path: Path,
) -> None:
    values = _system(tmp_path)
    source, _, manager, handle, _, service, confirmer, _, proposal, staged, evidence = values
    try:
        approval = service.request_source_application_approval(
            proposal,
            staged,
            operation_id="verified-operation",
            verification_evidence=evidence,
        )

        assert approval.approved
        assert approval.manifest is not None
        assert approval.manifest.version == 2
        assert approval.source_snapshot is not None
        assert approval.manifest.source_snapshot_digest == approval.source_snapshot.digest
        assert approval.manifest.verification_evidence_digest == evidence.digest
        assert approval.manifest.candidate_revision == 0
        assert approval.manifest.entries[0].path == "src/target.py"
        assert (source / "src" / "target.py").read_text(encoding="utf-8") == "VALUE = 1\n"
        assert confirmer.calls == 1

        result = service.apply_approved(approval.manifest)
        assert not result.applied
        assert result.reason is ApprovalReasonCode.LIVE_APPLICATION_DISABLED
        assert (source / "src" / "target.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    finally:
        manager.cleanup(handle)


def test_consumed_legacy_operation_id_cannot_issue_a_second_receipt(tmp_path: Path) -> None:
    values = _system(tmp_path)
    source, _, manager, handle, _, service, _, ledger, proposal, staged, _ = values
    try:
        first_approval = service.request_approval(
            proposal, staged, operation_id="legacy-consumed-operation"
        )
        assert first_approval.approved and first_approval.manifest is not None
        first_result = service.apply_approved(first_approval.manifest)
        assert not first_result.applied
        assert first_result.reason is ApprovalReasonCode.LIVE_APPLICATION_DISABLED

        second_approval = service.request_approval(
            proposal, staged, operation_id="legacy-consumed-operation"
        )

        assert not second_approval.approved
        assert second_approval.reason is ApprovalReasonCode.REPLAYED
        assert (
            len([record for record in ledger.audit_records if record.status.value == "approved"])
            == 1
        )
        assert (source / "src" / "target.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    finally:
        manager.cleanup(handle)


def test_source_inode_change_during_consent_prevents_receipt_issuance(tmp_path: Path) -> None:
    confirmer = _Confirm()
    values = _system(tmp_path, confirmer)
    source, _, manager, handle, _, service, _, ledger, proposal, staged, evidence = values
    confirmer.source = source
    try:
        result = service.request_source_application_approval(
            proposal,
            staged,
            operation_id="inode-race",
            verification_evidence=evidence,
        )

        assert not result.approved
        assert result.reason is ApprovalReasonCode.REPOSITORY_CHANGED
        assert ledger.audit_records[-1].receipt_id is None
        assert confirmer.calls == 1
        assert (source / "src" / "target.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    finally:
        manager.cleanup(handle)


def test_v2_source_approval_is_consumed_once_without_exposing_receipt(tmp_path: Path) -> None:
    values = _system(tmp_path)
    _, _, manager, handle, _, service, _, _, proposal, staged, evidence = values
    try:
        approval = service.request_source_application_approval(
            proposal,
            staged,
            operation_id="consume-v2",
            verification_evidence=evidence,
        )
        assert approval.approved and approval.manifest is not None

        result = service.consume_source_application_approval(approval.manifest)
        replay = service.consume_source_application_approval(approval.manifest)

        assert result.valid
        assert result.state is ApprovalConsumptionState.CONSUMED
        assert not hasattr(result, "receipt_id")
        assert not replay.valid
        assert replay.reason is ApprovalReasonCode.INVALID_RECEIPT
    finally:
        manager.cleanup(handle)


def test_patch_approval_service_reports_only_exact_source_application_binding(
    tmp_path: Path,
) -> None:
    values = _system(tmp_path)
    _, _, manager, handle, stager, service, _, _, _, _, evidence = values
    try:
        assert service.is_bound_to_source_application(manager, handle, stager, evidence.run_id)
        assert not service.is_bound_to_source_application(manager, handle, stager, str(uuid4()))
        assert not service.is_bound_to_source_application(object(), handle, stager, evidence.run_id)
        assert not service.is_bound_to_source_application(
            manager, handle, object(), evidence.run_id
        )
    finally:
        manager.cleanup(handle)


def test_source_application_consume_rejects_legacy_v1_and_modified_v2_manifest(
    tmp_path: Path,
) -> None:
    values = _system(tmp_path)
    _, _, manager, handle, _, service, _, _, proposal, staged, evidence = values
    try:
        legacy = service.request_approval(proposal, staged, operation_id="legacy-v1")
        assert legacy.approved and legacy.manifest is not None
        denied = service.consume_source_application_approval(legacy.manifest)
        assert not denied.valid
        assert denied.reason is ApprovalReasonCode.INVALID_MANIFEST

        current = service.request_source_application_approval(
            proposal,
            staged,
            operation_id="modified-v2",
            verification_evidence=evidence,
        )
        assert current.approved and current.manifest is not None
        modified = replace(current.manifest, diff_digest="sha256:" + "e" * 64)
        changed = service.consume_source_application_approval(modified)
        assert not changed.valid
        assert changed.reason is ApprovalReasonCode.MANIFEST_CHANGED
        replay = service.request_source_application_approval(
            proposal,
            staged,
            operation_id="modified-v2",
            verification_evidence=evidence,
        )
        assert not replay.approved
        assert replay.reason is ApprovalReasonCode.REPLAYED
    finally:
        manager.cleanup(handle)


def test_source_application_consume_rejects_expired_and_revoked_receipts(tmp_path: Path) -> None:
    values = _system(tmp_path)
    _, _, manager, handle, _, service, _, _, proposal, staged, evidence = values
    try:
        expired = service.request_source_application_approval(
            proposal,
            staged,
            operation_id="expired-v2",
            verification_evidence=evidence,
        )
        assert expired.approved and expired.manifest is not None
        late = service.consume_source_application_approval(
            expired.manifest, now=expired.manifest.expires_at
        )
        assert not late.valid
        assert late.state is ApprovalConsumptionState.EXPIRED
        assert late.reason is ApprovalReasonCode.EXPIRED
        replay = service.request_source_application_approval(
            proposal,
            staged,
            operation_id="expired-v2",
            verification_evidence=evidence,
        )
        assert not replay.approved
        assert replay.reason is ApprovalReasonCode.REPLAYED

        revoked = service.request_source_application_approval(
            proposal,
            staged,
            operation_id="revoked-v2",
            verification_evidence=evidence,
        )
        assert revoked.approved and revoked.manifest is not None
        assert service.cancel() == 1
        unavailable = service.consume_source_application_approval(revoked.manifest)
        assert not unavailable.valid
        assert unavailable.state is ApprovalConsumptionState.REVOKED
        assert unavailable.reason is ApprovalReasonCode.CANCELLED
    finally:
        manager.cleanup(handle)


def test_terminal_cancellation_revokes_receipt_and_closes_approval_service(tmp_path: Path) -> None:
    values = _system(tmp_path)
    source, _, manager, handle, _, service, _, ledger, proposal, staged, _ = values
    try:
        approval = service.request_approval(proposal, staged, operation_id="cancel-operation")
        assert approval.approved and approval.manifest is not None

        assert service.cancel() == 1
        assert service.close() == 0
        assert (
            service.request_approval(proposal, staged, operation_id="later-operation").reason
            is ApprovalReasonCode.CANCELLED
        )
        assert service.apply_approved(approval.manifest).reason is ApprovalReasonCode.CANCELLED
        assert ledger.audit_records[-1].status.value == "revoked"
        assert (source / "src" / "target.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    finally:
        manager.cleanup(handle)


def test_cancellation_during_confirmation_prevents_late_receipt_issuance(tmp_path: Path) -> None:
    confirmer = _Confirm(block=True)
    values = _system(tmp_path, confirmer)
    _, _, manager, handle, _, service, _, ledger, proposal, staged, _ = values
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                service.request_approval,
                proposal,
                staged,
                operation_id="pending-operation",
            )
            assert confirmer.entered.wait(timeout=2)
            assert service.cancel() == 0
            confirmer.release.set()
            result = pending.result(timeout=2)

        assert not result.approved
        assert result.reason is ApprovalReasonCode.CANCELLED
        assert not any(record.receipt_id for record in ledger.audit_records)
    finally:
        confirmer.release.set()
        manager.cleanup(handle)


def test_cancellation_during_preview_prevents_confirmation_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _system(tmp_path)
    source, _, manager, handle, stager, service, confirmer, ledger, proposal, staged, _ = values
    generate_diff = stager.generate_diff

    def cancel_during_preview(*args, **kwargs):
        preview = generate_diff(*args, **kwargs)
        service.cancel()
        return preview

    monkeypatch.setattr(stager, "generate_diff", cancel_during_preview)
    try:
        result = service.request_approval(proposal, staged, operation_id="cancel-preview")

        assert not result.approved
        assert result.reason is ApprovalReasonCode.CANCELLED
        assert confirmer.calls == 0
        assert not any(record.receipt_id for record in ledger.audit_records)
        assert (source / "src" / "target.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    finally:
        manager.cleanup(handle)


def test_concurrent_duplicate_operation_does_not_issue_two_receipts(tmp_path: Path) -> None:
    class FirstConfirmationBlocks:
        def __init__(self) -> None:
            self.calls = 0
            self.entered = threading.Event()
            self.release = threading.Event()
            self.lock = threading.Lock()

        def confirm(self, *_args, **_kwargs):
            with self.lock:
                self.calls += 1
                should_block = self.calls == 1
            if should_block:
                self.entered.set()
                assert self.release.wait(timeout=2)
            return TrustedApprovalDecision(True)

    confirmer = FirstConfirmationBlocks()
    values = _system(tmp_path, confirmer)
    source, _, manager, handle, _, service, _, ledger, proposal, staged, _ = values
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(
                service.request_approval,
                proposal,
                staged,
                operation_id="same-operation",
            )
            assert confirmer.entered.wait(timeout=2)
            second = service.request_approval(
                proposal,
                staged,
                operation_id="same-operation",
            )
            confirmer.release.set()
            first_result = first.result(timeout=2)

        assert first_result.approved
        assert not second.approved
        assert second.reason is ApprovalReasonCode.OPERATION_IN_PROGRESS
        assert confirmer.calls == 1
        assert len([record for record in ledger.audit_records if record.receipt_id]) == 1
        assert (source / "src" / "target.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    finally:
        confirmer.release.set()
        manager.cleanup(handle)
