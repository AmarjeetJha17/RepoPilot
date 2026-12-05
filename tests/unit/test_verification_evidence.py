"""Canonical candidate-bound verification evidence projection tests."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from repopilot.application.patch_proposals import PatchProposalStatus
from repopilot.application.repair_loop import (
    RepairAttemptRecord,
    RepairCheckRecord,
    RepairLoopResult,
    RepairOutcome,
    RepairState,
)
from repopilot.application.verification_evidence import (
    VerificationEvidenceError,
    VerifiedCandidateEvidence,
)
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
from repopilot.sandbox.patches import PatchStagingStatus
from repopilot.sandbox.workspace import WorkspaceManager, workspace_identity_for_handle
from repopilot.sandbox.write_access import WorkspaceWriteAccess
from repopilot.security.capabilities import Capability
from repopilot.security.policy import AuthorizationContext, ExecutionWorkspace

pytestmark = pytest.mark.unit

_IMAGE = "test.invalid/repopilot@sha256:" + "a" * 64


class _InjectedBackend:
    pass


def _runner(
    manager: WorkspaceManager,
    handle,
    run_id,
    backend=None,
    docker_context: DockerContext = DockerContext.ROOTLESS,
) -> SandboxRunner:
    authorization = AuthorizationContext(
        run_id=str(run_id),
        workspace_root=handle.staging_root,
        workspace=ExecutionWorkspace.SANDBOX,
        workspace_identity=workspace_identity_for_handle(handle),
        allowed_capabilities=frozenset({Capability.SANDBOXED_TEST_EXECUTION}),
    )
    return SandboxRunner(
        manager,
        handle,
        authorization,
        SandboxConfig(_IMAGE),
        DockerCliBackend(docker_context) if backend is None else backend,
    )


def _result(sandbox: SandboxRunner, run_id, candidate_sha: str) -> RepairLoopResult:
    # These injected backend results exercise serialization only; no Docker command is run.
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
            execution_duration_seconds=0.1,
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
                actual = await sandbox.run(SandboxRequest(command, paths))
                assert actual.status is ExecutionStatus.PASSED

        asyncio.run(run_checks())
    checks = tuple(
        RepairCheckRecord(
            command=item.command,
            relative_paths=item.relative_paths,
            candidate_sha256=candidate_sha,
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
            timeout_phase=None,
        )
        for item in sandbox._verification_results
    )
    attempt = RepairAttemptRecord(
        attempt=0,
        baseline_sha256="b" * 64,
        candidate_sha256=candidate_sha,
        previous_sha256=None,
        staging_status=PatchStagingStatus.STAGED,
        check_records=checks,
        status="verified",
    )
    return RepairLoopResult(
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
        final_candidate_sha256=candidate_sha,
        diff=None,
        real_backend_used=True,
        image_digest=sandbox.image_digest,
        cleanup_status=CleanupStatus.REMOVED,
        all_required_checks_passed=True,
        source_unchanged=True,
    )


def _prepared(tmp_path: Path):
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    (source / "src" / "target.py").write_text("VALUE = 1\n", encoding="utf-8")
    (source / "tests").mkdir()
    (source / "tests" / "test_public.py").write_text(
        "def test_placeholder():\n    assert True\n", encoding="utf-8"
    )
    staging = tmp_path / "staging"
    staging.mkdir()
    manager = WorkspaceManager(temp_root=staging)
    handle = manager.prepare(source)
    WorkspaceWriteAccess(manager, handle).replace_bytes(
        "src/target.py",
        expected_sha256=hashlib.sha256(b"VALUE = 1\n").hexdigest(),
        content=b"VALUE = 2\n",
        max_original_bytes=1_000_000,
        max_replacement_bytes=1_000_000,
    )
    return manager, handle


def test_complete_current_real_evidence_has_deterministic_redacted_digest(tmp_path: Path) -> None:
    manager, handle = _prepared(tmp_path)
    run_id = uuid4()
    sandbox = _runner(manager, handle, run_id)
    candidate_sha = hashlib.sha256(b"VALUE = 2\n").hexdigest()
    result = _result(sandbox, run_id, candidate_sha)
    try:
        first = VerifiedCandidateEvidence.capture(
            result,
            sandbox,
            manager,
            handle,
            expected_candidate_sha256=candidate_sha,
            expected_candidate_revision=0,
            expected_approved_image_digest=sandbox.image_digest,
        )
        second = VerifiedCandidateEvidence.capture(
            result,
            sandbox,
            manager,
            handle,
            expected_candidate_sha256=candidate_sha,
            expected_candidate_revision=0,
            expected_approved_image_digest=sandbox.image_digest,
        )

        assert first.digest == second.digest
        assert first.candidate_path == "src/target.py"
        assert first.check_set_id == "python-syntax-pytest-v1"
        assert first.docker_context == "rootless"
        assert '"docker_context":"rootless"' in first.canonical_json()
        assert "stdout" not in first.canonical_json()
        assert str(tmp_path) not in first.canonical_json()
    finally:
        manager.cleanup(handle)


def test_injected_backend_cannot_create_real_verification_evidence(tmp_path: Path) -> None:
    manager, handle = _prepared(tmp_path)
    run_id = uuid4()
    sandbox = _runner(manager, handle, run_id, backend=_InjectedBackend())
    candidate_sha = hashlib.sha256(b"VALUE = 2\n").hexdigest()
    try:
        with pytest.raises(VerificationEvidenceError, match="verification_backend_untrusted"):
            VerifiedCandidateEvidence.capture(
                None,
                sandbox,
                manager,
                handle,
                expected_candidate_sha256=candidate_sha,
                expected_candidate_revision=0,
                expected_approved_image_digest=sandbox.image_digest,
            )
    finally:
        manager.cleanup(handle)


def test_synthetic_result_without_runner_execution_attestation_is_rejected(tmp_path: Path) -> None:
    manager, handle = _prepared(tmp_path)
    run_id = uuid4()
    sandbox = _runner(manager, handle, run_id)
    candidate_sha = hashlib.sha256(b"VALUE = 2\n").hexdigest()
    result = _result(sandbox, run_id, candidate_sha)
    sandbox.begin_verification_sequence()
    try:
        with pytest.raises(
            VerificationEvidenceError,
            match="verification_execution_attestation_missing",
        ):
            VerifiedCandidateEvidence.capture(
                result,
                sandbox,
                manager,
                handle,
                expected_candidate_sha256=candidate_sha,
                expected_candidate_revision=0,
                expected_approved_image_digest=sandbox.image_digest,
            )
    finally:
        manager.cleanup(handle)


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"final_candidate_sha256": "c" * 64}, "verification_incomplete_or_stale"),
        ({"source_unchanged": None}, "verification_incomplete_or_stale"),
        ({"cleanup_status": CleanupStatus.FAILED}, "verification_incomplete_or_stale"),
        ({"real_backend_used": False}, "verification_incomplete_or_stale"),
    ],
)
def test_incomplete_or_stale_run_result_is_rejected(
    tmp_path: Path, changes: dict[str, object], expected: str
) -> None:
    manager, handle = _prepared(tmp_path)
    run_id = uuid4()
    sandbox = _runner(manager, handle, run_id)
    candidate_sha = hashlib.sha256(b"VALUE = 2\n").hexdigest()
    result = replace(_result(sandbox, run_id, candidate_sha), **changes)
    try:
        with pytest.raises(VerificationEvidenceError, match=expected):
            VerifiedCandidateEvidence.capture(
                result,
                sandbox,
                manager,
                handle,
                expected_candidate_sha256=candidate_sha,
                expected_candidate_revision=0,
                expected_approved_image_digest=sandbox.image_digest,
            )
    finally:
        manager.cleanup(handle)


def test_wrong_candidate_revision_and_changed_check_are_rejected(tmp_path: Path) -> None:
    manager, handle = _prepared(tmp_path)
    run_id = uuid4()
    sandbox = _runner(manager, handle, run_id)
    candidate_sha = hashlib.sha256(b"VALUE = 2\n").hexdigest()
    result = _result(sandbox, run_id, candidate_sha)
    try:
        with pytest.raises(VerificationEvidenceError, match="verification_candidate_mismatch"):
            VerifiedCandidateEvidence.capture(
                result,
                sandbox,
                manager,
                handle,
                expected_candidate_sha256=candidate_sha,
                expected_candidate_revision=1,
                expected_approved_image_digest=sandbox.image_digest,
            )

        last_attempt = result.attempts[-1]
        failed = replace(last_attempt.check_records[1], image_digest="sha256:" + "c" * 64)
        bad = replace(
            result,
            attempts=(
                replace(last_attempt, check_records=(last_attempt.check_records[0], failed)),
            ),
        )
        with pytest.raises(VerificationEvidenceError, match="verification_check_incomplete"):
            VerifiedCandidateEvidence.capture(
                bad,
                sandbox,
                manager,
                handle,
                expected_candidate_sha256=candidate_sha,
                expected_candidate_revision=0,
                expected_approved_image_digest=sandbox.image_digest,
            )
    finally:
        manager.cleanup(handle)


def test_evidence_rejects_a_foreign_manager_and_a_foreign_run(tmp_path: Path) -> None:
    manager, handle = _prepared(tmp_path / "first")
    other_manager, other_handle = _prepared(tmp_path / "second")
    run_id = uuid4()
    sandbox = _runner(manager, handle, run_id)
    candidate_sha = hashlib.sha256(b"VALUE = 2\n").hexdigest()
    result = _result(sandbox, run_id, candidate_sha)
    try:
        with pytest.raises(VerificationEvidenceError, match="verification_run_workspace_mismatch"):
            VerifiedCandidateEvidence.capture(
                result,
                sandbox,
                other_manager,
                other_handle,
                expected_candidate_sha256=candidate_sha,
                expected_candidate_revision=0,
                expected_approved_image_digest=sandbox.image_digest,
            )

        foreign_run = replace(result, run_id=uuid4())
        with pytest.raises(VerificationEvidenceError, match="verification_run_workspace_mismatch"):
            VerifiedCandidateEvidence.capture(
                foreign_run,
                sandbox,
                manager,
                handle,
                expected_candidate_sha256=candidate_sha,
                expected_candidate_revision=0,
                expected_approved_image_digest=sandbox.image_digest,
            )
    finally:
        manager.cleanup(handle)
        other_manager.cleanup(other_handle)


def test_non_rootless_context_cannot_issue_verified_evidence(tmp_path: Path) -> None:
    manager, handle = _prepared(tmp_path)
    run_id = uuid4()
    sandbox = _runner(manager, handle, run_id, docker_context=DockerContext.DEFAULT)
    candidate_sha = hashlib.sha256(b"VALUE = 2\n").hexdigest()
    result = _result(sandbox, run_id, candidate_sha)
    try:
        with pytest.raises(
            VerificationEvidenceError, match="verification_docker_context_untrusted"
        ):
            VerifiedCandidateEvidence.capture(
                result,
                sandbox,
                manager,
                handle,
                expected_candidate_sha256=candidate_sha,
                expected_candidate_revision=0,
                expected_approved_image_digest=sandbox.image_digest,
            )
    finally:
        manager.cleanup(handle)


def test_runner_image_must_match_independently_approved_digest(tmp_path: Path) -> None:
    manager, handle = _prepared(tmp_path)
    run_id = uuid4()
    sandbox = _runner(manager, handle, run_id)
    candidate_sha = hashlib.sha256(b"VALUE = 2\n").hexdigest()
    result = _result(sandbox, run_id, candidate_sha)
    try:
        with pytest.raises(VerificationEvidenceError, match="verification_image_not_approved"):
            VerifiedCandidateEvidence.capture(
                result,
                sandbox,
                manager,
                handle,
                expected_candidate_sha256=candidate_sha,
                expected_candidate_revision=0,
                expected_approved_image_digest="sha256:" + "b" * 64,
            )
    finally:
        manager.cleanup(handle)
