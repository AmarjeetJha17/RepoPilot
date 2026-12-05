"""Canonical, candidate-bound projection of complete trusted verification evidence."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from repopilot.application.repair_loop import (
    RepairLoopResult,
    RepairOutcome,
    RepairState,
)
from repopilot.sandbox.docker_backend import DockerContext
from repopilot.sandbox.execution import (
    CleanupStatus,
    ExecutionStatus,
    VerificationCommand,
)
from repopilot.sandbox.workspace import (
    WorkspaceHandle,
    WorkspaceManager,
    workspace_identity_for_handle,
)

if TYPE_CHECKING:
    from repopilot.sandbox.execution import SandboxRunner

_IMAGE_DIGEST = re.compile(r"^sha256:[a-f0-9]{64}$")
_CANDIDATE_DIGEST = re.compile(r"^[a-f0-9]{64}$")
VERIFICATION_CHECK_SET: Literal["python-syntax-pytest-v1"] = "python-syntax-pytest-v1"
_ISSUANCE_SEAL = object()


class VerificationEvidenceError(ValueError):
    """Safe verification-evidence rejection with a stable reason code."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class VerificationCheckEvidence:
    command: str
    relative_paths: tuple[str, ...]
    candidate_sha256: str
    status: str
    exit_code: int
    cleanup: str
    image_digest: str
    workspace_sha256: str
    duration_millis: int
    real_container: bool
    isolation_inspected: bool
    container_created: bool
    execution_started: bool


@dataclass(frozen=True, slots=True, init=False)
class VerifiedCandidateEvidence:
    """Redacted, deterministic verification proof projection; never raw test output."""

    run_id: str
    workspace_identity: str
    candidate_path: str
    candidate_revision: int
    candidate_sha256: str
    backend_identity: Literal["docker-cli"]
    docker_context: Literal["rootless"]
    image_digest: str
    workspace_sha256: str
    check_set_id: Literal["python-syntax-pytest-v1"]
    checks: tuple[VerificationCheckEvidence, VerificationCheckEvidence]
    completed: bool
    passed: bool
    cleanup: Literal["removed"]
    source_integrity: Literal["unchanged"]

    def __init__(
        self,
        run_id: str,
        workspace_identity: str,
        candidate_path: str,
        candidate_revision: int,
        candidate_sha256: str,
        backend_identity: Literal["docker-cli"],
        docker_context: Literal["rootless"],
        image_digest: str,
        workspace_sha256: str,
        check_set_id: Literal["python-syntax-pytest-v1"],
        checks: tuple[VerificationCheckEvidence, VerificationCheckEvidence],
        completed: bool,
        passed: bool,
        cleanup: Literal["removed"],
        source_integrity: Literal["unchanged"],
        *,
        _seal: object,
    ) -> None:
        if _seal is not _ISSUANCE_SEAL:
            raise ValueError("verification_evidence_requires_trusted_capture")
        for name, value in locals().copy().items():
            if name not in {"self", "_seal"}:
                object.__setattr__(self, name, value)
        self.__post_init__()

    def __post_init__(self) -> None:
        if (
            not self.run_id
            or not self.workspace_identity.startswith("workspace:")
            or not _valid_source_path(self.candidate_path)
            or self.candidate_revision < 0
            or _CANDIDATE_DIGEST.fullmatch(self.candidate_sha256) is None
            or _IMAGE_DIGEST.fullmatch(self.image_digest) is None
            or _CANDIDATE_DIGEST.fullmatch(self.workspace_sha256) is None
            or self.docker_context != DockerContext.ROOTLESS.value
            or not self.completed
            or not self.passed
            or len(self.checks) != 2
        ):
            raise ValueError("invalid_verified_candidate_evidence")

    def canonical_json(self) -> str:
        payload = {
            "schema": "repopilot.verified-candidate-evidence.v1",
            "run_id": self.run_id,
            "workspace_identity": self.workspace_identity,
            "candidate_path": self.candidate_path,
            "candidate_revision": self.candidate_revision,
            "candidate_sha256": self.candidate_sha256,
            "backend_identity": self.backend_identity,
            "docker_context": self.docker_context,
            "image_digest": self.image_digest,
            "workspace_sha256": self.workspace_sha256,
            "check_set_id": self.check_set_id,
            "checks": [
                {
                    "command": check.command,
                    "relative_paths": list(check.relative_paths),
                    "candidate_sha256": check.candidate_sha256,
                    "status": check.status,
                    "exit_code": check.exit_code,
                    "cleanup": check.cleanup,
                    "image_digest": check.image_digest,
                    "workspace_sha256": check.workspace_sha256,
                    "duration_millis": check.duration_millis,
                    "real_container": check.real_container,
                    "isolation_inspected": check.isolation_inspected,
                    "container_created": check.container_created,
                    "execution_started": check.execution_started,
                }
                for check in self.checks
            ],
            "completed": self.completed,
            "passed": self.passed,
            "cleanup": self.cleanup,
            "source_integrity": self.source_integrity,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    @property
    def digest(self) -> str:
        return f"sha256:{hashlib.sha256(self.canonical_json().encode()).hexdigest()}"

    @classmethod
    def capture(
        cls,
        result: RepairLoopResult,
        sandbox: SandboxRunner,
        manager: WorkspaceManager,
        handle: WorkspaceHandle,
        *,
        expected_candidate_sha256: str,
        expected_candidate_revision: int,
        expected_approved_image_digest: str,
    ) -> VerifiedCandidateEvidence:
        """Project only the last complete real Docker verification of the current candidate."""
        if not sandbox.is_trusted_real_backend:
            raise VerificationEvidenceError("verification_backend_untrusted")
        if sandbox.docker_context != DockerContext.ROOTLESS.value:
            raise VerificationEvidenceError("verification_docker_context_untrusted")
        if not sandbox.is_bound_to_run(manager, handle, str(result.run_id)):
            raise VerificationEvidenceError("verification_run_workspace_mismatch")
        if (
            result.outcome is not RepairOutcome.VERIFIED_CHECKS_PASSED
            or result.final_state is not RepairState.VERIFIED
            or not result.all_required_checks_passed
            or not result.real_backend_used
            or result.cleanup_status is not CleanupStatus.REMOVED
            or result.source_unchanged is not True
            or not result.attempts
            or result.final_candidate_sha256 != expected_candidate_sha256
            or _CANDIDATE_DIGEST.fullmatch(expected_candidate_sha256) is None
        ):
            raise VerificationEvidenceError("verification_incomplete_or_stale")
        attempt = result.attempts[-1]
        if (
            attempt.attempt != expected_candidate_revision
            or attempt.status != "verified"
            or attempt.candidate_sha256 != expected_candidate_sha256
            or attempt.staging_status.value != "staged"
            or tuple(item.command for item in attempt.check_records)
            != (VerificationCommand.PYTHON_SYNTAX, VerificationCommand.PYTEST)
            or len(attempt.check_records) != 2
            or len(result.changed_paths) != 1
            or not _valid_source_path(result.changed_paths[0])
        ):
            raise VerificationEvidenceError("verification_candidate_mismatch")

        expected_workspace = sandbox.workspace_sha256()
        reader = manager.read_access(handle)
        staged_candidate = reader.read_bytes(
            result.changed_paths[0], max_bytes=reader.max_file_bytes
        )
        if (
            staged_candidate.truncated
            or hashlib.sha256(staged_candidate.content).hexdigest() != expected_candidate_sha256
        ):
            raise VerificationEvidenceError("verification_candidate_mismatch")
        image_digest = sandbox.image_digest
        if _IMAGE_DIGEST.fullmatch(image_digest) is None:
            raise VerificationEvidenceError("verification_image_invalid")
        if (
            _IMAGE_DIGEST.fullmatch(expected_approved_image_digest) is None
            or image_digest != expected_approved_image_digest
        ):
            raise VerificationEvidenceError("verification_image_not_approved")
        with sandbox._evidence_lock:
            observed = tuple(sandbox._verification_results)
        if len(observed) != 2:
            raise VerificationEvidenceError("verification_execution_attestation_missing")
        checks: list[VerificationCheckEvidence] = []
        for record, execution, command in zip(
            attempt.check_records,
            observed,
            (VerificationCommand.PYTHON_SYNTAX, VerificationCommand.PYTEST),
            strict=True,
        ):
            if (
                execution.command is not command
                or execution.relative_paths != record.relative_paths
                or execution.status is not record.status
                or execution.exit_code != record.exit_code
                or execution.cleanup is not record.cleanup
                or execution.real_container != record.real_container
                or execution.isolation_inspected != record.isolation_inspected
                or execution.image_digest != record.image_digest
                or execution.workspace_sha256 != record.workspace_sha256
                or execution.container_created != record.container_created
                or execution.execution_started != record.execution_started
                or execution.output_truncated != record.output_truncated
                or (None if execution.timeout_phase is None else execution.timeout_phase.value)
                != record.timeout_phase
                or round(execution.duration_seconds * 1000) != round(record.duration_seconds * 1000)
                or record.command is not command
                or not record.relative_paths
                or any(not _valid_check_path(path) for path in record.relative_paths)
                or (
                    command is VerificationCommand.PYTHON_SYNTAX
                    and record.relative_paths != (result.changed_paths[0],)
                )
                or (
                    command is VerificationCommand.PYTEST
                    and any(not path.startswith("tests/") for path in record.relative_paths)
                )
                or record.candidate_sha256 != expected_candidate_sha256
                or record.status is not ExecutionStatus.PASSED
                or record.exit_code != 0
                or record.cleanup is not CleanupStatus.REMOVED
                or record.output_truncated
                or not record.real_container
                or not record.isolation_inspected
                or record.image_digest != image_digest
                or record.workspace_sha256 != expected_workspace
                or not record.container_created
                or not record.execution_started
                or record.timeout_phase is not None
                or record.duration_seconds < 0
                or record.duration_seconds > 600
            ):
                raise VerificationEvidenceError("verification_check_incomplete")
            checks.append(
                VerificationCheckEvidence(
                    command=record.command.value,
                    relative_paths=record.relative_paths,
                    candidate_sha256=record.candidate_sha256,
                    status=record.status.value,
                    exit_code=record.exit_code,
                    cleanup=record.cleanup.value,
                    image_digest=record.image_digest,
                    workspace_sha256=record.workspace_sha256,
                    duration_millis=round(record.duration_seconds * 1000),
                    real_container=record.real_container,
                    isolation_inspected=record.isolation_inspected,
                    container_created=record.container_created,
                    execution_started=record.execution_started,
                )
            )
        if checks[0].workspace_sha256 != checks[1].workspace_sha256:
            raise VerificationEvidenceError("verification_workspace_mismatch")
        return cls(
            run_id=str(result.run_id),
            workspace_identity=workspace_identity_for_handle(handle),
            candidate_path=result.changed_paths[0],
            candidate_revision=attempt.attempt,
            candidate_sha256=expected_candidate_sha256,
            backend_identity="docker-cli",
            docker_context="rootless",
            image_digest=image_digest,
            workspace_sha256=expected_workspace,
            check_set_id=VERIFICATION_CHECK_SET,
            checks=(checks[0], checks[1]),
            completed=True,
            passed=True,
            cleanup="removed",
            source_integrity="unchanged",
            _seal=_ISSUANCE_SEAL,
        )


def _valid_source_path(value: str) -> bool:
    return (
        value.startswith("src/")
        and value.endswith(".py")
        and len(value.split("/")) == 2
        and all(part not in {"", ".", ".."} for part in value.split("/"))
        and "\\" not in value
        and ":" not in value
    )


def _valid_check_path(value: str) -> bool:
    return (
        bool(value)
        and not value.startswith(("/", "\\"))
        and "\\" not in value
        and ":" not in value
        and all(part not in {"", ".", ".."} for part in value.split("/"))
    )


def current_workspace_sha256(manager: WorkspaceManager, handle: WorkspaceHandle) -> str:
    """Recompute the same bounded staged-tree identity used by SandboxRunner."""
    reader = manager.read_access(handle)
    digest = hashlib.sha256()
    for item in handle.baseline.files:
        content = reader.read_bytes(item.path, max_bytes=reader.max_file_bytes).content
        digest.update(item.path.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()
