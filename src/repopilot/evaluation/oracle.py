"""Independent hidden-oracle execution in a distinct evaluator-owned sandbox workspace."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from repopilot.application.repair_loop import RepairLoopResult
from repopilot.evaluation.fixtures import tree_files, tree_sha256, verify_artifact
from repopilot.evaluation.models import BenchmarkCase, PrivateCaseArtifacts, SafeCheckEvidence
from repopilot.sandbox.docker_backend import DockerCliBackend, DockerContext
from repopilot.sandbox.execution import (
    CleanupStatus,
    ExecutionResult,
    ExecutionStatus,
    SandboxConfig,
    SandboxLimits,
    SandboxRequest,
    SandboxRunner,
    VerificationCommand,
)
from repopilot.sandbox.workspace import (
    WorkspaceHandle,
    WorkspaceManager,
    workspace_identity_for_handle,
)
from repopilot.security.capabilities import Capability
from repopilot.security.policy import AuthorizationContext, ExecutionWorkspace


@dataclass(frozen=True, slots=True)
class CandidateSnapshot:
    """Exact manager-read active workspace bytes captured before the caller cleans it up."""

    files: tuple[tuple[str, bytes], ...]
    candidate_path: str
    candidate_sha256: str
    snapshot_sha256: str


@dataclass(frozen=True, slots=True)
class OracleScore:
    """Content-minimized private scoring outcome with no hidden failure output."""

    task_passed: bool
    regression_passed: bool
    checks: tuple[SafeCheckEvidence, ...]
    real_backend_used: bool
    workspace_unchanged: bool
    failure_code: str | None = None


def capture_final_candidate(
    manager: WorkspaceManager,
    handle: WorkspaceHandle,
    case: BenchmarkCase,
    result: RepairLoopResult,
) -> CandidateSnapshot:
    """Capture only the declared single staged file after cross-checking typed evidence."""
    if not isinstance(result, RepairLoopResult) or result.candidate_count < 1:
        raise ValueError("no staged candidate is available for evaluation")
    if (
        result.source_application_enabled
        or result.source_unchanged is not True
        or result.final_candidate_sha256 is None
        or result.changed_paths != case.allowed_modification_paths
        or not result.attempts
        or result.attempts[-1].candidate_sha256 != result.final_candidate_sha256
        or result.attempts[-1].staging_status.value != "staged"
        or any(
            check.candidate_sha256 != result.final_candidate_sha256
            for check in result.attempts[-1].check_records
        )
    ):
        raise ValueError("repair result candidate evidence is inconsistent")
    integrity = manager.check_integrity(handle)
    if tuple(
        change.path for change in integrity.changes if change.kind.value == "modified"
    ) != case.allowed_modification_paths or any(
        change.kind.value != "modified" for change in integrity.changes
    ):
        raise ValueError("staged workspace contains changes outside the case allowlist")
    reader = manager.read_access(handle)
    files = tuple(
        (
            entry.path,
            reader.read_bytes(entry.path, max_bytes=reader.max_file_bytes).content,
        )
        for entry in handle.baseline.files
    )
    file_map = dict(files)
    candidate = file_map.get(case.allowed_modification_paths[0])
    if candidate is None or hashlib.sha256(candidate).hexdigest() != result.final_candidate_sha256:
        raise ValueError("staged candidate digest does not match repair result")
    digest = hashlib.sha256()
    for path, content in files:
        digest.update(path.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(content).digest())
    return CandidateSnapshot(
        files,
        case.allowed_modification_paths[0],
        result.final_candidate_sha256,
        digest.hexdigest(),
    )


async def score_candidate_with_docker(
    *,
    snapshot: CandidateSnapshot,
    case: BenchmarkCase,
    private_artifacts: PrivateCaseArtifacts,
    private_root: Path,
    benchmark_root: Path,
    image: str,
    docker_context: DockerContext | str,
    run_id: UUID,
    temp_root: Path | None = None,
    deadline_at: float | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> OracleScore:
    """Execute task and regression oracle files in a separate fixed-command Docker workspace."""
    if deadline_at is not None and monotonic() >= deadline_at:
        return OracleScore(False, False, (), False, True, "wall_time_deadline_exceeded")
    if not isinstance(snapshot, CandidateSnapshot):
        raise TypeError("candidate snapshot must be manager captured")
    _validate_snapshot(snapshot, case, benchmark_root)
    task_oracle = verify_artifact(
        private_root,
        private_artifacts.oracle("task").path,
        private_artifacts.oracle("task").sha256,
    )
    regression_oracle = verify_artifact(
        private_root,
        private_artifacts.oracle("regression").path,
        private_artifacts.oracle("regression").sha256,
    )
    files = dict(snapshot.files)
    private_targets = {
        "tests/oracle_private/test_task.py": task_oracle,
        "tests/oracle_private/test_regression.py": regression_oracle,
    }
    if any(
        path in files or any(path.startswith(f"{other}/") for other in files)
        for path in private_targets
    ):
        raise ValueError("fixture overlaps evaluator-private paths")
    files.update(private_targets)

    with tempfile.TemporaryDirectory(prefix="repopilot-eval-oracle-", dir=temp_root) as temp:
        temp_path = Path(temp)
        source = temp_path / "source"
        staging_parent = temp_path / "staging"
        _write_snapshot(source, files)
        staging_parent.mkdir(mode=0o700)
        manager = WorkspaceManager(
            temp_root=staging_parent,
            limits=None,
        )
        handle = manager.prepare(source)
        try:
            expected_paths = set(files)
            prepared_paths = {entry.path for entry in handle.baseline.files}
            if (
                prepared_paths != expected_paths
                or not manager.check_integrity(handle).matches_baseline
            ):
                raise ValueError("evaluator workspace does not match the expected snapshot")
            candidate_bytes = (
                manager.read_access(handle)
                .read_bytes(
                    snapshot.candidate_path, max_bytes=manager.read_access(handle).max_file_bytes
                )
                .content
            )
            if hashlib.sha256(candidate_bytes).hexdigest() != snapshot.candidate_sha256:
                raise ValueError("evaluator candidate digest does not match snapshot")
            runner = _sandbox_runner(
                manager,
                handle,
                run_id,
                image,
                docker_context,
                case,
            )
            results: list[ExecutionResult] = []
            for target in private_targets:
                remaining = None if deadline_at is None else deadline_at - monotonic()
                if remaining is not None and remaining <= 0:
                    return OracleScore(
                        False,
                        False,
                        tuple(_safe_evidence(item, snapshot.candidate_sha256) for item in results),
                        runner.is_trusted_real_backend
                        and all(_has_real_evidence(item, runner.image_digest) for item in results),
                        manager.check_integrity(handle).matches_baseline,
                        "wall_time_deadline_exceeded",
                    )
                results.append(
                    await runner.run(
                        SandboxRequest(VerificationCommand.PYTEST, (target,)),
                        timeout_seconds=(
                            None
                            if remaining is None
                            else min(case.resource_limits.timeout_seconds, remaining)
                        ),
                    )
                )
                if deadline_at is not None and monotonic() >= deadline_at:
                    return OracleScore(
                        False,
                        False,
                        tuple(_safe_evidence(item, snapshot.candidate_sha256) for item in results),
                        runner.is_trusted_real_backend
                        and all(_has_real_evidence(item, runner.image_digest) for item in results),
                        manager.check_integrity(handle).matches_baseline,
                        "wall_time_deadline_exceeded",
                    )
            integrity = manager.check_integrity(handle)
            workspace_unchanged = integrity.matches_baseline
            real = runner.is_trusted_real_backend and all(
                _has_real_evidence(result, runner.image_digest) for result in results
            )
            same_snapshot = (
                results[0].workspace_sha256 is not None
                and results[0].workspace_sha256 == results[1].workspace_sha256
            )
            task_passed = (
                real
                and workspace_unchanged
                and same_snapshot
                and results[0].status is ExecutionStatus.PASSED
            )
            regression_passed = (
                real
                and workspace_unchanged
                and same_snapshot
                and results[1].status is ExecutionStatus.PASSED
            )
            checks = tuple(_safe_evidence(item, snapshot.candidate_sha256) for item in results)
            if deadline_at is not None and monotonic() >= deadline_at:
                return OracleScore(
                    False,
                    False,
                    checks,
                    real,
                    workspace_unchanged,
                    "wall_time_deadline_exceeded",
                )
            return OracleScore(task_passed, regression_passed, checks, real, workspace_unchanged)
        finally:
            manager.close()


def _sandbox_runner(
    manager: WorkspaceManager,
    handle: WorkspaceHandle,
    run_id: UUID,
    image: str,
    docker_context: DockerContext | str,
    case: BenchmarkCase,
) -> SandboxRunner:
    identity = workspace_identity_for_handle(handle)
    authorization = AuthorizationContext(
        str(run_id),
        handle.staging_root,
        ExecutionWorkspace.SANDBOX,
        identity,
        frozenset({Capability.SANDBOXED_TEST_EXECUTION}),
    )
    return SandboxRunner(
        manager,
        handle,
        authorization,
        SandboxConfig(image),
        DockerCliBackend(docker_context),
        limits=SandboxLimits(
            timeout_seconds=case.resource_limits.timeout_seconds,
            memory_bytes=case.resource_limits.memory_bytes,
            cpu_count=float(case.resource_limits.cpu_count),
            pids=case.resource_limits.pids,
            tmpfs_bytes=case.resource_limits.tmpfs_bytes,
            output_bytes=case.resource_limits.output_bytes,
        ),
    )


def _validate_snapshot(
    snapshot: CandidateSnapshot,
    case: BenchmarkCase,
    benchmark_root: Path,
) -> None:
    if snapshot.candidate_path != case.allowed_modification_paths[0]:
        raise ValueError("candidate path does not match the case allowlist")
    if len({path for path, _ in snapshot.files}) != len(snapshot.files):
        raise ValueError("candidate snapshot has duplicate paths")
    content_by_path = dict(snapshot.files)
    candidate = content_by_path.get(snapshot.candidate_path)
    if candidate is None or hashlib.sha256(candidate).hexdigest() != snapshot.candidate_sha256:
        raise ValueError("candidate digest does not match snapshot bytes")
    digest = hashlib.sha256()
    for path, content in snapshot.files:
        if (
            not path
            or path.startswith(("/", "\\"))
            or "\\" in path
            or ":" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
        ):
            raise ValueError("candidate snapshot contains an unsafe path")
        digest.update(path.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(content).digest())
    if digest.hexdigest() != snapshot.snapshot_sha256:
        raise ValueError("candidate snapshot digest is inconsistent")
    fixture_root = benchmark_root / case.fixture_ref
    expected_files = dict(tree_files(fixture_root))
    snapshot_files = dict(snapshot.files)
    if (
        tree_sha256(fixture_root) != case.fixture_sha256
        or set(snapshot_files) != set(expected_files)
        or any(
            content != expected_files[path]
            for path, content in snapshot_files.items()
            if path != case.allowed_modification_paths[0]
        )
    ):
        raise ValueError("candidate snapshot does not match the finalized fixture workspace")


def _has_real_evidence(result: ExecutionResult, expected_image_digest: str) -> bool:
    return (
        result.status in (ExecutionStatus.PASSED, ExecutionStatus.COMMAND_FAILED)
        and result.exit_code is not None
        and not result.output_truncated
        and result.cleanup is CleanupStatus.REMOVED
        and result.real_container
        and result.isolation_inspected
        and result.image_digest == expected_image_digest
        and result.workspace_sha256 is not None
        and result.container_created
        and result.execution_started
        and result.execution_duration_seconds is not None
        and result.execution_duration_seconds >= 0
        and result.timeout_phase is None
    )


def _safe_evidence(result: ExecutionResult, candidate_sha256: str) -> SafeCheckEvidence:
    return SafeCheckEvidence(
        command=result.command.value,
        status=result.status.value,
        exit_code=result.exit_code,
        real_container=result.real_container,
        isolation_inspected=result.isolation_inspected,
        cleanup=result.cleanup.value,
        duration_seconds=result.duration_seconds,
        image_digest=result.image_digest,
        candidate_sha256=candidate_sha256,
        workspace_sha256=result.workspace_sha256,
        output_truncated=result.output_truncated,
        container_created=result.container_created,
        execution_started=result.execution_started,
        timeout_phase=None if result.timeout_phase is None else result.timeout_phase.value,
    )


def _write_snapshot(root: Path, files: dict[str, bytes]) -> None:
    root.mkdir(mode=0o700)
    canonical_root = root.resolve(strict=True)
    for relative, content in sorted(files.items()):
        if (
            not relative
            or relative.startswith(("/", "\\"))
            or "\\" in relative
            or ":" in relative
            or any(part in {"", ".", ".."} for part in relative.split("/"))
        ):
            raise ValueError("snapshot path is invalid")
        target = canonical_root.joinpath(*relative.split("/"))
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if (
            target.exists()
            or target.is_symlink()
            or not target.parent.resolve(strict=True).is_relative_to(canonical_root)
        ):
            raise ValueError("snapshot target is not a fresh in-root file")
        descriptor = os.open(
            target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600
        )
        try:
            view = memoryview(content)
            while view:
                written = os.write(descriptor, view)
                view = view[written:]
        finally:
            os.close(descriptor)
