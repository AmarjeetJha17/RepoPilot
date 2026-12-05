"""Policy-gated, bounded execution of fixed verification commands."""

from __future__ import annotations

import asyncio
import hashlib
import re
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from repopilot.agent.contracts import ToolCall
from repopilot.sandbox.workspace import (
    IntegrityChangeKind,
    WorkspaceError,
    WorkspaceHandle,
    WorkspaceManager,
    workspace_identity_for_handle,
)
from repopilot.security.capabilities import Capability
from repopilot.security.policy import (
    AuthorizationContext,
    DefaultPolicyEngine,
    ExecutionWorkspace,
    PolicyDecision,
)
from repopilot.tools.definition import ToolDefinition
from repopilot.tools.registry import ToolRegistry

_IMAGE_DIGEST = re.compile(r"^[\w./:-]+@sha256:[a-fA-F0-9]{64}$")
_MAX_PATHS = 64
_MAX_OUTPUT_BYTES = 256 * 1024
CONTAINER_SETUP_TIMEOUT_SECONDS = 30.0
CONTAINER_STARTUP_TIMEOUT_SECONDS = 30.0
_EXECUTION_REPORTING_GRACE_SECONDS = 12.0


class VerificationCommand(StrEnum):
    """The only command families accepted by this runner."""

    PYTHON_SYNTAX = "python-syntax"
    PYTEST = "pytest"


class ExecutionStatus(StrEnum):
    """Safe, stable execution outcomes."""

    PASSED = "passed"
    COMMAND_FAILED = "command_failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    RESOURCE_LIMIT = "resource_limit"
    DENIED = "denied"
    UNSUPPORTED = "unsupported"
    INFRASTRUCTURE_ERROR = "infrastructure_error"
    CLEANUP_FAILED = "cleanup_failed"


class CleanupStatus(StrEnum):
    NOT_CREATED = "not_created"
    REMOVED = "removed"
    FAILED = "failed"


class ExecutionTimeoutPhase(StrEnum):
    """Safe lifecycle stage at which a bounded operation expired."""

    CONTAINER_SETUP = "container_setup"
    CONTAINER_STARTUP = "container_startup"
    WORKLOAD_EXECUTION = "workload_execution"
    BACKEND_OPERATION = "backend_operation"


class SandboxUnsupportedError(RuntimeError):
    """The host or Docker isolation mode cannot satisfy the runner contract."""


class SandboxCleanupError(RuntimeError):
    """A created or partially created container could not be safely removed."""


class SandboxExecutionTimeout(TimeoutError):
    """Bounded timeout result with evidence about whether a real workload started."""

    def __init__(
        self,
        phase: ExecutionTimeoutPhase,
        *,
        execution_started: bool = False,
        real_container: bool = False,
        isolation_inspected: bool = False,
        execution_duration_seconds: float | None = None,
    ) -> None:
        super().__init__(phase.value)
        self.phase = phase
        self.execution_started = execution_started
        self.real_container = real_container
        self.isolation_inspected = isolation_inspected
        self.execution_duration_seconds = execution_duration_seconds


@dataclass(frozen=True, slots=True)
class SandboxLimits:
    """Hard upper bounds; callers cannot raise limits above these defaults."""

    timeout_seconds: float = 120.0
    memory_bytes: int = 1_073_741_824
    cpu_count: float = 1.0
    pids: int = 128
    tmpfs_bytes: int = 67_108_864
    output_bytes: int = _MAX_OUTPUT_BYTES

    def __post_init__(self) -> None:
        if not 0 < self.timeout_seconds <= 600:
            raise ValueError("Execution timeout must be within 1..600 seconds.")
        if not 16_777_216 <= self.memory_bytes <= 4_294_967_296:
            raise ValueError("Memory limit is outside the supported range.")
        if not 0 < self.cpu_count <= 4:
            raise ValueError("CPU limit is outside the supported range.")
        if not 16 <= self.pids <= 512:
            raise ValueError("PID limit is outside the supported range.")
        if not 1_048_576 <= self.tmpfs_bytes <= 536_870_912:
            raise ValueError("Temporary filesystem limit is outside the supported range.")
        if not 1024 <= self.output_bytes <= _MAX_OUTPUT_BYTES:
            raise ValueError("Output limit is outside the supported range.")


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    """Trusted operator configuration. No image is pulled implicitly."""

    image: str

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not _IMAGE_DIGEST.fullmatch(self.image):
            raise ValueError("Sandbox image must use an immutable sha256 digest.")


@dataclass(frozen=True, slots=True)
class SandboxRequest:
    """Validated application request; paths are relative staging paths."""

    command: VerificationCommand
    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.command, VerificationCommand):
            raise ValueError("Unsupported verification command.")
        if not isinstance(self.paths, tuple) or not 1 <= len(self.paths) <= _MAX_PATHS:
            raise ValueError("A bounded tuple of target paths is required.")
        if any(
            not isinstance(path, str)
            or not path
            or path.startswith(("/", "\\"))
            or "\\" in path
            or ":" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
            or "\x00" in path
            for path in self.paths
        ):
            raise ValueError("Target paths must be normalized workspace-relative paths.")
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("Target paths must be unique.")


@dataclass(frozen=True, slots=True)
class ContainerSpec:
    """Complete trusted container configuration passed to a backend."""

    execution_id: str
    image: str
    staging_root: Path
    argv: tuple[str, ...]
    limits: SandboxLimits


@dataclass(frozen=True, slots=True)
class BackendExecution:
    exit_code: int
    stdout: str
    stderr: str
    truncated: bool = False
    resource_limited: bool = False
    real_container: bool = False
    isolation_inspected: bool = False
    execution_started: bool = False
    execution_duration_seconds: float | None = None


class SandboxBackend(Protocol):
    """Narrow lifecycle interface; implementations must remove only owned IDs."""

    async def create(self, spec: ContainerSpec) -> str: ...

    async def execute(
        self, container_id: str, max_runtime: float, output_limit: int
    ) -> BackendExecution: ...

    async def cleanup(self, container_id: str, max_runtime: float) -> bool: ...


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    execution_id: str
    command: VerificationCommand
    status: ExecutionStatus
    exit_code: int | None
    duration_seconds: float
    stdout: str = ""
    stderr: str = ""
    output_truncated: bool = False
    cleanup: CleanupStatus = CleanupStatus.NOT_CREATED
    real_container: bool = False
    isolation_inspected: bool = False
    image_digest: str | None = None
    workspace_sha256: str | None = None
    container_created: bool = False
    execution_started: bool = False
    execution_duration_seconds: float | None = None
    timeout_phase: ExecutionTimeoutPhase | None = None


@dataclass(frozen=True, slots=True)
class _SandboxVerificationAttestation:
    """Private execution facts retained for evidence binding; never stores command output."""

    command: VerificationCommand
    relative_paths: tuple[str, ...]
    status: ExecutionStatus
    exit_code: int | None
    duration_seconds: float
    cleanup: CleanupStatus
    real_container: bool
    isolation_inspected: bool
    image_digest: str | None
    workspace_sha256: str | None
    container_created: bool
    execution_started: bool
    output_truncated: bool
    timeout_phase: ExecutionTimeoutPhase | None


class _SandboxPolicyArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    paths: list[str] = Field(min_length=1, max_length=_MAX_PATHS)


class SandboxRunner:
    """Authorize and run fixed verification commands in an isolated container."""

    def __init__(
        self,
        manager: WorkspaceManager,
        handle: WorkspaceHandle,
        authorization: AuthorizationContext,
        config: SandboxConfig,
        backend: SandboxBackend,
        *,
        limits: SandboxLimits = SandboxLimits(),
        concurrency: int = 1,
        policy: DefaultPolicyEngine | None = None,
    ) -> None:
        if concurrency != 1:
            raise ValueError("This runner supports exactly one concurrent execution per instance.")
        if (
            authorization.workspace is not ExecutionWorkspace.SANDBOX
            or authorization.workspace_identity != workspace_identity_for_handle(handle)
            or not _same_path(authorization.workspace_root, handle.staging_root)
        ):
            raise ValueError("Sandbox authorization must match the exact staged workspace.")
        self._manager = manager
        self._handle = handle
        self._authorization = authorization
        self._config = config
        self._backend = backend
        self._limits = limits
        self._lock = asyncio.Lock()
        self._evidence_lock = threading.RLock()
        self._verification_results: list[_SandboxVerificationAttestation] = []
        self._policy_registry = ToolRegistry(
            (
                ToolDefinition(
                    name="sandbox_verify",
                    description="Authorize fixed verification targets in the isolated sandbox.",
                    arguments_model=_SandboxPolicyArgs,
                    capabilities=frozenset({Capability.SANDBOXED_TEST_EXECUTION}),
                    resource_fields=("paths",),
                ),
            )
        )
        self._policy = policy or DefaultPolicyEngine(self._policy_registry)

    @property
    def limits(self) -> SandboxLimits:
        """Return the trusted execution ceilings configured for this runner."""
        return self._limits

    @property
    def image_reference(self) -> str:
        """Return the operator-selected immutable image reference."""
        return self._config.image

    @property
    def image_digest(self) -> str:
        """Return the pinned digest portion of the trusted image reference."""
        return self._config.image.split("@")[1]

    @property
    def docker_context(self) -> str | None:
        """Return the fixed Docker context for the trusted concrete backend only."""
        from repopilot.sandbox.docker_backend import DockerCliBackend

        if type(self._backend) is not DockerCliBackend:
            return None
        return self._backend.docker_context.value

    def workspace_sha256(self) -> str:
        """Return a digest of the current staged snapshot used to bind verifier evidence."""
        return self._workspace_digest()

    @property
    def is_trusted_real_backend(self) -> bool:
        """Only the concrete Docker CLI backend can provide real-container evidence."""
        from repopilot.sandbox.docker_backend import DockerCliBackend

        return type(self._backend) is DockerCliBackend

    def begin_verification_sequence(self) -> None:
        """Discard prior-run evidence before a new candidate's verification begins."""
        with self._evidence_lock:
            self._verification_results.clear()

    def _record_verification_result(
        self, result: ExecutionResult, relative_paths: tuple[str, ...]
    ) -> None:
        with self._evidence_lock:
            self._verification_results.append(
                _SandboxVerificationAttestation(
                    command=result.command,
                    relative_paths=relative_paths,
                    status=result.status,
                    exit_code=result.exit_code,
                    duration_seconds=result.duration_seconds,
                    cleanup=result.cleanup,
                    real_container=result.real_container,
                    isolation_inspected=result.isolation_inspected,
                    image_digest=result.image_digest,
                    workspace_sha256=result.workspace_sha256,
                    container_created=result.container_created,
                    execution_started=result.execution_started,
                    output_truncated=result.output_truncated,
                    timeout_phase=result.timeout_phase,
                )
            )
            del self._verification_results[:-2]

    def is_bound_to_run(
        self, manager: WorkspaceManager, handle: WorkspaceHandle, run_id: str
    ) -> bool:
        """Check exact manager, handle, run, identity, and sandbox authorization binding."""
        return (
            self._manager is manager
            and self._handle is handle
            and self._authorization.run_id == run_id
            and self._authorization.workspace_identity == workspace_identity_for_handle(handle)
            and self._authorization.workspace is ExecutionWorkspace.SANDBOX
        )

    async def run(
        self,
        request: SandboxRequest,
        *,
        cancellation: asyncio.Event | None = None,
        timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        """Run an authorized fixed command; always clean an owned container."""
        started = time.monotonic()
        if timeout_seconds is not None and (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int | float)
            or timeout_seconds <= 0
        ):
            raise ValueError("Per-operation timeout must be positive.")
        operation_allowance = min(
            self._limits.timeout_seconds,
            float(timeout_seconds) if timeout_seconds is not None else self._limits.timeout_seconds,
        )
        enforce_overall_timeout = timeout_seconds is not None
        operation_deadline = (
            started + operation_allowance if enforce_overall_timeout else float("inf")
        )
        execution_id = str(uuid4())
        status = ExecutionStatus.INFRASTRUCTURE_ERROR
        exit_code: int | None = None
        stdout = stderr = ""
        truncated = False
        container_id: str | None = None
        cleanup = CleanupStatus.NOT_CREATED
        real_container = isolation_inspected = False
        workspace_digest: str | None = None
        container_created = execution_started = False
        execution_duration_seconds: float | None = None
        timeout_phase: ExecutionTimeoutPhase | None = None
        active_timeout_phase = ExecutionTimeoutPhase.CONTAINER_SETUP
        operation: asyncio.Task[BackendExecution] | None = None
        cancelled: asyncio.Task[bool] | None = None
        async with self._lock:
            try:
                self._validate_request(request)
                if cancellation is not None and cancellation.is_set():
                    status = ExecutionStatus.CANCELLED
                    result = self._result(execution_id, request.command, status, None, started)
                    self._record_verification_result(result, request.paths)
                    return result
                self._authorize(request)
                if not self._integrity_is_eligible():
                    status = ExecutionStatus.DENIED
                    result = self._result(execution_id, request.command, status, None, started)
                    self._record_verification_result(result, request.paths)
                    return result
                argv = _command_argv(request)
                workspace_digest = self._workspace_digest()
                spec = ContainerSpec(
                    execution_id,
                    self._config.image,
                    self._handle.staging_root,
                    argv,
                    self._limits,
                )
                container_id = await asyncio.wait_for(
                    self._backend.create(spec),
                    timeout=(
                        min(CONTAINER_SETUP_TIMEOUT_SECONDS, operation_allowance)
                        if enforce_overall_timeout
                        else CONTAINER_SETUP_TIMEOUT_SECONDS
                    ),
                )
                container_created = True
                remaining_allowance = operation_deadline - time.monotonic()
                if remaining_allowance <= 0:
                    status = ExecutionStatus.TIMED_OUT
                    timeout_phase = ExecutionTimeoutPhase.CONTAINER_SETUP
                elif cancellation is not None and cancellation.is_set():
                    status = ExecutionStatus.CANCELLED
                elif not self._integrity_is_eligible():
                    status = ExecutionStatus.DENIED
                else:
                    active_timeout_phase = ExecutionTimeoutPhase.BACKEND_OPERATION
                    remaining_allowance = operation_deadline - time.monotonic()
                    if remaining_allowance <= 0:
                        status = ExecutionStatus.TIMED_OUT
                        timeout_phase = ExecutionTimeoutPhase.BACKEND_OPERATION
                        outcome = None
                    else:
                        operation_timeout = (
                            min(
                                remaining_allowance,
                                CONTAINER_STARTUP_TIMEOUT_SECONDS
                                + remaining_allowance
                                + _EXECUTION_REPORTING_GRACE_SECONDS,
                            )
                            if enforce_overall_timeout
                            else CONTAINER_STARTUP_TIMEOUT_SECONDS
                            + self._limits.timeout_seconds
                            + _EXECUTION_REPORTING_GRACE_SECONDS
                        )
                        operation = asyncio.create_task(
                            self._backend.execute(
                                container_id,
                                min(self._limits.timeout_seconds, remaining_allowance)
                                if enforce_overall_timeout
                                else self._limits.timeout_seconds,
                                self._limits.output_bytes,
                            )
                        )
                        if cancellation is None:
                            outcome = await asyncio.wait_for(operation, operation_timeout)
                        else:
                            cancelled = asyncio.create_task(cancellation.wait())
                            done, _ = await asyncio.wait(
                                {operation, cancelled},
                                timeout=operation_timeout,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if cancelled in done and cancelled.result():
                                operation.cancel()
                                await asyncio.gather(operation, return_exceptions=True)
                                cancelled.cancel()
                                status = ExecutionStatus.CANCELLED
                                outcome = None
                            elif operation not in done:
                                operation.cancel()
                                await asyncio.gather(operation, return_exceptions=True)
                                cancelled.cancel()
                                status = ExecutionStatus.TIMED_OUT
                                timeout_phase = ExecutionTimeoutPhase.BACKEND_OPERATION
                                outcome = None
                            else:
                                cancelled.cancel()
                                outcome = operation.result()
                    if outcome is not None:
                        real_container = outcome.real_container
                        isolation_inspected = outcome.isolation_inspected
                        execution_started = outcome.execution_started
                        execution_duration_seconds = outcome.execution_duration_seconds
                        exit_code = outcome.exit_code
                        stdout, stderr, truncated = (
                            outcome.stdout,
                            outcome.stderr,
                            outcome.truncated,
                        )
                        status = (
                            ExecutionStatus.TIMED_OUT
                            if execution_duration_seconds is not None
                            and execution_duration_seconds >= self._limits.timeout_seconds
                            else ExecutionStatus.RESOURCE_LIMIT
                            if truncated or outcome.resource_limited
                            else ExecutionStatus.PASSED
                            if exit_code == 0
                            else ExecutionStatus.COMMAND_FAILED
                        )
                        if status is ExecutionStatus.TIMED_OUT:
                            timeout_phase = (
                                ExecutionTimeoutPhase.WORKLOAD_EXECUTION
                                if execution_started
                                else ExecutionTimeoutPhase.BACKEND_OPERATION
                            )
                        if (
                            not self._integrity_is_eligible()
                            or self._workspace_digest() != workspace_digest
                        ):
                            status = ExecutionStatus.DENIED
            except SandboxExecutionTimeout as error:
                status = ExecutionStatus.TIMED_OUT
                timeout_phase = error.phase
                execution_started = error.execution_started
                real_container = error.real_container
                isolation_inspected = error.isolation_inspected
                execution_duration_seconds = error.execution_duration_seconds
            except TimeoutError:
                status = ExecutionStatus.TIMED_OUT
                timeout_phase = active_timeout_phase
            except asyncio.CancelledError:
                raise
            except PermissionError:
                status = ExecutionStatus.DENIED
            except WorkspaceError:
                status = ExecutionStatus.DENIED
            except (ValueError, TypeError):
                status = ExecutionStatus.DENIED
            except SandboxUnsupportedError:
                status = ExecutionStatus.UNSUPPORTED
            except SandboxCleanupError:
                status = ExecutionStatus.CLEANUP_FAILED
                cleanup = CleanupStatus.FAILED
            except (OSError, RuntimeError):
                status = ExecutionStatus.INFRASTRUCTURE_ERROR
            finally:
                pending = [task for task in (operation, cancelled) if task is not None]
                for task in pending:
                    if not task.done():
                        task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                if container_id is not None:
                    try:
                        removed = await asyncio.wait_for(
                            self._backend.cleanup(container_id, 10), 12
                        )
                        cleanup = CleanupStatus.REMOVED if removed else CleanupStatus.FAILED
                    except (TimeoutError, OSError, RuntimeError):
                        cleanup = CleanupStatus.FAILED
        if cleanup is CleanupStatus.FAILED:
            status = ExecutionStatus.CLEANUP_FAILED
        result = ExecutionResult(
            execution_id,
            request.command,
            status,
            exit_code,
            max(0.0, time.monotonic() - started),
            stdout,
            stderr,
            truncated,
            cleanup,
            real_container,
            isolation_inspected,
            self._config.image.split("@")[1] if real_container else None,
            workspace_digest,
            container_created,
            execution_started,
            execution_duration_seconds,
            timeout_phase,
        )
        self._record_verification_result(result, request.paths)
        return result

    def _validate_request(self, request: SandboxRequest) -> None:
        if not isinstance(request, SandboxRequest):
            raise ValueError("Invalid sandbox request.")
        baseline = {item.path for item in self._handle.baseline.files}
        if any(path not in baseline for path in request.paths):
            raise ValueError("Targets must be baseline files in the staged workspace.")
        if request.command is VerificationCommand.PYTHON_SYNTAX and any(
            not path.endswith(".py") for path in request.paths
        ):
            raise ValueError("Syntax verification accepts Python files only.")

    def _integrity_is_eligible(self) -> bool:
        report = self._manager.check_integrity(self._handle)
        return all(change.kind is IntegrityChangeKind.MODIFIED for change in report.changes)

    def _workspace_digest(self) -> str:
        """Bind evidence to the bounded staged inputs, not just their original baseline."""
        reader = self._manager.read_access(self._handle)
        digest = hashlib.sha256()
        for item in self._handle.baseline.files:
            content = reader.read_bytes(item.path, max_bytes=reader.max_file_bytes).content
            digest.update(item.path.encode("utf-8") + b"\0")
            digest.update(hashlib.sha256(content).digest())
        return digest.hexdigest()

    def _authorize(self, request: SandboxRequest) -> None:
        proposal = ToolCall("sandbox-run", "sandbox_verify", {"paths": list(request.paths)})
        call = self._policy_registry.validate_call(proposal)
        decision = self._policy.authorize(call, self._authorization, self._handle.staging_root)
        if (
            decision.decision is not PolicyDecision.ALLOW
            or decision.call_id != proposal.id
            or decision.capabilities != (Capability.SANDBOXED_TEST_EXECUTION,)
        ):
            raise PermissionError("Sandbox execution denied.")

    def _result(
        self,
        execution_id: str,
        command: VerificationCommand,
        status: ExecutionStatus,
        exit_code: int | None,
        started: float,
    ) -> ExecutionResult:
        return ExecutionResult(
            execution_id,
            command,
            status,
            exit_code,
            max(0.0, time.monotonic() - started),
        )


def _command_argv(request: SandboxRequest) -> tuple[str, ...]:
    targets = tuple(f"/workspace/{path}" for path in request.paths)
    if request.command is VerificationCommand.PYTHON_SYNTAX:
        parser = (
            "import ast,pathlib,sys; "
            "[ast.parse(pathlib.Path(p).read_bytes(), filename=p) for p in sys.argv[1:]]"
        )
        return ("python", "-I", "-B", "-c", parser, *targets)
    return (
        "python",
        "-I",
        "-B",
        "-m",
        "pytest",
        "-c",
        "/dev/null",
        "-p",
        "no:cacheprovider",
        "--rootdir=/workspace",
        *targets,
    )


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve(strict=True) == right.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return False
