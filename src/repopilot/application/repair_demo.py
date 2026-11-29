"""Offline repair-loop demonstration with synthetic source and simulated execution."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from repopilot.agent.budget import BudgetConfig
from repopilot.agent.contracts import ToolCall
from repopilot.agent.multistep import MultiStepConfig
from repopilot.application.patch_staging import PatchStager
from repopilot.application.repair_loop import RepairLoopConfig, RepairLoopOrchestrator
from repopilot.context import RepositoryIntelligence
from repopilot.providers.base import FinishReason, ModelIdentifier, ToolCallResponse
from repopilot.providers.mock import MockModelProvider
from repopilot.sandbox.docker_backend import DockerCliBackend
from repopilot.sandbox.execution import (
    BackendExecution,
    ContainerSpec,
    SandboxConfig,
    SandboxRunner,
)
from repopilot.sandbox.workspace import WorkspaceManager, workspace_identity_for_handle
from repopilot.security.capabilities import Capability
from repopilot.security.policy import AuthorizationContext, DefaultPolicyEngine, ExecutionWorkspace
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.dispatcher import ReadOnlyToolDispatcher

_MODEL = ModelIdentifier("mock", "repair-loop-demo-v1")
_PATH = "src/add.py"
_TEST = "tests/test_add.py"
_BEFORE = "def add(a: int, b: int) -> int:\n    return 0\n"
_WRONG = "def add(a: int, b: int) -> int:\n    return a - b\n"
_FIXED = "def add(a: int, b: int) -> int:\n    return a + b\n"
_TEST_SOURCE = (
    "import runpy\n"
    "add = runpy.run_path('/workspace/src/add.py')['add']\n\n"
    "def test_add():\n"
    "    assert add(2, 3) == 5\n"
)
_IMAGE = "example.invalid/repopilot@sha256:" + "c" * 64


@dataclass(frozen=True, slots=True)
class RepairDemoReport:
    outcome: str
    candidate_count: int
    repair_attempts: int
    verification_executions: int
    candidate_sha256: tuple[str, ...]
    attempt_statuses: tuple[str, ...]
    check_statuses: tuple[tuple[str, ...], ...]
    failure_reason: str | None
    real_backend_used: bool
    all_required_checks_passed: bool
    source_sha256_before: str
    source_sha256_after: str
    source_repository_unchanged: bool
    workflow_source_unchanged: bool | None
    live_application_enabled: bool = False
    docker_probe: str = "NOT_RUN"


class _SimulatedBackend:
    """Deterministic result synthesizer; it never executes repository code on the host."""

    def __init__(self, *, tamper_candidate: bool = False) -> None:
        self.count = 0
        self.candidate_results: list[bool] = []
        self._specs: dict[str, ContainerSpec] = {}
        self.tamper_candidate = tamper_candidate

    async def create(self, spec: ContainerSpec) -> str:
        container_id = "simulated-container-" + str(self.count)
        self._specs[container_id] = spec
        return container_id

    async def execute(
        self, container_id: str, max_runtime: float, output_limit: int
    ) -> BackendExecution:
        self.count += 1
        # Inspect staged bytes to synthesize a result; never execute source or tests here.
        spec = self._specs[container_id]
        if self.tamper_candidate and self.count == 1:
            (spec.staging_root / _PATH).write_text(
                "def changed():\n    return 9\n", encoding="utf-8"
            )
        candidate = (spec.staging_root / _PATH).read_text(encoding="utf-8")
        is_pytest = "pytest" in spec.argv
        passed = not is_pytest or candidate == _FIXED
        if is_pytest:
            self.candidate_results.append(passed)
        return BackendExecution(
            0 if passed else 1,
            "SIMULATED: check passed" if passed else "SIMULATED: assertion failed",
            "",
            real_container=False,
            isolation_inspected=False,
            execution_started=True,
            execution_duration_seconds=0.01,
        )

    async def cleanup(self, container_id: str, max_runtime: float) -> bool:
        return True


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


async def run_repair_loop_demo(
    *,
    temp_parent: Path | None = None,
    approved_image: str | None = None,
    docker_context: str = "default",
    tamper_candidate_during_verification: bool = False,
    cancellation: asyncio.Event | None = None,
    trusted_test_paths: tuple[str, ...] = (_TEST,),
    repair_candidate_content: str = _FIXED,
) -> RepairDemoReport:
    before_digest = _digest(_BEFORE.encode())
    after_digest = before_digest
    candidate_hashes: tuple[str, ...] = ()
    statuses: tuple[str, ...] = ()
    check_statuses: tuple[tuple[str, ...], ...] = ()
    result = None
    backend = (
        DockerCliBackend(docker_context)
        if approved_image
        else _SimulatedBackend(tamper_candidate=tamper_candidate_during_verification)
    )
    image = approved_image or _IMAGE
    try:
        with TemporaryDirectory(prefix="repopilot-repair-demo-", dir=temp_parent) as temp:
            root = Path(temp)
            source = root / "repository"
            staging_parent = root / "staging"
            (source / "src").mkdir(parents=True)
            (source / "tests").mkdir()
            staging_parent.mkdir()
            source_file = source / _PATH
            source_file.write_text(_BEFORE, encoding="utf-8", newline="")
            (source / _TEST).write_text(_TEST_SOURCE, encoding="utf-8", newline="")
            original = source_file.read_bytes()
            before_digest = _digest(original)
            run_id = uuid4()
            manager = WorkspaceManager(temp_root=staging_parent)
            try:
                handle = manager.prepare(source)
                identity = workspace_identity_for_handle(handle)
                registry = create_readonly_tool_registry()
                read_auth = AuthorizationContext(
                    str(run_id),
                    handle.staging_root,
                    ExecutionWorkspace.STAGING,
                    identity,
                    frozenset(
                        {
                            Capability.REPOSITORY_READ,
                            Capability.REPOSITORY_SEARCH,
                            Capability.STAGED_FILE_MODIFICATION,
                        }
                    ),
                )
                dispatcher = ReadOnlyToolDispatcher(
                    registry=registry,
                    policy_engine=DefaultPolicyEngine(registry),
                    authorization=read_auth,
                    manager=manager,
                    handle=handle,
                    intelligence=RepositoryIntelligence(manager, handle),
                )
                stager = PatchStager(manager, handle, read_auth)
                sandbox_auth = AuthorizationContext(
                    str(run_id),
                    handle.staging_root,
                    ExecutionWorkspace.SANDBOX,
                    identity,
                    frozenset({Capability.SANDBOXED_TEST_EXECUTION}),
                )
                runner = SandboxRunner(
                    manager,
                    handle,
                    sandbox_auth,
                    SandboxConfig(image),
                    backend,
                )
                repair_hash = _digest(_WRONG.encode())
                provider = MockModelProvider(
                    (
                        ToolCallResponse(
                            _MODEL,
                            (
                                ToolCall(
                                    "demo-read",
                                    "repo_read_text",
                                    {"path": _PATH, "max_bytes": 8192, "max_lines": 100},
                                ),
                            ),
                            FinishReason.TOOL_CALLS,
                        ),
                        ToolCallResponse(
                            _MODEL,
                            (
                                ToolCall(
                                    "demo-propose",
                                    "propose_patch",
                                    {
                                        "schema_version": 1,
                                        "replacements": [
                                            {
                                                "path": _PATH,
                                                "operation": "replace_text",
                                                "expected_sha256": before_digest,
                                                "content": _WRONG,
                                            }
                                        ],
                                    },
                                ),
                            ),
                            FinishReason.TOOL_CALLS,
                        ),
                        ToolCallResponse(
                            _MODEL,
                            (
                                ToolCall(
                                    "demo-repair",
                                    "propose_patch",
                                    {
                                        "schema_version": 1,
                                        "replacements": [
                                            {
                                                "path": _PATH,
                                                "operation": "replace_text",
                                                "expected_sha256": repair_hash,
                                                "content": repair_candidate_content,
                                            }
                                        ],
                                    },
                                ),
                            ),
                            FinishReason.TOOL_CALLS,
                        ),
                    )
                )
                orchestrator = RepairLoopOrchestrator(
                    provider=provider,
                    registry=registry,
                    dispatcher=dispatcher,
                    manager=manager,
                    handle=handle,
                    stager=stager,
                    sandbox=runner,
                )
                result = await orchestrator.run(
                    MultiStepConfig(
                        "Correct add so it sums two integers.",
                        _MODEL,
                        run_id,
                        allow_repository_feedback=True,
                        budget_limits=BudgetConfig(
                            max_model_requests=4,
                            max_run_seconds=60,
                            max_tool_calls_per_response=2,
                            max_total_tool_calls=4,
                            max_repair_attempts=1,
                        ),
                    ),
                    RepairLoopConfig(
                        allow_staged_writes=True,
                        verification_enabled=True,
                        repair_enabled=True,
                        max_repair_attempts=1,
                        test_paths=trusted_test_paths,
                    ),
                    cancellation=cancellation,
                )
                candidate_hashes = tuple(attempt.candidate_sha256 for attempt in result.attempts)
                statuses = tuple(attempt.status for attempt in result.attempts)
                check_statuses = tuple(
                    tuple(check.status.value for check in attempt.check_records)
                    for attempt in result.attempts
                )
                after_digest = _digest(source_file.read_bytes())
                unchanged = source_file.read_bytes() == original
            finally:
                manager.close()
    except asyncio.CancelledError:
        unchanged = False
    except Exception:
        unchanged = False
    if result is None:
        return RepairDemoReport(
            "demo_failure",
            0,
            0,
            getattr(backend, "count", 0),
            (),
            (),
            (),
            "demo_failure",
            False,
            False,
            before_digest,
            after_digest,
            unchanged,
            None,
        )
    return RepairDemoReport(
        result.outcome.value,
        result.candidate_count,
        result.repair_attempts,
        result.verification_executions,
        candidate_hashes,
        statuses,
        check_statuses,
        result.failure_reason,
        result.real_backend_used,
        result.all_required_checks_passed,
        before_digest,
        after_digest,
        unchanged,
        result.source_unchanged,
        docker_probe="RUN" if result.real_backend_used else "NOT_RUN",
    )
