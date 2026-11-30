"""Bounded evaluation modes composing the existing proposal, workspace, and sandbox services."""

from __future__ import annotations

import asyncio
import hashlib
import platform
import random
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from repopilot.agent.budget import BudgetConfig
from repopilot.agent.contracts import ToolCall
from repopilot.agent.multistep import MultiStepConfig
from repopilot.application.patch_staging import PatchStager
from repopilot.application.repair_loop import (
    RepairLoopConfig,
    RepairLoopOrchestrator,
    RepairLoopResult,
    RepairOutcome,
)
from repopilot.context import RepositoryIntelligence
from repopilot.evaluation.fixtures import tree_files, tree_sha256, verify_artifact
from repopilot.evaluation.metrics import aggregate_metrics
from repopilot.evaluation.models import (
    BenchmarkCase,
    BenchmarkPreflightResult,
    CaseStatus,
    EvaluationCaseResult,
    EvaluationMode,
    EvaluationReport,
    LoadedBenchmarkSuite,
    ReproducibilityMetadata,
    SafeCheckEvidence,
)
from repopilot.evaluation.oracle import (
    CandidateSnapshot,
    OracleScore,
    capture_final_candidate,
    score_candidate_with_docker,
)
from repopilot.providers.base import (
    FinishReason,
    ModelIdentifier,
    ToolCallResponse,
)
from repopilot.providers.mock import MockModelProvider
from repopilot.sandbox.docker_backend import (
    DockerCliBackend,
    DockerContext,
    ReadinessStatus,
    diagnose_docker,
)
from repopilot.sandbox.execution import (
    BackendExecution,
    CleanupStatus,
    ContainerSpec,
    ExecutionResult,
    ExecutionStatus,
    SandboxBackend,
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
from repopilot.security.policy import (
    AuthorizationContext,
    DefaultPolicyEngine,
    ExecutionWorkspace,
)
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.dispatcher import ReadOnlyToolDispatcher

_SCRIPTED_MODEL = ModelIdentifier("scripted", "python-maintenance-v1")
_EVALUATOR_VERSION = "0.1.0"
_MAX_REPETITIONS = 100


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Trusted run configuration; manifest values never grant execution capabilities."""

    mode: EvaluationMode = EvaluationMode.STATIC
    case_ids: tuple[str, ...] | None = None
    repetitions: int = 1
    seed: int | None = None
    randomize_order: bool = False
    image: str | None = None
    docker_context: str = "default"

    def __post_init__(self) -> None:
        if not isinstance(self.mode, EvaluationMode):
            raise TypeError("evaluation mode must be an EvaluationMode")
        if type(self.repetitions) is not int or not 1 <= self.repetitions <= _MAX_REPETITIONS:
            raise ValueError("repetitions must be between 1 and 100")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer or None")
        if not isinstance(self.randomize_order, bool):
            raise TypeError("randomize_order must be a boolean")
        if self.randomize_order and self.seed is None:
            raise ValueError("randomized order requires an explicit seed")
        if self.case_ids is not None and (
            not isinstance(self.case_ids, tuple)
            or not self.case_ids
            or len(self.case_ids) != len(set(self.case_ids))
        ):
            raise ValueError("case_ids must be a non-empty tuple of unique case identifiers")
        if self.mode is EvaluationMode.REAL_DOCKER:
            if self.image is not None:
                SandboxConfig(self.image)
            if self.docker_context not in (
                DockerContext.DEFAULT.value,
                DockerContext.ROOTLESS.value,
            ):
                raise ValueError("unsupported Docker context")
        elif self.image is not None:
            raise ValueError("an image can only be configured for real Docker evaluation")


class _EvaluationFakeBackend:
    """Synthetic status backend; it reads a digest only and never executes candidate code."""

    def __init__(self, candidate_path: str, expected_candidate_sha256: str) -> None:
        self._candidate_path = candidate_path
        self._expected_candidate_sha256 = expected_candidate_sha256
        self._specs: dict[str, ContainerSpec] = {}
        self._counter = 0

    async def create(self, spec: ContainerSpec) -> str:
        self._counter += 1
        identifier = f"simulated-{self._counter}"
        self._specs[identifier] = spec
        return identifier

    async def execute(
        self, container_id: str, max_runtime: float, output_limit: int
    ) -> BackendExecution:
        self._counter += 1
        spec = self._specs[container_id]
        workspace = spec.staging_root
        candidate = (workspace / Path(self._candidate_path)).read_bytes()
        passed = (
            "pytest" not in spec.argv
            or hashlib.sha256(candidate).hexdigest() == self._expected_candidate_sha256
        )
        return BackendExecution(
            0 if passed else 1,
            "SIMULATED: check passed" if passed else "SIMULATED: check failed",
            "",
            real_container=False,
            isolation_inspected=False,
            execution_started=True,
            execution_duration_seconds=0.001,
        )

    async def cleanup(self, container_id: str, max_runtime: float) -> bool:
        return self._specs.pop(container_id, None) is not None


class EvaluationRunner:
    """Validate, execute, independently score, and report versioned synthetic tasks."""

    def __init__(self, suite: LoadedBenchmarkSuite, *, repo_revision: str) -> None:
        if not isinstance(suite, LoadedBenchmarkSuite):
            raise TypeError("suite must be a validated LoadedBenchmarkSuite")
        if not isinstance(repo_revision, str) or not repo_revision:
            raise ValueError("RepoPilot revision must be non-empty")
        self._suite = suite
        self._repo_revision = repo_revision
        self._benchmark_root = Path(suite.benchmark_root)
        self._private_root = None if suite.private_root is None else Path(suite.private_root)
        self._private_cases = {item.case_id: item for item in suite.private_cases}

    async def run(
        self,
        config: EvaluationConfig = EvaluationConfig(),
        *,
        cancellation: asyncio.Event | None = None,
    ) -> EvaluationReport:
        """Run a mode over controlled case order and return records for every selected case."""
        if not isinstance(config, EvaluationConfig):
            raise TypeError("config must be an EvaluationConfig")
        started = datetime.now(UTC)
        cases = self._select_cases(config)
        preflight: list[BenchmarkPreflightResult] = []
        records: list[EvaluationCaseResult] = []
        image_digest = None
        if config.image is not None:
            image_digest = _pinned_image_digest(config.image)
        if config.mode is EvaluationMode.STATIC:
            for repetition in range(config.repetitions):
                records.extend(
                    self._not_run(case, config, "static", CaseStatus.NOT_RUN, repetition=repetition)
                    for case in cases
                )
        elif config.mode is EvaluationMode.LIVE_MODEL:
            for repetition in range(config.repetitions):
                records.extend(
                    self._not_run(
                        case,
                        config,
                        "live_model",
                        CaseStatus.LIVE_MODEL_NOT_RUN,
                        repetition=repetition,
                    )
                    for case in cases
                )
        elif config.mode is EvaluationMode.REAL_DOCKER:
            readiness_code = (
                "private_artifacts_not_configured"
                if not self._has_private_artifacts(cases)
                else await self._docker_readiness(config)
            )
            if readiness_code is not None:
                preflight.extend(self._failed_preflight(case, readiness_code) for case in cases)
                for case in cases:
                    records.extend(
                        (
                            self._not_run(
                                case, config, "no_agent", CaseStatus.UNSUPPORTED, readiness_code
                            ),
                            self._not_run(
                                case,
                                config,
                                "scripted_agent",
                                CaseStatus.UNSUPPORTED,
                                readiness_code,
                            ),
                        )
                    )
            else:
                await self._run_real(cases, config, preflight, records, cancellation)
        elif not self._has_private_artifacts(cases):
            for repetition in range(config.repetitions):
                for case in cases:
                    status = (
                        CaseStatus.INTERRUPTED
                        if cancellation is not None and cancellation.is_set()
                        else CaseStatus.UNSUPPORTED
                    )
                    code = (
                        "cancelled_before_start"
                        if status is CaseStatus.INTERRUPTED
                        else "private_artifacts_not_configured"
                    )
                    records.extend(
                        self._not_run(
                            case,
                            config,
                            baseline,
                            status,
                            code,
                            repetition,
                        )
                        for baseline in ("no_agent", "scripted_agent")
                    )
        else:
            await self._run_simulated(cases, config, records, cancellation)
        metadata = ReproducibilityMetadata(
            suite_id=self._suite.manifest.suite_id,
            suite_version=self._suite.manifest.suite_version,
            manifest_sha256=self._suite.manifest_sha256,
            repo_revision=self._repo_revision,
            python_version=platform.python_version(),
            evaluator_version=_EVALUATOR_VERSION,
            execution_mode=config.mode,
            provider=self._provider_label(config.mode),
            model=self._model_label(config.mode),
            sandbox_image_digest=image_digest,
            seed=config.seed,
            repetition_index=0,
            budget_configuration={
                "max_repair_attempts": 1,
                "max_model_requests": 4,
                "max_run_seconds": 300,
                "max_verification_seconds": 120,
                "repetitions": config.repetitions,
                "randomize_order": config.randomize_order,
            },
            started_at_utc=started,
        )
        report_id = str(self._run_id("report", config, "report", 0))
        return EvaluationReport(
            schema_version=1,
            report_id=report_id,
            metadata=metadata,
            preflight=tuple(preflight),
            cases=tuple(records),
            metrics=aggregate_metrics(records),
        )

    def _select_cases(self, config: EvaluationConfig) -> tuple[BenchmarkCase, ...]:
        available = {case.id: case for case in self._suite.manifest.cases}
        if config.case_ids is None:
            selected = tuple(self._suite.manifest.cases)
        else:
            unknown = set(config.case_ids) - available.keys()
            if unknown:
                raise ValueError("unknown benchmark case identifier")
            selected = tuple(available[case_id] for case_id in config.case_ids)
        if config.randomize_order:
            items = list(selected)
            random.Random(config.seed).shuffle(items)
            selected = tuple(items)
        return selected

    def _has_private_artifacts(self, cases: tuple[BenchmarkCase, ...]) -> bool:
        return self._private_root is not None and all(
            case.id in self._private_cases for case in cases
        )

    async def _docker_readiness(self, config: EvaluationConfig) -> str | None:
        if config.image is None:
            return "image_not_configured"
        try:
            docker_context = DockerContext(config.docker_context)
            with tempfile.TemporaryDirectory(prefix="repopilot-eval-probe-") as temp:
                readiness = await diagnose_docker(
                    SandboxConfig(config.image),
                    Path(temp),
                    docker_context=docker_context,
                )
            return None if readiness.status is ReadinessStatus.READY else readiness.reason.value
        except (OSError, RuntimeError, ValueError, TimeoutError):
            return "docker_not_ready"

    async def _run_simulated(
        self,
        cases: tuple[BenchmarkCase, ...],
        config: EvaluationConfig,
        records: list[EvaluationCaseResult],
        cancellation: asyncio.Event | None,
    ) -> None:
        for repetition in range(config.repetitions):
            for case in cases:
                if cancellation is not None and cancellation.is_set():
                    records.extend(
                        self._not_run(
                            case,
                            config,
                            baseline,
                            CaseStatus.INTERRUPTED,
                            "cancelled_before_start",
                            repetition,
                        )
                        for baseline in ("no_agent", "scripted_agent")
                    )
                    continue
                records.append(
                    await self._run_no_agent(case, config, repetition, None, cancellation)
                )
                records.append(
                    await self._run_scripted(case, config, repetition, None, cancellation)
                )

    async def _run_real(
        self,
        cases: tuple[BenchmarkCase, ...],
        config: EvaluationConfig,
        preflight: list[BenchmarkPreflightResult],
        records: list[EvaluationCaseResult],
        cancellation: asyncio.Event | None,
    ) -> None:
        assert config.image is not None
        assert self._private_root is not None
        for repetition in range(config.repetitions):
            for case in cases:
                if cancellation is not None and cancellation.is_set():
                    records.extend(
                        self._not_run(
                            case,
                            config,
                            baseline,
                            CaseStatus.INTERRUPTED,
                            "cancelled_before_start",
                            repetition,
                        )
                        for baseline in ("no_agent", "scripted_agent")
                    )
                    continue
                baseline_snapshot = self._fixture_snapshot(case)
                private_case = self._private_cases[case.id]
                reference_content = verify_artifact(
                    self._private_root,
                    private_case.reference_solution.path,
                    private_case.reference_solution.sha256,
                )
                reference_snapshot = _replace_candidate(
                    baseline_snapshot, case.allowed_modification_paths[0], reference_content
                )
                baseline_score = await self._score(
                    case, baseline_snapshot, config, "preflight-baseline", repetition
                )
                reference_score = await self._score(
                    case, reference_snapshot, config, "preflight-reference", repetition
                )
                valid = (
                    baseline_score.real_backend_used
                    and reference_score.real_backend_used
                    and baseline_score.workspace_unchanged
                    and reference_score.workspace_unchanged
                    and not baseline_score.task_passed
                    and baseline_score.regression_passed
                    and reference_score.task_passed
                    and reference_score.regression_passed
                )
                preflight.append(
                    BenchmarkPreflightResult(
                        case_id=case.id,
                        baseline_task_failed=baseline_score.real_backend_used
                        and not baseline_score.task_passed,
                        baseline_regression_passed=baseline_score.regression_passed,
                        reference_task_passed=reference_score.task_passed,
                        reference_regression_passed=reference_score.regression_passed,
                        real_backend_used=baseline_score.real_backend_used
                        and reference_score.real_backend_used,
                        workspace_unchanged=baseline_score.workspace_unchanged
                        and reference_score.workspace_unchanged,
                        valid=valid,
                        failure_code=None if valid else "oracle_preflight_failed",
                    )
                )
                if not valid:
                    records.extend(
                        self._not_run(
                            case,
                            config,
                            baseline,
                            CaseStatus.UNSUPPORTED,
                            "oracle_preflight_failed",
                            repetition,
                        )
                        for baseline in ("no_agent", "scripted_agent")
                    )
                    continue
                records.append(
                    await self._run_no_agent(case, config, repetition, baseline_score, cancellation)
                )
                records.append(
                    await self._run_scripted(case, config, repetition, None, cancellation)
                )

    async def _run_no_agent(
        self,
        case: BenchmarkCase,
        config: EvaluationConfig,
        repetition: int,
        known_oracle: OracleScore | None,
        cancellation: asyncio.Event | None,
    ) -> EvaluationCaseResult:
        started = time.monotonic()
        run_id = self._run_id(case.id, config, "no_agent", repetition)
        source_root = self._benchmark_root / case.fixture_ref
        source_digest = tree_sha256(source_root)
        candidate_snapshot = self._fixture_snapshot(case)
        with tempfile.TemporaryDirectory(prefix="repopilot-eval-public-") as temp:
            manager, handle = _prepare_workspace(source_root, Path(temp) / "managed")
            try:
                runner = _runner_for(
                    manager,
                    handle,
                    run_id,
                    config,
                    case,
                    _EvaluationFakeBackend(
                        case.allowed_modification_paths[0], candidate_snapshot.candidate_sha256
                    )
                    if config.mode is EvaluationMode.SIMULATED
                    else DockerCliBackend(config.docker_context),
                )
                checks = await _run_public_checks(runner, case, cancellation)
                workspace_unchanged = manager.check_integrity(handle).matches_baseline
            finally:
                manager.close()
        fixture_unchanged = tree_sha256(source_root) == source_digest == case.fixture_sha256
        real = config.mode is EvaluationMode.REAL_DOCKER and runner.is_trusted_real_backend
        public = (
            None
            if config.mode is EvaluationMode.SIMULATED
            else _public_pass(checks, runner.image_digest, require_real=real)
        )
        oracle = known_oracle
        if config.mode is EvaluationMode.REAL_DOCKER and oracle is None:
            oracle = await self._score(case, candidate_snapshot, config, "no-agent", repetition)
        oracle_evaluated = oracle is not None and oracle.real_backend_used
        return EvaluationCaseResult(
            case_id=case.id,
            run_id=str(run_id),
            repetition_index=repetition,
            mode=config.mode,
            baseline_kind="no_agent",
            status=CaseStatus.COMPLETED
            if workspace_unchanged and fixture_unchanged
            else CaseStatus.FAILED,
            provider="none",
            model="none",
            candidate_count=0,
            repair_attempts=0,
            proposals_submitted=0,
            staged_candidates=0,
            verification_executions=len(checks) + (0 if oracle is None else len(oracle.checks)),
            fixture_sha256=case.fixture_sha256,
            final_candidate_sha256=candidate_snapshot.candidate_sha256,
            public_checks_passed=public,
            task_oracle_passed=(
                None if oracle is None or not oracle.real_backend_used else oracle.task_passed
            ),
            regression_oracle_passed=(
                None if oracle is None or not oracle.real_backend_used else oracle.regression_passed
            ),
            regression_applicable=oracle_evaluated,
            repair_recovery_eligible=False,
            real_backend_used=real or bool(oracle and oracle.real_backend_used),
            all_required_checks_passed=public is True and real,
            source_unchanged=fixture_unchanged and workspace_unchanged,
            wall_time_seconds=max(0.0, time.monotonic() - started),
            failure_category=None if public is True else "verification",
            failure_code=None if public is True else "baseline_public_checks_failed",
            staging_outcome="baseline_unstaged",
            resource_limits=_resource_dict(case),
            checks=tuple(_safe_check(item, candidate_snapshot.candidate_sha256) for item in checks)
            + (() if oracle is None else oracle.checks),
            oracle_evaluated=oracle_evaluated,
        )

    async def _run_scripted(
        self,
        case: BenchmarkCase,
        config: EvaluationConfig,
        repetition: int,
        _unused: OracleScore | None,
        cancellation: asyncio.Event | None,
    ) -> EvaluationCaseResult:
        started = time.monotonic()
        run_id = self._run_id(case.id, config, "scripted_agent", repetition)
        source_root = self._benchmark_root / case.fixture_ref
        source_digest = tree_sha256(source_root)
        if config.mode is EvaluationMode.SIMULATED:
            private_case = self._private_cases[case.id]
            assert self._private_root is not None
            expected = verify_artifact(
                self._private_root,
                private_case.scripted_candidate.path,
                private_case.scripted_candidate.sha256,
            )
            backend: SandboxBackend = _EvaluationFakeBackend(
                case.allowed_modification_paths[0], hashlib.sha256(expected).hexdigest()
            )
        else:
            backend = DockerCliBackend(config.docker_context)
        repair: RepairLoopResult | None = None
        snapshot: CandidateSnapshot | None = None
        checks: tuple[SafeCheckEvidence, ...] = ()
        workspace_unchanged = False
        with tempfile.TemporaryDirectory(prefix="repopilot-eval-agent-") as temp:
            manager, handle = _prepare_workspace(source_root, Path(temp) / "managed")
            try:
                runner = _runner_for(manager, handle, run_id, config, case, backend)
                registry = create_readonly_tool_registry()
                identity = workspace_identity_for_handle(handle)
                read_authorization = AuthorizationContext(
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
                    authorization=read_authorization,
                    manager=manager,
                    handle=handle,
                    intelligence=RepositoryIntelligence(manager, handle),
                )
                stager = PatchStager(manager, handle, read_authorization)
                baseline = manager.baseline_content(handle, case.allowed_modification_paths[0])
                proposed_content = baseline.rstrip(b"\r\n") + b"\n\n# scripted initial candidate\n"
                private_case = self._private_cases[case.id]
                assert self._private_root is not None
                scripted_content = verify_artifact(
                    self._private_root,
                    private_case.scripted_candidate.path,
                    private_case.scripted_candidate.sha256,
                ).decode("utf-8", errors="strict")
                provider = _scripted_provider(
                    case,
                    hashlib.sha256(baseline).hexdigest(),
                    proposed_content.decode("utf-8", errors="strict"),
                    hashlib.sha256(proposed_content).hexdigest(),
                    scripted_content,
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
                repair = await orchestrator.run(
                    MultiStepConfig(
                        case.agent_view().task,
                        _SCRIPTED_MODEL,
                        run_id,
                        allow_repository_feedback=True,
                        budget_limits=BudgetConfig(
                            max_model_requests=4,
                            max_run_seconds=300,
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
                        max_verification_seconds=120,
                        test_paths=case.public_verification_targets,
                        allowed_modification_paths=case.allowed_modification_paths,
                        max_generated_patch_bytes=16_384,
                    ),
                    cancellation=cancellation,
                )
                checks = tuple(
                    _repair_safe_check(check)
                    for attempt in repair.attempts
                    for check in attempt.check_records
                )
                try:
                    snapshot = capture_final_candidate(manager, handle, case, repair)
                except ValueError:
                    snapshot = None
                workspace_unchanged = snapshot is not None
            finally:
                manager.close()
        fixture_unchanged = tree_sha256(source_root) == source_digest == case.fixture_sha256
        if repair is not None and repair.outcome is RepairOutcome.CANCELLED:
            return self._failed_candidate(
                case,
                config,
                run_id,
                started,
                fixture_unchanged and repair.source_unchanged is True,
                "cancelled",
                checks,
                repetition,
                status=CaseStatus.INTERRUPTED,
            )
        if repair is None or snapshot is None:
            return self._failed_candidate(
                case,
                config,
                run_id,
                started,
                fixture_unchanged,
                "candidate_integrity_mismatch",
                checks,
                repetition,
            )
        real = config.mode is EvaluationMode.REAL_DOCKER and repair.real_backend_used
        public = (
            None
            if config.mode is EvaluationMode.SIMULATED
            else _safe_public_pass(repair, runner.image_digest)
        )
        oracle: OracleScore | None = None
        if config.mode is EvaluationMode.REAL_DOCKER:
            oracle = await self._score(case, snapshot, config, "scripted-candidate", repetition)
        oracle_evaluated = oracle is not None and oracle.real_backend_used
        succeeded = bool(
            oracle_evaluated
            and oracle is not None
            and oracle.task_passed
            and oracle.regression_passed
            and repair.source_unchanged is True
            and fixture_unchanged
        )
        first_failed = bool(
            repair.attempts
            and repair.attempts[0].status == "verification_failed"
            and len(repair.attempts[0].check_records) == 2
            and any(
                check.status is ExecutionStatus.COMMAND_FAILED
                for check in repair.attempts[0].check_records
            )
        )
        return EvaluationCaseResult(
            case_id=case.id,
            run_id=str(run_id),
            repetition_index=repetition,
            mode=config.mode,
            baseline_kind="scripted_agent",
            status=CaseStatus.COMPLETED
            if workspace_unchanged and fixture_unchanged
            else CaseStatus.FAILED,
            provider="scripted",
            model=_SCRIPTED_MODEL.model_id,
            candidate_count=repair.candidate_count,
            repair_attempts=repair.repair_attempts,
            proposals_submitted=repair.patch_proposals_submitted,
            staged_candidates=repair.candidate_count,
            verification_executions=repair.verification_executions,
            fixture_sha256=case.fixture_sha256,
            final_candidate_sha256=snapshot.candidate_sha256,
            public_checks_passed=public,
            task_oracle_passed=(
                None if oracle is None or not oracle.real_backend_used else oracle.task_passed
            ),
            regression_oracle_passed=(
                None if oracle is None or not oracle.real_backend_used else oracle.regression_passed
            ),
            regression_applicable=oracle_evaluated,
            repair_recovery_eligible=first_failed,
            real_backend_used=real or bool(oracle and oracle.real_backend_used),
            all_required_checks_passed=real
            and repair.all_required_checks_passed
            and (oracle is None or succeeded),
            source_unchanged=fixture_unchanged
            and repair.source_unchanged is True
            and workspace_unchanged,
            wall_time_seconds=max(0.0, time.monotonic() - started),
            failure_category=(
                None
                if succeeded
                else _oracle_failure_category(oracle, runner.image_digest)
                if config.mode is EvaluationMode.REAL_DOCKER and oracle is not None
                else repair.failure_category.value
                if repair.failure_category is not None
                else "verification"
            ),
            failure_code=(
                None
                if succeeded
                else _oracle_failure_code(oracle, runner.image_digest)
                if config.mode is EvaluationMode.REAL_DOCKER
                and oracle is not None
                and not (oracle.task_passed and oracle.regression_passed)
                else repair.failure_reason or "verification_not_complete"
            ),
            staging_outcome=repair.initial_proposal_status.value
            if repair.initial_proposal_status is not None
            else "not_staged",
            resource_limits=_resource_dict(case),
            checks=checks + (() if oracle is None else oracle.checks),
            token_input=repair.input_tokens,
            token_output=repair.output_tokens,
            oracle_evaluated=oracle_evaluated,
        )

    async def _score(
        self,
        case: BenchmarkCase,
        snapshot: CandidateSnapshot,
        config: EvaluationConfig,
        purpose: str,
        repetition: int,
    ) -> OracleScore:
        assert config.image is not None
        assert self._private_root is not None
        return await score_candidate_with_docker(
            snapshot=snapshot,
            case=case,
            private_artifacts=self._private_cases[case.id],
            private_root=self._private_root,
            benchmark_root=self._benchmark_root,
            image=config.image,
            docker_context=config.docker_context,
            run_id=self._run_id(case.id, config, purpose, repetition),
        )

    def _fixture_snapshot(self, case: BenchmarkCase) -> CandidateSnapshot:
        files = tree_files(self._benchmark_root / case.fixture_ref)
        content = dict(files)[case.allowed_modification_paths[0]]
        return _snapshot_from_files(files, case.allowed_modification_paths[0], content)

    def _not_run(
        self,
        case: BenchmarkCase,
        config: EvaluationConfig,
        baseline: Literal["no_agent", "scripted_agent", "live_model", "static"],
        status: CaseStatus,
        failure_code: str | None = None,
        repetition: int = 0,
    ) -> EvaluationCaseResult:
        return EvaluationCaseResult(
            case_id=case.id,
            run_id=str(self._run_id(case.id, config, baseline, repetition)),
            repetition_index=repetition,
            mode=config.mode,
            baseline_kind=baseline,
            status=status,
            provider=self._provider_label(config.mode),
            model=self._model_label(config.mode),
            candidate_count=0,
            repair_attempts=0,
            proposals_submitted=0,
            staged_candidates=0,
            verification_executions=0,
            fixture_sha256=case.fixture_sha256,
            final_candidate_sha256=None,
            public_checks_passed=None,
            task_oracle_passed=None,
            regression_oracle_passed=None,
            regression_applicable=False,
            repair_recovery_eligible=False,
            real_backend_used=False,
            all_required_checks_passed=False,
            source_unchanged=None,
            wall_time_seconds=0,
            failure_category=status.value,
            failure_code=failure_code,
            staging_outcome="not_started",
            resource_limits=_resource_dict(case),
        )

    def _failed_preflight(self, case: BenchmarkCase, code: str) -> BenchmarkPreflightResult:
        return BenchmarkPreflightResult(
            case_id=case.id,
            baseline_task_failed=False,
            baseline_regression_passed=False,
            reference_task_passed=False,
            reference_regression_passed=False,
            real_backend_used=False,
            workspace_unchanged=False,
            valid=False,
            failure_code=code,
        )

    def _failed_candidate(
        self,
        case: BenchmarkCase,
        config: EvaluationConfig,
        run_id: UUID,
        started: float,
        source_unchanged: bool,
        code: str,
        checks: tuple[SafeCheckEvidence, ...],
        repetition: int,
        *,
        status: CaseStatus = CaseStatus.FAILED,
    ) -> EvaluationCaseResult:
        return EvaluationCaseResult(
            case_id=case.id,
            run_id=str(run_id),
            repetition_index=repetition,
            mode=config.mode,
            baseline_kind="scripted_agent",
            status=status,
            provider="scripted",
            model=_SCRIPTED_MODEL.model_id,
            candidate_count=0,
            repair_attempts=0,
            proposals_submitted=0,
            staged_candidates=0,
            verification_executions=len(checks),
            fixture_sha256=case.fixture_sha256,
            final_candidate_sha256=None,
            public_checks_passed=None,
            task_oracle_passed=None,
            regression_oracle_passed=None,
            repair_recovery_eligible=False,
            real_backend_used=False,
            all_required_checks_passed=False,
            source_unchanged=source_unchanged,
            wall_time_seconds=max(0.0, time.monotonic() - started),
            failure_category=status.value if status is CaseStatus.INTERRUPTED else "integrity",
            failure_code=code,
            staging_outcome="unknown",
            resource_limits=_resource_dict(case),
            checks=checks,
        )

    def _run_id(
        self,
        case_id: str,
        config: EvaluationConfig,
        baseline: str,
        repetition: int,
    ) -> UUID:
        identity = ":".join(
            (
                self._suite.manifest_sha256,
                config.mode.value,
                str(config.seed),
                case_id,
                baseline,
                str(repetition),
            )
        )
        return uuid5(NAMESPACE_URL, identity)

    @staticmethod
    def _provider_label(mode: EvaluationMode) -> str:
        return {
            EvaluationMode.STATIC: "none",
            EvaluationMode.SIMULATED: "scripted",
            EvaluationMode.REAL_DOCKER: "scripted",
            EvaluationMode.LIVE_MODEL: "openai",
        }[mode]

    @staticmethod
    def _model_label(mode: EvaluationMode) -> str:
        return (
            "not_run"
            if mode in (EvaluationMode.STATIC, EvaluationMode.LIVE_MODEL)
            else _SCRIPTED_MODEL.model_id
        )


def _prepare_workspace(
    source_root: Path, temp_root: Path
) -> tuple[WorkspaceManager, WorkspaceHandle]:
    temp_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    manager = WorkspaceManager(temp_root=temp_root)
    return manager, manager.prepare(source_root)


def _runner_for(
    manager: WorkspaceManager,
    handle: WorkspaceHandle,
    run_id: UUID,
    config: EvaluationConfig,
    case: BenchmarkCase,
    backend: SandboxBackend,
) -> SandboxRunner:
    identity = workspace_identity_for_handle(handle)
    authorization = AuthorizationContext(
        str(run_id),
        handle.staging_root,
        ExecutionWorkspace.SANDBOX,
        identity,
        frozenset({Capability.SANDBOXED_TEST_EXECUTION}),
    )
    image = config.image or "example.invalid/repopilot-simulation@sha256:" + "d" * 64
    return SandboxRunner(
        manager,
        handle,
        authorization,
        SandboxConfig(image),
        backend,
        limits=SandboxLimits(
            timeout_seconds=case.resource_limits.timeout_seconds,
            memory_bytes=case.resource_limits.memory_bytes,
            cpu_count=float(case.resource_limits.cpu_count),
            pids=case.resource_limits.pids,
            tmpfs_bytes=case.resource_limits.tmpfs_bytes,
            output_bytes=case.resource_limits.output_bytes,
        ),
    )


async def _run_public_checks(
    runner: SandboxRunner,
    case: BenchmarkCase,
    cancellation: asyncio.Event | None,
) -> tuple[ExecutionResult, ...]:
    syntax = await runner.run(
        SandboxRequest(VerificationCommand.PYTHON_SYNTAX, case.allowed_modification_paths),
        cancellation=cancellation,
    )
    public = await runner.run(
        SandboxRequest(VerificationCommand.PYTEST, case.public_verification_targets),
        cancellation=cancellation,
    )
    return (syntax, public)


def _scripted_provider(
    case: BenchmarkCase,
    baseline_sha: str,
    initial_content: str,
    initial_sha: str,
    scripted_content: str,
) -> MockModelProvider:
    path = case.allowed_modification_paths[0]

    def proposal(call_id: str, expected_sha: str, content: str) -> ToolCallResponse:
        return ToolCallResponse(
            _SCRIPTED_MODEL,
            (
                ToolCall(
                    call_id,
                    "propose_patch",
                    {
                        "schema_version": 1,
                        "replacements": [
                            {
                                "path": path,
                                "operation": "replace_text",
                                "expected_sha256": expected_sha,
                                "content": content,
                            }
                        ],
                    },
                ),
            ),
            FinishReason.TOOL_CALLS,
        )

    return MockModelProvider(
        (
            ToolCallResponse(
                _SCRIPTED_MODEL,
                (
                    ToolCall(
                        "eval-read-" + case.id,
                        "repo_read_text",
                        {"path": path, "max_bytes": 8192, "max_lines": 100},
                    ),
                ),
                FinishReason.TOOL_CALLS,
            ),
            proposal("eval-initial-" + case.id, baseline_sha, initial_content),
            proposal("eval-repair-" + case.id, initial_sha, scripted_content),
        )
    )


def _snapshot_from_files(
    files: tuple[tuple[str, bytes], ...], candidate_path: str, candidate: bytes
) -> CandidateSnapshot:
    updated = tuple(
        (path, candidate if path == candidate_path else content) for path, content in files
    )
    digest = hashlib.sha256(candidate).hexdigest()
    tree = hashlib.sha256()
    for path, content in updated:
        tree.update(path.encode("utf-8") + b"\0")
        tree.update(hashlib.sha256(content).digest())
    return CandidateSnapshot(updated, candidate_path, digest, tree.hexdigest())


def _replace_candidate(
    snapshot: CandidateSnapshot, candidate_path: str, candidate: bytes
) -> CandidateSnapshot:
    return _snapshot_from_files(snapshot.files, candidate_path, candidate)


def _resource_dict(case: BenchmarkCase) -> dict[str, int | float]:
    return case.resource_limits.model_dump(mode="python")


def _pinned_image_digest(image: str) -> str:
    SandboxConfig(image)
    return image.split("@", maxsplit=1)[1]


def _safe_check(result: ExecutionResult, candidate_sha256: str) -> SafeCheckEvidence:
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


def _repair_safe_check(record: object) -> SafeCheckEvidence:
    return SafeCheckEvidence(
        command=record.command.value,  # type: ignore[attr-defined]
        status=record.status.value,  # type: ignore[attr-defined]
        exit_code=record.exit_code,  # type: ignore[attr-defined]
        real_container=record.real_container,  # type: ignore[attr-defined]
        isolation_inspected=record.isolation_inspected,  # type: ignore[attr-defined]
        cleanup=record.cleanup.value,  # type: ignore[attr-defined]
        duration_seconds=record.duration_seconds,  # type: ignore[attr-defined]
        image_digest=record.image_digest,  # type: ignore[attr-defined]
        candidate_sha256=record.candidate_sha256,  # type: ignore[attr-defined]
        workspace_sha256=record.workspace_sha256,  # type: ignore[attr-defined]
        output_truncated=record.output_truncated,  # type: ignore[attr-defined]
        container_created=record.container_created,  # type: ignore[attr-defined]
        execution_started=record.execution_started,  # type: ignore[attr-defined]
        timeout_phase=record.timeout_phase,  # type: ignore[attr-defined]
    )


def _public_pass(
    results: tuple[ExecutionResult, ...], expected_image: str, *, require_real: bool
) -> bool | None:
    if len(results) != 2:
        return None
    complete = all(
        result.command is expected
        and result.status in (ExecutionStatus.PASSED, ExecutionStatus.COMMAND_FAILED)
        and result.exit_code is not None
        and not result.output_truncated
        and result.cleanup is CleanupStatus.REMOVED
        and result.workspace_sha256 is not None
        and result.container_created
        and result.execution_started
        and result.timeout_phase is None
        and (not require_real or result.real_container)
        and (not require_real or result.isolation_inspected)
        and (not require_real or result.image_digest == expected_image)
        for result, expected in zip(
            results,
            (VerificationCommand.PYTHON_SYNTAX, VerificationCommand.PYTEST),
            strict=True,
        )
    )
    if not complete or results[0].workspace_sha256 != results[1].workspace_sha256:
        return None
    return all(
        result.status is ExecutionStatus.PASSED and result.exit_code == 0 for result in results
    )


def _safe_public_pass(result: object, expected_image: str) -> bool | None:
    attempts = result.attempts  # type: ignore[attr-defined]
    if not attempts:
        return None
    records = attempts[-1].check_records
    if len(records) != 2:
        return None
    if tuple(record.command for record in records) != (
        VerificationCommand.PYTHON_SYNTAX,
        VerificationCommand.PYTEST,
    ):
        return None
    statuses = tuple(record.status for record in records)
    if any(
        status not in (ExecutionStatus.PASSED, ExecutionStatus.COMMAND_FAILED)
        for status in statuses
    ):
        return None
    if any(
        record.cleanup is not CleanupStatus.REMOVED
        or record.output_truncated
        or not record.container_created
        or not record.execution_started
        or record.timeout_phase is not None
        or record.exit_code is None
        or record.workspace_sha256 is None
        for record in records
    ):
        return None
    if not all(
        record.real_container
        and record.isolation_inspected
        and record.image_digest == expected_image
        for record in records
    ):
        return None
    if records[0].workspace_sha256 != records[1].workspace_sha256:
        return None
    return all(record.status is ExecutionStatus.PASSED for record in records)


def _oracle_failure_category(oracle: OracleScore, expected_image: str) -> str:
    return "verification" if _oracle_checks_complete(oracle, expected_image) else "infrastructure"


def _oracle_failure_code(oracle: OracleScore, expected_image: str) -> str:
    return (
        "oracle_failed"
        if _oracle_checks_complete(oracle, expected_image)
        else "oracle_execution_incomplete"
    )


def _oracle_checks_complete(oracle: OracleScore, expected_image: str) -> bool:
    return (
        oracle.real_backend_used
        and oracle.workspace_unchanged
        and len(oracle.checks) == 2
        and all(
            check.real_container
            and check.isolation_inspected
            and check.image_digest == expected_image
            and check.status in (ExecutionStatus.PASSED.value, ExecutionStatus.COMMAND_FAILED.value)
            and check.exit_code is not None
            and check.cleanup == CleanupStatus.REMOVED.value
            and not check.output_truncated
            and check.container_created
            and check.execution_started
            and check.timeout_phase is None
            and check.workspace_sha256 is not None
            for check in oracle.checks
        )
        and oracle.checks[0].workspace_sha256 == oracle.checks[1].workspace_sha256
    )
