"""Bounded evaluation modes composing the existing proposal, workspace, and sandbox services."""

from __future__ import annotations

import asyncio
import hashlib
import os
import platform
import random
import tempfile
import time
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from repopilot.agent.budget import BudgetConfig
from repopilot.agent.contracts import ToolCall
from repopilot.agent.deadline import RunDeadline
from repopilot.agent.multistep import MultiStepConfig
from repopilot.application.live_evaluation import (
    LiveEvaluationAuthorization,
    LiveEvaluationPreflight,
    LivePricingConfiguration,
    claim_live_authorization_once,
    validate_live_authorization,
)
from repopilot.application.patch_staging import PatchStager
from repopilot.application.repair_loop import (
    RepairDisclosureAuthorization,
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
    LiveAttemptStatus,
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
    ModelProvider,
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
LiveSessionFactory = Callable[
    [UUID, ModelIdentifier, object, str, str, LiveEvaluationAuthorization],
    AbstractAsyncContextManager[ModelProvider],
]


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
    live_authorization: LiveEvaluationAuthorization | None = None
    live_pricing: LivePricingConfiguration | None = None
    live_confirmed_run_id: str | None = None
    live_model_id: str | None = None
    live_provider_id: str = "openai"
    live_execute: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.mode, EvaluationMode):
            raise TypeError("evaluation mode must be an EvaluationMode")
        if type(self.repetitions) is not int or not 1 <= self.repetitions <= _MAX_REPETITIONS:
            raise ValueError("repetitions must be between 1 and 100")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer or None")
        if not isinstance(self.randomize_order, bool):
            raise TypeError("randomize_order must be a boolean")
        if self.live_provider_id not in ("openai", "gemini"):
            raise ValueError("unsupported live provider")
        if self.randomize_order and self.seed is None:
            raise ValueError("randomized order requires an explicit seed")
        if self.case_ids is not None and (
            not isinstance(self.case_ids, tuple)
            or not self.case_ids
            or len(self.case_ids) != len(set(self.case_ids))
        ):
            raise ValueError("case_ids must be a non-empty tuple of unique case identifiers")
        if self.mode in (EvaluationMode.REAL_DOCKER, EvaluationMode.LIVE_MODEL):
            if self.image is not None:
                SandboxConfig(self.image)
            if self.docker_context not in (
                DockerContext.DEFAULT.value,
                DockerContext.ROOTLESS.value,
            ):
                raise ValueError("unsupported Docker context")
        elif self.image is not None:
            raise ValueError("an image can only be configured for Docker-backed evaluation")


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

    def __init__(
        self,
        suite: LoadedBenchmarkSuite,
        *,
        repo_revision: str,
        live_session_factory: LiveSessionFactory | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(suite, LoadedBenchmarkSuite):
            raise TypeError("suite must be a validated LoadedBenchmarkSuite")
        if not isinstance(repo_revision, str) or not repo_revision:
            raise ValueError("RepoPilot revision must be non-empty")
        self._suite = suite
        self._repo_revision = repo_revision
        self._benchmark_root = Path(suite.benchmark_root)
        self._private_root = None if suite.private_root is None else Path(suite.private_root)
        self._private_cases = {item.case_id: item for item in suite.private_cases}
        self._live_session_factory = live_session_factory
        self._monotonic = monotonic

    async def run(
        self,
        config: EvaluationConfig = EvaluationConfig(),
        *,
        cancellation: asyncio.Event | None = None,
    ) -> EvaluationReport:
        """Run a mode over controlled case order and return records for every selected case."""
        if not isinstance(config, EvaluationConfig):
            raise TypeError("config must be an EvaluationConfig")
        deadline = (
            RunDeadline.after(
                config.live_authorization.max_wall_seconds,
                clock=self._monotonic,
            )
            if config.mode is EvaluationMode.LIVE_MODEL and config.live_authorization is not None
            else None
        )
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
            live_preflight, code = self._live_preflight(config, cases, image_digest)
            if code is None and self._live_session_factory is None:
                code = "live_provider_not_configured"
            if code is not None:
                records.extend(
                    self._not_run(
                        case,
                        config,
                        "live_model",
                        CaseStatus.LIVE_MODEL_NOT_RUN,
                        code,
                    )
                    for case in cases
                )
            else:
                assert live_preflight is not None
                await self._run_live(
                    cases, config, preflight, records, cancellation, live_preflight, deadline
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
            provider=(
                config.live_provider_id
                if config.mode is EvaluationMode.LIVE_MODEL
                else self._provider_label(config.mode)
            ),
            model=(
                config.live_model_id or "not_run"
                if config.mode is EvaluationMode.LIVE_MODEL
                else self._model_label(config.mode)
            ),
            sandbox_image_digest=image_digest,
            seed=config.seed,
            repetition_index=0,
            budget_configuration={
                "max_repair_attempts": (
                    config.live_authorization.max_repair_attempts
                    if config.live_authorization
                    else 1
                ),
                "max_model_requests": (
                    config.live_authorization.max_model_requests if config.live_authorization else 4
                ),
                "max_run_seconds": (
                    config.live_authorization.max_wall_seconds if config.live_authorization else 300
                ),
                "max_input_tokens": (
                    config.live_authorization.max_input_tokens
                    if config.live_authorization
                    else None
                ),
                "max_output_tokens": (
                    config.live_authorization.max_output_tokens
                    if config.live_authorization
                    else None
                ),
                "max_estimated_spend_usd": (
                    str(config.live_authorization.max_estimated_spend_usd)
                    if config.live_authorization
                    else None
                ),
                "max_concurrency": (
                    config.live_authorization.max_concurrency if config.live_authorization else 1
                ),
                "max_verification_seconds": 120,
                "repetitions": config.repetitions,
                "randomize_order": config.randomize_order,
            },
            started_at_utc=started,
        )
        report_id = (
            str(config.live_authorization.run_id)
            if config.mode is EvaluationMode.LIVE_MODEL and config.live_authorization is not None
            else str(self._run_id("report", config, "report", 0))
        )
        return EvaluationReport(
            schema_version=3 if config.mode is EvaluationMode.LIVE_MODEL else 1,
            report_id=report_id,
            metadata=metadata,
            preflight=tuple(preflight),
            cases=tuple(records),
            metrics=aggregate_metrics(records),
        )

    def _live_preflight(
        self,
        config: EvaluationConfig,
        cases: tuple[BenchmarkCase, ...],
        image_digest: str | None,
    ) -> tuple[LiveEvaluationPreflight | None, str | None]:
        authorization = config.live_authorization
        pricing = config.live_pricing
        if authorization is None or pricing is None:
            return None, "live_authorization_or_pricing_missing"
        if not config.live_execute:
            return None, "live_execution_not_opted_in"
        if config.image is None or image_digest is None:
            return None, "live_image_missing"
        if config.live_confirmed_run_id != str(authorization.run_id):
            return None, "live_confirmation_mismatch"
        if config.repetitions != 1 or len(cases) != 1:
            return None, "live_run_scope_exceeded"
        if config.live_model_id != authorization.model_id:
            return None, "live_model_mismatch"
        try:
            result = validate_live_authorization(
                authorization,
                pricing,
                run_id=authorization.run_id,
                provider_id=config.live_provider_id,
                model_id=config.live_model_id,
                suite_id=self._suite.manifest.suite_id,
                suite_version=self._suite.manifest.suite_version,
                manifest_sha256=self._suite.manifest_sha256,
                case_ids=(cases[0].id,),
                source_paths=cases[0].allowed_modification_paths,
                image_digest=image_digest,
                now=datetime.now(UTC),
            )
        except ValueError as error:
            return None, str(error)
        return result, None

    async def _run_live(
        self,
        cases: tuple[BenchmarkCase, ...],
        config: EvaluationConfig,
        preflight: list[BenchmarkPreflightResult],
        records: list[EvaluationCaseResult],
        cancellation: asyncio.Event | None,
        live_limits: LiveEvaluationPreflight,
        deadline: RunDeadline | None,
    ) -> None:
        """Run an authorized single case after Docker and oracle readiness gates."""
        case = cases[0]
        authorization = config.live_authorization
        assert authorization is not None

        def record_deadline_timeout() -> None:
            timeout_record = self._not_run(
                case,
                config,
                "live_model",
                CaseStatus.LIVE_MODEL_NOT_RUN,
                "wall_time_deadline_exceeded",
            )
            if deadline is not None:
                timeout_record = timeout_record.model_copy(
                    update={"wall_time_seconds": deadline.elapsed_seconds}
                )
            records.append(timeout_record)

        if deadline is not None and deadline.expired:
            record_deadline_timeout()
            preflight.append(self._failed_preflight(case, "wall_time_deadline_exceeded"))
            return
        code = (
            "private_artifacts_not_configured"
            if not self._has_private_artifacts(cases)
            else "provider_credentials_missing"
            if not os.environ.get(
                "OPENAI_API_KEY" if config.live_provider_id == "openai" else "GEMINI_API_KEY"
            )
            else await self._docker_readiness(config, deadline)
        )
        if code is not None:
            records.append(
                self._not_run(
                    case,
                    config,
                    "live_model",
                    CaseStatus.LIVE_MODEL_NOT_RUN,
                    code,
                )
            )
            preflight.append(self._failed_preflight(case, code))
            return
        if cancellation is not None and cancellation.is_set():
            records.append(
                self._not_run(
                    case,
                    config,
                    "live_model",
                    CaseStatus.INTERRUPTED,
                    "cancelled_before_start",
                )
            )
            return

        baseline_snapshot = self._fixture_snapshot(case)
        private_case = self._private_cases[case.id]
        assert self._private_root is not None
        reference_content = verify_artifact(
            self._private_root,
            private_case.reference_solution.path,
            private_case.reference_solution.sha256,
        )
        reference_snapshot = _replace_candidate(
            baseline_snapshot, case.allowed_modification_paths[0], reference_content
        )
        baseline_score = await self._score(
            case, baseline_snapshot, config, "preflight-baseline", 0, deadline
        )
        timed_out = baseline_score.failure_code == "wall_time_deadline_exceeded"
        reference_score = (
            OracleScore(False, False, (), False, True, "wall_time_deadline_exceeded")
            if timed_out or (deadline is not None and deadline.expired)
            else await self._score(
                case, reference_snapshot, config, "preflight-reference", 0, deadline
            )
        )
        timed_out = (
            timed_out
            or reference_score.failure_code == "wall_time_deadline_exceeded"
            or (deadline is not None and deadline.expired)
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
                failure_code=None
                if valid
                else ("wall_time_deadline_exceeded" if timed_out else "oracle_preflight_failed"),
            )
        )
        if not valid:
            records.append(
                self._not_run(
                    case,
                    config,
                    "live_model",
                    CaseStatus.LIVE_MODEL_NOT_RUN if timed_out else CaseStatus.UNSUPPORTED,
                    "wall_time_deadline_exceeded" if timed_out else "oracle_preflight_failed",
                )
            )
            return
        if deadline is not None and deadline.expired:
            record_deadline_timeout()
            return
        try:
            claim_live_authorization_once(authorization)
        except (OSError, ValueError) as error:
            code = (
                "live_authorization_replayed"
                if str(error) == "live_authorization_replayed"
                else "live_authorization_claim_failed"
            )
            records.append(
                self._not_run(
                    case,
                    config,
                    "live_model",
                    CaseStatus.LIVE_MODEL_NOT_RUN,
                    code,
                )
            )
            return
        if deadline is not None and deadline.expired:
            record_deadline_timeout()
            return
        result = await self._run_scripted(
            case,
            config,
            0,
            None,
            cancellation,
            live_authorization=authorization,
            live_limits=live_limits,
            deadline=deadline,
        )
        if deadline is not None:
            result = result.model_copy(update={"wall_time_seconds": deadline.elapsed_seconds})
        result = _finalize_live_case_result(result, deadline)
        records.append(result)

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

    async def _docker_readiness(
        self, config: EvaluationConfig, deadline: RunDeadline | None = None
    ) -> str | None:
        if config.image is None:
            return "image_not_configured"
        if deadline is not None and deadline.expired:
            return "wall_time_deadline_exceeded"
        try:
            docker_context = DockerContext(config.docker_context)
            with tempfile.TemporaryDirectory(prefix="repopilot-eval-probe-") as temp:
                readiness_call = diagnose_docker(
                    SandboxConfig(config.image),
                    Path(temp),
                    docker_context=docker_context,
                )
                readiness = (
                    await asyncio.wait_for(readiness_call, timeout=deadline.remaining_seconds)
                    if deadline is not None
                    else await readiness_call
                )
            return None if readiness.status is ReadinessStatus.READY else readiness.reason.value
        except (OSError, RuntimeError, ValueError, TimeoutError):
            return (
                "wall_time_deadline_exceeded"
                if deadline is not None and deadline.expired
                else "docker_not_ready"
            )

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
        *,
        live_authorization: LiveEvaluationAuthorization | None = None,
        live_limits: LiveEvaluationPreflight | None = None,
        deadline: RunDeadline | None = None,
    ) -> EvaluationCaseResult:
        started = time.monotonic()
        run_id = (
            live_authorization.run_id
            if live_authorization is not None
            else self._run_id(case.id, config, "scripted_agent", repetition)
        )
        live_model = (
            ModelIdentifier(live_authorization.provider_id, live_authorization.model_id)
            if live_authorization is not None
            else None
        )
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
        provider_creation_failure: str | None = None
        resolved_model_id: str | None = None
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
                input_model = live_model or _SCRIPTED_MODEL
                max_requests = live_authorization.max_model_requests if live_authorization else 4
                max_repairs = live_authorization.max_repair_attempts if live_authorization else 1
                max_wall = live_authorization.max_wall_seconds if live_authorization else 300
                remaining_wall = (
                    deadline.remaining_seconds if deadline is not None else float(max_wall)
                )
                max_input = live_authorization.max_input_tokens if live_authorization else 100_000
                max_output = live_authorization.max_output_tokens if live_authorization else 32_000
                multi_config = MultiStepConfig(
                    case.agent_view().task,
                    input_model,
                    run_id,
                    allow_repository_feedback=live_authorization is not None,
                    budget_limits=BudgetConfig(
                        max_model_requests=max_requests,
                        max_run_seconds=max_wall,
                        max_tool_calls_per_response=2,
                        max_total_tool_calls=max_requests,
                        max_repair_attempts=max_repairs,
                        max_reported_input_tokens=max_input,
                        max_reported_output_tokens=max_output,
                        deadline_at=None if deadline is None else deadline.expires_at,
                    ),
                    request_timeout_seconds=min(30.0, max(0.001, remaining_wall)),
                )
                loop_config = RepairLoopConfig(
                    allow_staged_writes=True,
                    verification_enabled=True,
                    repair_enabled=max_repairs > 0,
                    max_repair_attempts=max_repairs,
                    max_model_requests=max_requests,
                    max_tool_proposals=max_requests,
                    max_run_seconds=min(float(max_wall), max(0.001, remaining_wall)),
                    max_verification_seconds=min(
                        120.0, float(max_wall), max(0.001, remaining_wall)
                    ),
                    request_timeout_seconds=min(30.0, max(0.001, remaining_wall)),
                    max_input_tokens=max_input,
                    max_output_tokens=max_output,
                    test_paths=case.public_verification_targets,
                    allowed_modification_paths=case.allowed_modification_paths,
                    max_generated_patch_bytes=16_384,
                    deadline_at=None if deadline is None else deadline.expires_at,
                )
                disclosure = None
                if live_authorization is not None:
                    disclosure = RepairDisclosureAuthorization(
                        run_id,
                        identity,
                        frozenset(live_authorization.disclosure.source_paths),
                        live_authorization.disclosure.allow_candidate_source,
                        live_authorization.disclosure.allow_patch_content,
                        live_authorization.disclosure.allow_public_verification_feedback,
                        max_feedback_bytes=8_192,
                        verification_feedback_contract="safe-verification-v1",
                    )

                async def execute(provider: ModelProvider) -> RepairLoopResult:
                    orchestrator = RepairLoopOrchestrator(
                        provider=provider,
                        registry=registry,
                        dispatcher=dispatcher,
                        manager=manager,
                        handle=handle,
                        stager=stager,
                        sandbox=runner,
                        monotonic=self._monotonic,
                    )
                    return await orchestrator.run(
                        multi_config,
                        loop_config,
                        disclosure_authorization=disclosure,
                        cancellation=cancellation,
                    )

                if live_authorization is not None:
                    if self._live_session_factory is None or live_limits is None:
                        raise ValueError("live_provider_not_configured")
                    current_limits, authorization_error = self._live_preflight(
                        config,
                        (case,),
                        _pinned_image_digest(config.image) if config.image is not None else None,
                    )
                    if authorization_error is not None or current_limits != live_limits:
                        provider_creation_failure = authorization_error or "live_preflight_changed"
                    elif deadline is not None and deadline.expired:
                        provider_creation_failure = "wall_time_deadline_exceeded"
                    else:
                        try:
                            provider_timeout = (
                                deadline.remaining_seconds
                                if deadline is not None
                                else remaining_wall
                            )
                            if provider_timeout <= 0:
                                provider_creation_failure = "wall_time_deadline_exceeded"
                            else:
                                session = self._live_session_factory(
                                    run_id,
                                    input_model,
                                    dispatcher.disclosure_binding,
                                    case.allowed_modification_paths[0],
                                    hashlib.sha256(baseline).hexdigest(),
                                    live_authorization,
                                )
                                async with AsyncExitStack() as stack:
                                    provider = await asyncio.wait_for(
                                        stack.enter_async_context(session), timeout=provider_timeout
                                    )
                                    if (
                                        getattr(provider, "real_provider_request", False)
                                        is not True
                                    ):
                                        raise ValueError("live_provider_not_real")
                                    repair = await execute(provider)
                                    candidate_model_id = getattr(
                                        provider, "resolved_model_id", None
                                    )
                                    if isinstance(candidate_model_id, str):
                                        resolved_model_id = candidate_model_id
                        except TimeoutError:
                            provider_creation_failure = (
                                "wall_time_deadline_exceeded"
                                if deadline is not None and deadline.expired
                                else "provider_timeout"
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            provider_creation_failure = "provider_unavailable"
                else:
                    proposed_content = (
                        baseline.rstrip(b"\r\n") + b"\n\n# scripted initial candidate\n"
                    )
                    private_case = self._private_cases[case.id]
                    assert self._private_root is not None
                    scripted_content = verify_artifact(
                        self._private_root,
                        private_case.scripted_candidate.path,
                        private_case.scripted_candidate.sha256,
                    ).decode("utf-8", errors="strict")
                    scripted_provider = _scripted_provider(
                        case,
                        hashlib.sha256(baseline).hexdigest(),
                        proposed_content.decode("utf-8", errors="strict"),
                        hashlib.sha256(proposed_content).hexdigest(),
                        scripted_content,
                    )
                    repair = await execute(scripted_provider)
                if repair is not None:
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
                live_authorization=live_authorization,
            )
        if repair is None or snapshot is None:
            failed_code = (
                provider_creation_failure
                if provider_creation_failure is not None
                else repair.failure_reason
                if repair is not None and repair.failure_reason is not None
                else "candidate_integrity_mismatch"
            )
            return self._failed_candidate(
                case,
                config,
                run_id,
                started,
                fixture_unchanged,
                failed_code,
                checks,
                repetition,
                live_authorization=live_authorization,
                repair_result=repair,
                resolved_model_id=resolved_model_id,
            )
        real = (
            config.mode in (EvaluationMode.REAL_DOCKER, EvaluationMode.LIVE_MODEL)
            and repair.real_backend_used
        )
        public = (
            None
            if config.mode is EvaluationMode.SIMULATED
            else _safe_public_pass(repair, runner.image_digest)
        )
        oracle: OracleScore | None = None
        if config.mode in (EvaluationMode.REAL_DOCKER, EvaluationMode.LIVE_MODEL):
            if deadline is not None and deadline.expired:
                oracle = OracleScore(
                    False,
                    False,
                    (),
                    False,
                    False,
                    "wall_time_deadline_exceeded",
                )
            else:
                oracle = await self._score(
                    case, snapshot, config, "candidate", repetition, deadline
                )
        if deadline is not None and deadline.expired and oracle is not None:
            oracle = OracleScore(
                False,
                False,
                oracle.checks,
                oracle.real_backend_used,
                oracle.workspace_unchanged,
                "wall_time_deadline_exceeded",
            )
        oracle_evaluated = oracle is not None and oracle.real_backend_used
        succeeded = bool(
            oracle_evaluated
            and oracle is not None
            and oracle.task_passed
            and oracle.regression_passed
            and repair.all_required_checks_passed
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
        estimated_cost = _estimated_cost(
            config.live_pricing if live_authorization is not None else None,
            repair.input_tokens,
            repair.output_tokens,
        )
        return EvaluationCaseResult(
            case_id=case.id,
            run_id=str(run_id),
            repetition_index=repetition,
            mode=config.mode,
            baseline_kind="live_model" if live_authorization is not None else "scripted_agent",
            live_attempt_status=(
                LiveAttemptStatus.BUDGET_EXHAUSTED
                if live_authorization is not None
                and (
                    (deadline is not None and deadline.expired)
                    or (oracle is not None and oracle.failure_code == "wall_time_deadline_exceeded")
                    or (
                        repair.failure_category is not None
                        and repair.failure_category.value == "budget"
                    )
                )
                else LiveAttemptStatus.COMPLETED
                if live_authorization is not None and succeeded and repair.model_requests > 0
                else LiveAttemptStatus.FAILED
                if live_authorization is not None and repair.model_requests > 0
                else LiveAttemptStatus.NOT_RUN
                if live_authorization is not None
                else None
            ),
            status=CaseStatus.COMPLETED
            if workspace_unchanged and fixture_unchanged
            else CaseStatus.FAILED,
            provider=live_authorization.provider_id
            if live_authorization is not None
            else "scripted",
            model=live_authorization.model_id
            if live_authorization is not None
            else _SCRIPTED_MODEL.model_id,
            resolved_model_id=resolved_model_id,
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
                if config.mode in (EvaluationMode.REAL_DOCKER, EvaluationMode.LIVE_MODEL)
                and oracle is not None
                else repair.failure_category.value
                if repair.failure_category is not None
                else "verification"
            ),
            failure_code=(
                None
                if succeeded
                else _oracle_failure_code(oracle, runner.image_digest)
                if config.mode in (EvaluationMode.REAL_DOCKER, EvaluationMode.LIVE_MODEL)
                and oracle is not None
                and not (oracle.task_passed and oracle.regression_passed)
                else repair.failure_reason or "verification_not_complete"
            ),
            provider_failure_stage=repair.provider_failure_stage,
            staging_outcome=repair.initial_proposal_status.value
            if repair.initial_proposal_status is not None
            else "not_staged",
            resource_limits=_resource_dict(case),
            checks=checks + (() if oracle is None else oracle.checks),
            token_input=repair.input_tokens,
            token_output=repair.output_tokens,
            token_input_known_subtotal=repair.input_tokens_known_subtotal,
            token_output_known_subtotal=repair.output_tokens_known_subtotal,
            token_usage_reports=repair.usage_reports,
            token_usage_missing_reports=repair.missing_usage_reports,
            token_input_missing_reports=repair.input_missing_reports,
            token_output_missing_reports=repair.output_missing_reports,
            provider_request_count=repair.model_requests if live_authorization is not None else 0,
            estimated_cost_usd=estimated_cost,
            oracle_evaluated=oracle_evaluated,
        )

    async def _score(
        self,
        case: BenchmarkCase,
        snapshot: CandidateSnapshot,
        config: EvaluationConfig,
        purpose: str,
        repetition: int,
        deadline: RunDeadline | None = None,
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
            deadline_at=None if deadline is None else deadline.expires_at,
            monotonic=self._monotonic,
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
            live_attempt_status=(
                LiveAttemptStatus.CANCELLED
                if baseline == "live_model" and status is CaseStatus.INTERRUPTED
                else LiveAttemptStatus.NOT_RUN
                if baseline == "live_model"
                else None
            ),
            status=status,
            provider=(
                config.live_provider_id
                if config.mode is EvaluationMode.LIVE_MODEL
                else self._provider_label(config.mode)
            ),
            model=(
                config.live_model_id or "not_run"
                if config.mode is EvaluationMode.LIVE_MODEL
                else self._model_label(config.mode)
            ),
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
        live_authorization: LiveEvaluationAuthorization | None = None,
        repair_result: RepairLoopResult | None = None,
        resolved_model_id: str | None = None,
    ) -> EvaluationCaseResult:
        return EvaluationCaseResult(
            case_id=case.id,
            run_id=str(run_id),
            repetition_index=repetition,
            mode=config.mode,
            baseline_kind="live_model" if live_authorization is not None else "scripted_agent",
            live_attempt_status=(
                LiveAttemptStatus.CANCELLED
                if live_authorization is not None and status is CaseStatus.INTERRUPTED
                else LiveAttemptStatus.BUDGET_EXHAUSTED
                if live_authorization is not None
                and repair_result is not None
                and repair_result.failure_category is not None
                and repair_result.failure_category.value == "budget"
                else LiveAttemptStatus.NOT_RUN
                if live_authorization is not None
                and (repair_result is None or repair_result.model_requests == 0)
                else LiveAttemptStatus.FAILED
                if live_authorization is not None
                else None
            ),
            status=status,
            provider=live_authorization.provider_id
            if live_authorization is not None
            else "scripted",
            model=live_authorization.model_id
            if live_authorization is not None
            else _SCRIPTED_MODEL.model_id,
            resolved_model_id=resolved_model_id,
            candidate_count=0 if repair_result is None else repair_result.candidate_count,
            repair_attempts=0 if repair_result is None else repair_result.repair_attempts,
            proposals_submitted=(
                0 if repair_result is None else repair_result.patch_proposals_submitted
            ),
            staged_candidates=0 if repair_result is None else repair_result.candidate_count,
            verification_executions=(
                len(checks) if repair_result is None else repair_result.verification_executions
            ),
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
            failure_category=(
                "cancelled"
                if status is CaseStatus.INTERRUPTED
                else repair_result.failure_category.value
                if repair_result is not None and repair_result.failure_category is not None
                else "authorization"
                if live_authorization is not None
                and code.startswith(("authorization_", "pricing_", "live_preflight"))
                else "provider"
                if live_authorization is not None and code == "provider_unavailable"
                else "integrity"
            ),
            failure_code=code,
            provider_failure_stage=(
                None if repair_result is None else repair_result.provider_failure_stage
            ),
            staging_outcome="unknown",
            resource_limits=_resource_dict(case),
            checks=checks,
            token_input=None if repair_result is None else repair_result.input_tokens,
            token_output=None if repair_result is None else repair_result.output_tokens,
            token_input_known_subtotal=(
                None if repair_result is None else repair_result.input_tokens_known_subtotal
            ),
            token_output_known_subtotal=(
                None if repair_result is None else repair_result.output_tokens_known_subtotal
            ),
            token_usage_reports=0 if repair_result is None else repair_result.usage_reports,
            token_usage_missing_reports=(
                0 if repair_result is None else repair_result.missing_usage_reports
            ),
            token_input_missing_reports=(
                0 if repair_result is None else repair_result.input_missing_reports
            ),
            token_output_missing_reports=(
                0 if repair_result is None else repair_result.output_missing_reports
            ),
            provider_request_count=(
                0
                if repair_result is None or live_authorization is None
                else repair_result.model_requests
            ),
            estimated_cost_usd=(
                None
                if repair_result is None or live_authorization is None
                else _estimated_cost(
                    config.live_pricing,
                    repair_result.input_tokens,
                    repair_result.output_tokens,
                )
            ),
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


def _estimated_cost(
    pricing: LivePricingConfiguration | None,
    input_tokens: int | None,
    output_tokens: int | None,
) -> float | None:
    if pricing is None or input_tokens is None or output_tokens is None:
        return None
    amount = Decimal(input_tokens) * pricing.input_usd_per_million_tokens / Decimal(
        1_000_000
    ) + Decimal(output_tokens) * pricing.output_usd_per_million_tokens / Decimal(1_000_000)
    return float(amount)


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
    if oracle.failure_code == "wall_time_deadline_exceeded":
        return "budget"
    return "verification" if _oracle_checks_complete(oracle, expected_image) else "infrastructure"


def _finalize_live_case_result(
    result: EvaluationCaseResult, deadline: RunDeadline | None
) -> EvaluationCaseResult:
    """Make the authoritative live success decision after per-case result assembly."""
    if result.mode is not EvaluationMode.LIVE_MODEL or deadline is None:
        return result
    if deadline.expired:
        return result.model_copy(
            update={
                "live_attempt_status": LiveAttemptStatus.BUDGET_EXHAUSTED,
                "failure_category": "budget",
                "failure_code": "wall_time_deadline_exceeded",
                "task_oracle_passed": False,
                "all_required_checks_passed": False,
            }
        )
    success_eligible = (
        result.status is CaseStatus.COMPLETED
        and result.live_attempt_status is LiveAttemptStatus.COMPLETED
        and result.failure_code is None
        and result.failure_category is None
        and result.all_required_checks_passed is True
        and result.oracle_evaluated
        and result.regression_applicable
        and result.task_oracle_passed is True
        and result.regression_oracle_passed is True
        and result.source_unchanged is True
    )
    if success_eligible or result.live_attempt_status is not LiveAttemptStatus.COMPLETED:
        return result
    return result.model_copy(
        update={
            "live_attempt_status": LiveAttemptStatus.FAILED,
            "failure_category": "verification",
            "failure_code": "verification_not_complete",
            "task_oracle_passed": False,
            "all_required_checks_passed": False,
        }
    )


def _oracle_failure_code(oracle: OracleScore, expected_image: str) -> str:
    if oracle.failure_code is not None:
        return oracle.failure_code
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
