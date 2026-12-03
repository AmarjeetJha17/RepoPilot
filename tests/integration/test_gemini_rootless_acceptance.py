"""Opt-in end-to-end Gemini continuation acceptance with a real rootless verifier."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from google.genai import types

from repopilot.agent.budget import BudgetConfig
from repopilot.agent.multistep import MultiStepConfig
from repopilot.application.patch_staging import PatchStager, PatchStagingStatus
from repopilot.application.repair_loop import (
    RepairLoopConfig,
    RepairLoopOrchestrator,
    RepairOutcome,
)
from repopilot.context import RepositoryIntelligence
from repopilot.evaluation.fixtures import tree_sha256
from repopilot.evaluation.manifest import load_manifest
from repopilot.evaluation.oracle import capture_final_candidate, score_candidate_with_docker
from repopilot.providers.adapters.gemini import GeminiModelProvider
from repopilot.providers.base import ModelIdentifier
from repopilot.sandbox.docker_backend import DockerCliBackend
from repopilot.sandbox.execution import (
    CleanupStatus,
    SandboxConfig,
    SandboxLimits,
    SandboxRunner,
)
from repopilot.sandbox.workspace import WorkspaceManager, workspace_identity_for_handle
from repopilot.security.capabilities import Capability
from repopilot.security.policy import AuthorizationContext, DefaultPolicyEngine, ExecutionWorkspace
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.dispatcher import ReadOnlyToolDispatcher

IMAGE = (
    "amarjeet04/repopilot-verifier@"
    "sha256:03e2dd7896e0a87f4c8599e7ec0b906518d72f78f387b61c92fcce16ea29f9d3"
)
MODEL = ModelIdentifier("gemini", "gemini-3.5-flash-lite")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not sys.platform.startswith("linux")
        or not os.environ.get("REPOPILOT_RUN_ROOTLESS_GEMINI_ACCEPTANCE")
        or not os.environ.get("REPOPILOT_PRIVATE_BENCHMARK_ROOT")
        or not os.environ.get("REPOPILOT_GEMINI_ACCEPTANCE_CANDIDATE"),
        reason="Opt in to external private-oracle and rootless Docker acceptance.",
    ),
]


def _response(
    *,
    name: str,
    arguments: dict[str, object],
    call_id: str,
    signature: bytes | None,
) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        model_version=MODEL.model_id,
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id=call_id,
                                name=name,
                                args=arguments,
                            ),
                            thought_signature=signature,
                        )
                    ],
                ),
                finish_reason="STOP",
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=9,
            candidates_token_count=4,
            thoughts_token_count=2,
            tool_use_prompt_token_count=0,
            total_token_count=15,
        ),
    )


def test_gemini_read_patch_rootless_verification_and_private_oracle_acceptance(
    tmp_path: Path,
) -> None:
    repository = Path(__file__).resolve().parents[2]
    suite_root = repository / "benchmarks/suites/python-maintenance-heldout-v2"
    private_root = Path(os.environ["REPOPILOT_PRIVATE_BENCHMARK_ROOT"])
    image = os.environ.get("REPOPILOT_EVALUATION_IMAGE", IMAGE)
    assert image == IMAGE
    assert private_root.is_dir() and not private_root.is_symlink()

    suite = load_manifest(
        suite_root / "manifest.json",
        benchmark_root=suite_root / "fixtures",
        private_root=private_root,
    )
    case = next(item for item in suite.manifest.cases if item.id == "case-101")
    assert suite.manifest.suite_id == "python-maintenance-heldout-v2"
    assert suite.manifest.suite_version == "2.0.0"
    assert suite.manifest_sha256 == (
        "70183f2f0d703f5ba4f131b54ef0d677239df113dcde2019458229035e5e41fe"
    )
    assert case.allowed_modification_paths == ("src/target.py",)

    fixture_root = suite_root / "fixtures" / case.fixture_ref
    fixture_digest_before = tree_sha256(fixture_root)
    oracle_digest_before = tree_sha256(private_root)
    source_target = fixture_root / "src/target.py"
    baseline = source_target.read_bytes()
    baseline_sha256 = hashlib.sha256(baseline).hexdigest()
    candidate_path = Path(os.environ["REPOPILOT_GEMINI_ACCEPTANCE_CANDIDATE"]).resolve(strict=True)
    repository = Path(__file__).resolve().parents[2]
    if candidate_path.is_relative_to(repository) or not candidate_path.is_file():
        raise ValueError("acceptance candidate must be an external regular file")
    candidate = candidate_path.read_text(encoding="utf-8")

    read_response = _response(
        name="repo_read_text",
        arguments={"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
        call_id="provider-read-101",
        signature=b"opaque-read-signature",
    )
    proposal_response = _response(
        name="propose_patch",
        arguments={
            "schema_version": 1,
            "replacements": [
                {
                    "path": "src/target.py",
                    "operation": "replace_text",
                    "expected_sha256": baseline_sha256,
                    "content": candidate,
                }
            ],
        },
        call_id="provider-proposal-101",
        signature=None,
    )
    client = MagicMock()
    send = AsyncMock(side_effect=(read_response, proposal_response))
    client.aio.models.generate_content = send
    provider = GeminiModelProvider(client=client)

    run_id = uuid4()
    workspace_root = tmp_path / "managed-workspaces"
    workspace_root.mkdir(mode=0o700)
    manager = WorkspaceManager(temp_root=workspace_root)
    handle = manager.prepare(fixture_root)
    identity = workspace_identity_for_handle(handle)
    registry = create_readonly_tool_registry()
    policy_authorization = AuthorizationContext(
        str(run_id),
        handle.staging_root,
        ExecutionWorkspace.STAGING,
        identity,
        frozenset(
            {
                Capability.REPOSITORY_READ,
                Capability.STAGED_FILE_MODIFICATION,
            }
        ),
    )
    dispatcher = ReadOnlyToolDispatcher(
        registry=registry,
        policy_engine=DefaultPolicyEngine(registry),
        authorization=policy_authorization,
        manager=manager,
        handle=handle,
        intelligence=RepositoryIntelligence(manager, handle),
    )
    stager = PatchStager(manager, handle, policy_authorization)
    sandbox_authorization = AuthorizationContext(
        str(run_id),
        handle.staging_root,
        ExecutionWorkspace.SANDBOX,
        identity,
        frozenset({Capability.SANDBOXED_TEST_EXECUTION}),
    )
    sandbox = SandboxRunner(
        manager,
        handle,
        sandbox_authorization,
        SandboxConfig(image),
        DockerCliBackend("rootless"),
        limits=SandboxLimits(
            timeout_seconds=case.resource_limits.timeout_seconds,
            memory_bytes=case.resource_limits.memory_bytes,
            cpu_count=float(case.resource_limits.cpu_count),
            pids=case.resource_limits.pids,
            tmpfs_bytes=case.resource_limits.tmpfs_bytes,
            output_bytes=case.resource_limits.output_bytes,
        ),
    )
    session_context = provider.live_evaluation_session(
        run_id=run_id,
        model=MODEL,
        workspace_binding=dispatcher.disclosure_binding,
        approved_path="src/target.py",
        approved_sha256=baseline_sha256,
        max_requests=2,
        max_input_tokens=12_000,
        max_output_tokens=4_000,
    )
    multi_config = MultiStepConfig(
        case.task,
        MODEL,
        run_id,
        allow_repository_feedback=True,
        budget_limits=BudgetConfig(
            max_model_requests=2,
            max_run_seconds=180,
            max_tool_calls_per_response=1,
            max_total_tool_calls=2,
            max_repair_attempts=0,
            max_reported_input_tokens=12_000,
            max_reported_output_tokens=4_000,
        ),
    )
    repair_config = RepairLoopConfig(
        allow_staged_writes=True,
        verification_enabled=True,
        repair_enabled=False,
        max_repair_attempts=0,
        max_model_requests=2,
        max_tool_proposals=2,
        max_run_seconds=180,
        max_verification_seconds=120,
        request_timeout_seconds=30,
        max_input_tokens=12_000,
        max_output_tokens=4_000,
        test_paths=case.public_verification_targets,
        allowed_modification_paths=case.allowed_modification_paths,
    )

    snapshot = None
    try:

        async def execute():
            with session_context as session:
                repair = await RepairLoopOrchestrator(
                    provider=session,
                    registry=registry,
                    dispatcher=dispatcher,
                    manager=manager,
                    handle=handle,
                    stager=stager,
                    sandbox=sandbox,
                ).run(multi_config, repair_config)
                resolved_model = session.resolved_model_id
            await provider.close()
            return repair, resolved_model

        repair, resolved_model = asyncio.run(execute())
        assert repair.outcome is RepairOutcome.VERIFIED_CHECKS_PASSED
        assert repair.source_unchanged is True
        assert repair.changed_paths == ("src/target.py",)
        assert repair.patch_proposals_submitted == 1
        assert repair.model_requests == send.await_count == 2
        assert repair.input_tokens == 18
        assert repair.output_tokens == 12
        assert repair.usage_reports == 2
        assert repair.missing_usage_reports == 0
        assert resolved_model == MODEL.model_id
        assert repair.attempts[0].staging_status is PatchStagingStatus.STAGED
        assert len(repair.attempts[0].check_records) == 2
        assert all(check.status.value == "passed" for check in repair.attempts[0].check_records)
        assert all(
            check.cleanup is CleanupStatus.REMOVED for check in repair.attempts[0].check_records
        )
        assert all(
            check.real_container and check.isolation_inspected
            for check in repair.attempts[0].check_records
        )
        assert all(
            check.image_digest == IMAGE.split("@", 1)[1]
            for check in repair.attempts[0].check_records
        )

        continuation_contents = send.await_args_list[1].kwargs["contents"]
        assert continuation_contents[1] is read_response.candidates[0].content
        assert continuation_contents[2].parts[0].function_response.id == "provider-read-101"
        assert continuation_contents[2].parts[0].function_response.name == "repo_read_text"
        assert send.await_args_list[0].kwargs["config"].automatic_function_calling.disable is True
        assert send.await_args_list[1].kwargs["config"].automatic_function_calling.disable is True
        assert send.await_args_list[0].kwargs["config"].http_options.retry_options.attempts == 1
        assert send.await_args_list[1].kwargs["config"].http_options.retry_options.attempts == 1

        snapshot = capture_final_candidate(manager, handle, case, repair)
        assert (
            hashlib.sha256(dict(snapshot.files)["src/target.py"]).hexdigest()
            == snapshot.candidate_sha256
        )
    finally:
        manager.close()

    assert snapshot is not None
    private_case = next(item for item in suite.private_cases if item.case_id == case.id)
    oracle = asyncio.run(
        score_candidate_with_docker(
            snapshot=snapshot,
            case=case,
            private_artifacts=private_case,
            private_root=private_root,
            benchmark_root=suite_root / "fixtures",
            image=IMAGE,
            docker_context="rootless",
            run_id=uuid4(),
            temp_root=tmp_path,
        )
    )
    assert oracle.task_passed is True
    assert oracle.regression_passed is True
    assert oracle.real_backend_used is True
    assert oracle.workspace_unchanged is True
    assert len(oracle.checks) == 2
    assert all(check.status == "passed" for check in oracle.checks)
    assert all(check.cleanup == CleanupStatus.REMOVED.value for check in oracle.checks)
    assert all(check.real_container and check.isolation_inspected for check in oracle.checks)
    assert all(check.image_digest == IMAGE.split("@", 1)[1] for check in oracle.checks)
    assert tree_sha256(fixture_root) == fixture_digest_before == case.fixture_sha256
    assert tree_sha256(private_root) == oracle_digest_before
