"""Injected Gemini calls exercise the actual staged-read policy boundary."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from google import genai
from google.genai import types

from repopilot.agent.multistep import MultiStepAgentOrchestrator, MultiStepConfig
from repopilot.context import RepositoryIntelligence
from repopilot.providers.adapters.gemini import GeminiModelProvider
from repopilot.providers.base import ModelIdentifier
from repopilot.sandbox.workspace import WorkspaceManager
from repopilot.security.capabilities import Capability
from repopilot.security.policy import AuthorizationContext, DefaultPolicyEngine, ExecutionWorkspace
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.dispatcher import ReadOnlyToolDispatcher, workspace_identity_for_handle

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux workspace boundary."),
]

MODEL = ModelIdentifier("gemini", "gemini-3.5-flash-lite")
SOURCE = b"def normalize_label(value):\n    return value\n"


def _response(*, read: bool, signature: bytes = b"opaque-signature"):
    part = (
        types.Part(
            function_call=types.FunctionCall(
                name="repo_read_text",
                args={"path": "src/target.py"},
                id="provider-read-call" if read else None,
            ),
            thought_signature=signature,
        )
        if read
        else types.Part(text="read completed")
    )
    return types.GenerateContentResponse(
        model_version=MODEL.model_id,
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[part]),
                finish_reason="STOP",
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=11,
            candidates_token_count=5,
            thoughts_token_count=2,
            tool_use_prompt_token_count=0,
            total_token_count=18,
        ),
    )


@pytest.mark.parametrize(
    ("capabilities", "expected_outcome", "expected_reason"),
    [
        (
            frozenset({Capability.REPOSITORY_READ}),
            "text_response",
            "success",
        ),
        (frozenset(), "tool_execution_failed", "scope_policy_rejected"),
    ],
)
def test_gemini_scoped_read_reaches_dispatcher_with_exact_path(
    tmp_path: Path,
    capabilities: frozenset[Capability],
    expected_outcome: str,
    expected_reason: str,
) -> None:
    source = tmp_path / "source"
    target = source / "src/target.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(SOURCE)
    staging = tmp_path / "staging"
    staging.mkdir()
    manager = WorkspaceManager(temp_root=staging)
    handle = manager.prepare(source)
    run_id = uuid4()
    registry = create_readonly_tool_registry()
    authorization = AuthorizationContext(
        run_id=str(run_id),
        workspace_root=handle.staging_root,
        workspace=ExecutionWorkspace.STAGING,
        workspace_identity=workspace_identity_for_handle(handle),
        allowed_capabilities=capabilities,
    )
    dispatcher = ReadOnlyToolDispatcher(
        registry=registry,
        policy_engine=DefaultPolicyEngine(registry),
        authorization=authorization,
        manager=manager,
        handle=handle,
        intelligence=RepositoryIntelligence(manager, handle),
    )
    client = MagicMock()
    send = AsyncMock(side_effect=(_response(read=True), _response(read=False)))
    client.aio.models.generate_content = send
    provider = GeminiModelProvider(client=client)
    workspace = dispatcher.disclosure_binding
    session_context = provider.live_evaluation_session(
        run_id=run_id,
        model=MODEL,
        workspace_binding=workspace,
        approved_path="src/target.py",
        approved_sha256=hashlib.sha256(SOURCE).hexdigest(),
        max_requests=2,
        max_input_tokens=2_000,
        max_output_tokens=500,
    )

    async def scenario():
        with session_context as session:
            agent = MultiStepAgentOrchestrator(
                provider=session,
                registry=registry,
                dispatcher=dispatcher,
            )
            result = await agent.run(
                MultiStepConfig(
                    "Normalize labels.",
                    MODEL,
                    run_id,
                    allow_repository_feedback=True,
                )
            )
        await provider.close()
        return result

    try:
        result = asyncio.run(scenario())
        assert result.outcome.value == expected_outcome
        if expected_outcome == "text_response":
            assert result.tool_results[0].ok is True
            tool_output = json.loads(result.tool_results[0].output)
            assert tool_output["payload"]["text"] == SOURCE.decode()
            assert result.budget_snapshot.usage.input_tokens == 22
            assert result.budget_snapshot.usage.output_tokens == 14
        else:
            assert result.run.transition_history[-1].reason_code == expected_reason
            assert result.budget_snapshot.usage.input_tokens == 11
            assert result.budget_snapshot.usage.output_tokens == 7
        assert send.await_count == (2 if expected_outcome == "text_response" else 1)
        assert target.read_bytes() == SOURCE
    finally:
        manager.close()


def test_second_request_failure_preserves_first_usage_and_safe_stage(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = source / "src/target.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(SOURCE)
    staging = tmp_path / "staging"
    staging.mkdir()
    manager = WorkspaceManager(temp_root=staging)
    handle = manager.prepare(source)
    run_id = uuid4()
    registry = create_readonly_tool_registry()
    authorization = AuthorizationContext(
        run_id=str(run_id),
        workspace_root=handle.staging_root,
        workspace=ExecutionWorkspace.STAGING,
        workspace_identity=workspace_identity_for_handle(handle),
        allowed_capabilities=frozenset({Capability.REPOSITORY_READ}),
    )
    dispatcher = ReadOnlyToolDispatcher(
        registry=registry,
        policy_engine=DefaultPolicyEngine(registry),
        authorization=authorization,
        manager=manager,
        handle=handle,
        intelligence=RepositoryIntelligence(manager, handle),
    )
    api_error = genai.errors.APIError(400, {"error": {"message": "private detail omitted"}})
    client = MagicMock()
    send = AsyncMock(side_effect=(_response(read=True), api_error))
    client.aio.models.generate_content = send
    provider = GeminiModelProvider(client=client)
    session_context = provider.live_evaluation_session(
        run_id=run_id,
        model=MODEL,
        workspace_binding=dispatcher.disclosure_binding,
        approved_path="src/target.py",
        approved_sha256=hashlib.sha256(SOURCE).hexdigest(),
        max_requests=2,
        max_input_tokens=2_000,
        max_output_tokens=500,
    )

    async def scenario():
        with session_context as session:
            agent = MultiStepAgentOrchestrator(
                provider=session,
                registry=registry,
                dispatcher=dispatcher,
            )
            result = await agent.run(
                MultiStepConfig(
                    "Read the authorized file.",
                    MODEL,
                    run_id,
                    allow_repository_feedback=True,
                )
            )
        await provider.close()
        return result

    try:
        result = asyncio.run(scenario())
        assert result.outcome.value == "provider_error"
        assert result.run.transition_history[-1].reason_code == "provider_request_rejected"
        assert result.provider_failure_stage == "read_continuation"
        usage = result.budget_snapshot.usage
        assert result.budget_snapshot.model_requests == 2
        assert usage.input_tokens is None
        assert usage.output_tokens is None
        assert usage.input_tokens_known_subtotal == 11
        assert usage.output_tokens_known_subtotal == 7
        assert usage.reports == 2
        assert usage.missing_reports == 1
        assert target.read_bytes() == SOURCE
        assert "private detail" not in str(result)
    finally:
        manager.close()
