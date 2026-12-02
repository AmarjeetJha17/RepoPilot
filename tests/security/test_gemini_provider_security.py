"""Gemini-specific provider, continuation, and disclosure boundaries."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from google.genai import types

from repopilot.providers.adapters.gemini import (
    GeminiCredentialsMissingError,
    GeminiModelProvider,
)
from repopilot.providers.base import (
    ContinuationUnsupportedError,
    ModelIdentifier,
    ModelMessage,
    ModelRequest,
    ModelRole,
)
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.proposals import create_patch_proposal_registry

pytestmark = pytest.mark.security


def test_gemini_requires_its_own_explicit_key_and_never_falls_back_to_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-used")

    with pytest.raises(GeminiCredentialsMissingError, match="GEMINI_API_KEY"):
        GeminiModelProvider()


def test_gemini_rejects_unauthorized_read_paths_before_continuation() -> None:
    model = ModelIdentifier("gemini", "gemini-3.5-flash-lite")
    run_id, workspace = uuid4(), object()
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name="repo_read_text",
                                args={"path": "private/oracle.py"},
                            )
                        )
                    ],
                ),
                finish_reason="STOP",
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1,
            candidates_token_count=1,
            thoughts_token_count=0,
            tool_use_prompt_token_count=0,
            total_token_count=2,
        ),
    )
    client = MagicMock()
    send = AsyncMock(return_value=response)
    client.aio.models.generate_content = send
    provider = GeminiModelProvider(client=client)
    schemas = tuple(create_readonly_tool_registry().export_schemas()) + tuple(
        create_patch_proposal_registry().export_schemas()
    )
    request = ModelRequest(
        model,
        (ModelMessage(ModelRole.SYSTEM, "rules"), ModelMessage(ModelRole.USER, "task")),
        schemas,
        run_id=run_id,
        workspace_binding=workspace,
    )

    async def scenario() -> None:
        with (
            provider.live_evaluation_session(
                run_id=run_id,
                model=model,
                workspace_binding=workspace,
                approved_path="src/target.py",
                approved_sha256="a" * 64,
                max_requests=2,
                max_input_tokens=10_000,
                max_output_tokens=100,
            ) as session,
            pytest.raises(ContinuationUnsupportedError) as raised,
        ):
            await session.next_action(request)
            assert raised.value.failure_code == "disallowed_source_path"
            assert raised.value.usage is not None
            assert raised.value.usage.input_tokens == 1
            assert raised.value.usage.output_tokens == 1
        await provider.close()

    asyncio.run(scenario())
    assert send.await_count == 1
