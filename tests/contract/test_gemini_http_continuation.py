"""Serialization contract tests for Gemini's manual function-call continuation."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from google import genai
from google.genai import types

from repopilot.providers.adapters.gemini import GeminiModelProvider
from repopilot.providers.base import (
    ModelIdentifier,
    ModelMessage,
    ModelRequest,
    ModelRole,
    ProviderPermanentError,
)
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.proposals import create_patch_proposal_registry

MODEL = ModelIdentifier("gemini", "gemini-3.5-flash-lite")
SIGNATURE = b"synthetic-opaque-thought-signature"
PATH = "src/target.py"
DIGEST = "a" * 64
pytestmark = pytest.mark.contract


def _response(call_name: str, arguments: dict[str, object], call_id: str) -> bytes:
    return json.dumps(
        {
            "modelVersion": MODEL.model_id,
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "id": call_id,
                                    "name": call_name,
                                    "args": arguments,
                                },
                                "thoughtSignature": base64.b64encode(SIGNATURE).decode("ascii"),
                            }
                        ],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 12,
                "candidatesTokenCount": 7,
                "thoughtsTokenCount": 0,
                "totalTokenCount": 19,
            },
        }
    ).encode()


def _read_arguments() -> dict[str, object]:
    return {"path": PATH, "max_bytes": 8192, "max_lines": 100}


def _patch_arguments() -> dict[str, object]:
    return {
        "schema_version": 1,
        "replacements": [
            {
                "path": PATH,
                "operation": "replace_text",
                "expected_sha256": DIGEST,
                "content": "# synthetic patch\n",
            }
        ],
    }


def _initial_request(run_id, workspace) -> ModelRequest:
    tools = tuple(create_readonly_tool_registry().export_schemas()) + tuple(
        create_patch_proposal_registry().export_schemas()
    )
    return ModelRequest(
        MODEL,
        (
            ModelMessage(ModelRole.SYSTEM, "synthetic trusted rules"),
            ModelMessage(ModelRole.USER, "synthetic public task"),
        ),
        tools,
        run_id=run_id,
        workspace_binding=workspace,
    )


def _run_continuation(
    *,
    replies: list[httpx.Response],
    captured: list[tuple[str, dict[str, Any]]],
) -> tuple[GeminiModelProvider, ModelRequest, object, tuple[Any, object, UUID]]:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append((str(request.url), body))
        return replies.pop(0)

    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    sdk_client = genai.Client(
        api_key="local-test-key",
        http_options=types.HttpOptions(
            base_url="http://gemini.test",
            api_version="v1beta",
            httpx_async_client=http_client,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    provider = GeminiModelProvider(client=sdk_client)
    run_id, workspace = uuid4(), object()
    request = _initial_request(run_id, workspace)
    session_context = provider.live_evaluation_session(
        run_id=run_id,
        model=MODEL,
        workspace_binding=workspace,
        approved_path=PATH,
        approved_sha256=DIGEST,
        max_requests=4,
        max_input_tokens=12_000,
        max_output_tokens=4_000,
    )
    return provider, request, session_context, (sdk_client, workspace, run_id)


def _read_http_response() -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "application/json"},
        content=_response("repo_read_text", _read_arguments(), "sdk-read-call"),
    )


def _proposal_http_response() -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "application/json"},
        content=_response("propose_patch", _patch_arguments(), "sdk-proposal-call"),
    )


def test_sdk_serializes_complete_signed_read_continuation_payload() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []
    provider, request, session_context, resources = _run_continuation(
        replies=[_read_http_response(), _proposal_http_response()], captured=captured
    )
    sdk_client, workspace, run_id = resources

    async def scenario() -> None:
        with session_context as session:
            read = await session.next_action(request)
            followup = ModelRequest(
                MODEL,
                (
                    *request.messages,
                    ModelMessage(ModelRole.ASSISTANT, "", read.tool_calls),
                    ModelMessage(
                        ModelRole.TOOL,
                        "synthetic authorized read result",
                        tool_call_id=read.tool_calls[0].id,
                    ),
                ),
                request.tools,
                run_id=run_id,
                workspace_binding=workspace,
                continuation=read.continuation,
            )
            proposal = await session.next_action(followup)
            assert proposal.tool_calls[0].name == "propose_patch"
        await sdk_client.aio.aclose()

    asyncio.run(scenario())

    assert len(captured) == 2
    expected_url = "http://gemini.test/v1beta/models/gemini-3.5-flash-lite:generateContent"
    assert all(url == expected_url for url, _ in captured)
    first, second = (item[1] for item in captured)
    assert set(second) == {"contents", "generationConfig", "systemInstruction", "tools"}
    assert second["contents"] == [
        {"role": "user", "parts": [{"text": "synthetic public task"}]},
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {
                        "id": "sdk-read-call",
                        "name": "repo_read_text",
                        "args": _read_arguments(),
                    },
                    "thoughtSignature": base64.b64encode(SIGNATURE).decode("ascii"),
                }
            ],
        },
        {
            "role": "tool",
            "parts": [
                {
                    "functionResponse": {
                        "id": "sdk-read-call",
                        "name": "repo_read_text",
                        "response": {"output": "synthetic authorized read result"},
                    }
                }
            ],
        },
    ]
    assert second["generationConfig"] == {"maxOutputTokens": 3_993}
    assert second["systemInstruction"] == {
        "role": "user",
        "parts": [
            {
                "text": (
                    "synthetic trusted rules\n\nLive evaluation scope: the only authorized "
                    'repository path is "src/target.py", as a normalized relative POSIX path. '
                    "Use this exact path for the single propose_patch replacement. Do not use "
                    "./, absolute paths, or any other file path. Follow the declared argument "
                    "schema exactly."
                )
            }
        ],
    }
    assert second["tools"] == first["tools"]
    declarations = second["tools"][0]["functionDeclarations"]
    assert [item["name"] for item in declarations] == ["repo_read_text", "propose_patch"]
    assert all("parameters_json_schema" in item for item in declarations)
    assert "toolConfig" not in second


@pytest.mark.parametrize(
    ("provider_message", "expected_code"),
    [
        ("Function call is missing a thought_signature", "missing_thought_signature"),
        ("Thought signature is not valid", "invalid_thought_signature"),
        (
            "Function response id does not match the function call id",
            "mismatched_function_response",
        ),
        ("Invalid function declaration tool configuration", "invalid_tool_configuration"),
        ("Unclassified synthetic invalid request", "provider_request_rejected"),
    ],
)
def test_second_request_http_400_is_safely_classified_without_retry(
    provider_message: str, expected_code: str
) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []
    rejected = httpx.Response(
        400,
        headers={"content-type": "application/json"},
        json={"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": provider_message}},
    )
    provider, request, session_context, resources = _run_continuation(
        replies=[_read_http_response(), rejected], captured=captured
    )
    sdk_client, workspace, run_id = resources

    async def scenario() -> None:
        with session_context as session:
            read = await session.next_action(request)
            followup = ModelRequest(
                MODEL,
                (
                    *request.messages,
                    ModelMessage(ModelRole.ASSISTANT, "", read.tool_calls),
                    ModelMessage(
                        ModelRole.TOOL,
                        "synthetic authorized read result",
                        tool_call_id=read.tool_calls[0].id,
                    ),
                ),
                request.tools,
                run_id=run_id,
                workspace_binding=workspace,
                continuation=read.continuation,
            )
            with pytest.raises(ProviderPermanentError) as raised:
                await session.next_action(followup)
            assert raised.value.failure_code == expected_code
            assert raised.value.failure_stage == "read_continuation"
            assert raised.value.__suppress_context__
            assert provider_message not in str(raised.value)
        await sdk_client.aio.aclose()

    asyncio.run(scenario())
    assert len(captured) == 2
