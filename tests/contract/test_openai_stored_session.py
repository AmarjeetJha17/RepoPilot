"""Stored-response wire protocol and process-local disclosure authority."""

import asyncio
import hashlib
import json
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from openai.types.responses import Response, ResponseFunctionToolCall, ResponseReasoningItem

from repopilot.providers.adapters.openai import OpenAIModelProvider
from repopilot.providers.base import (
    ContinuationUnsupportedError,
    ModelIdentifier,
    ModelMessage,
    ModelRequest,
    ModelRole,
    ProviderIncompleteError,
    ProviderPermanentError,
    ProviderTimeoutError,
    TextResponse,
    ToolCallResponse,
)
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.proposals import create_patch_proposal_registry

MODEL = ModelIdentifier("openai", "test-snapshot")
TEXT = "VALUE = 17\n"
DIGEST = hashlib.sha256(TEXT.encode()).hexdigest()
pytestmark = pytest.mark.contract


def sdk_response(*, previous=None, final=False, calls=("call_a", "call_b")):
    return Response.model_construct(
        id="resp_two" if final else "resp_one",
        model=MODEL.model_id,
        previous_response_id=previous,
        status="completed",
        output=[
            ResponseReasoningItem(id="rs_1", type="reasoning", summary=[]),
            *(
                [message()]
                if final
                else [
                    ResponseFunctionToolCall(
                        name="repo_read_text",
                        call_id=i,
                        arguments='{"path":"example.py"}',
                        type="function_call",
                        status="completed",
                    )
                    for i in calls
                ]
            ),
        ],
    )


def message():
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    return ResponseOutputMessage(
        id="msg_1",
        role="assistant",
        status="completed",
        type="message",
        content=[ResponseOutputText(text="done", annotations=[], type="output_text")],
    )


def output():
    return json.dumps(
        {
            "status": "success",
            "executed": True,
            "reason_code": None,
            "truncated": False,
            "trust": "untrusted_repository_data",
            "payload": {
                "text": TEXT,
                "path": "example.py",
                "sha256": DIGEST,
                "baseline_matches": True,
                "truncated": False,
                "start_line": 1,
                "end_line_exclusive": 2,
                "total_lines": 1,
            },
        }
    )


def proposal_response(previous="resp_one"):
    return Response.model_construct(
        id="resp_proposal",
        model=MODEL.model_id,
        previous_response_id=previous,
        status="completed",
        output=[
            ResponseReasoningItem(id="rs_proposal", type="reasoning", summary=[]),
            ResponseFunctionToolCall(
                name="propose_patch",
                call_id="proposal_call",
                arguments=json.dumps(
                    {
                        "schema_version": 1,
                        "replacements": [
                            {
                                "path": "example.py",
                                "operation": "replace_text",
                                "expected_sha256": DIGEST,
                                "content": "VALUE = 18\n",
                            }
                        ],
                    }
                ),
                type="function_call",
                status="completed",
            ),
        ],
    )


def setup_session(*responses, proposals=False):
    client = MagicMock()
    create = AsyncMock(side_effect=responses)
    client.with_options.return_value.responses.create = create
    run, workspace = uuid4(), object()
    context = OpenAIModelProvider(client=client).stored_read_session(
        run_id=run,
        model=MODEL,
        workspace_binding=workspace,
        approved_path="example.py",
        approved_sha256=DIGEST,
    )
    tools = create_readonly_tool_registry().export_schemas()
    if proposals:
        tools.extend(create_patch_proposal_registry().export_schemas())
    request = ModelRequest(
        MODEL,
        (ModelMessage(ModelRole.SYSTEM, "rules"), ModelMessage(ModelRole.USER, "task")),
        tuple(tools),
        run_id=run,
        workspace_binding=workspace,
    )
    return context, request, create


def follow(request, result):
    return replace(
        request,
        continuation=result.continuation,
        messages=(
            *request.messages,
            ModelMessage(ModelRole.ASSISTANT, "", result.tool_calls),
            *(ModelMessage(ModelRole.TOOL, output(), tool_call_id=c.id) for c in result.tool_calls),
        ),
    )


def test_only_new_correlated_results_are_sent():
    context, request, create = setup_session(
        sdk_response(), sdk_response(previous="resp_one", final=True)
    )

    async def scenario():
        with context as session:
            first = await session.next_action(request)
            next_request = follow(request, first)
            final = await session.next_action(next_request)
            assert isinstance(final, TextResponse) and final.text == "done"
            with pytest.raises(ContinuationUnsupportedError):
                await session.next_action(next_request)

    asyncio.run(scenario())
    first, second = (c.kwargs for c in create.await_args_list)
    assert first["store"] and second["store"] and second["max_output_tokens"] == 1024
    assert second["previous_response_id"] == "resp_one"
    assert [(i["type"], i["call_id"], json.loads(i["output"])) for i in second["input"]] == [
        ("function_call_output", c, json.loads(output())) for c in ("call_a", "call_b")
    ]


def test_openai_read_session_returns_a_patch_proposal_without_replaying_it():
    context, request, create = setup_session(
        sdk_response(), proposal_response(previous="resp_one"), proposals=True
    )

    async def scenario():
        with context as session:
            first = await session.next_action(request)
            final = await session.next_action(follow(request, first))
            assert isinstance(final, ToolCallResponse)
            assert final.tool_calls[0].name == "propose_patch"
            assert final.continuation is None
            with pytest.raises(ContinuationUnsupportedError):
                await session.next_action(follow(request, first))

    asyncio.run(scenario())
    assert [tool["name"] for tool in create.await_args_list[0].kwargs["tools"]] == [
        "repo_read_text",
        "propose_patch",
    ]
    assert create.await_args_list[1].kwargs["previous_response_id"] == "resp_one"
    assert create.await_args_list[1].kwargs["input"][0]["type"] == "function_call_output"
    assert create.await_count == 2


def test_openai_read_session_rejects_unapproved_tool_schemas_before_request():
    context, request, create = setup_session(sdk_response())
    altered = replace(request, tools=(*request.tools, request.tools[0]))

    async def scenario():
        with context as session, pytest.raises(ProviderPermanentError):
            await session.next_action(altered)

    asyncio.run(scenario())
    assert create.await_count == 0


@pytest.mark.parametrize("failure", ["parent", "id", "reasoning_status", "incomplete", "ambiguous"])
def test_failed_request_consumes_session(failure):
    response = sdk_response()
    if failure == "parent":
        response.previous_response_id = "resp_unrelated"
    if failure == "id":
        response.id = ""
    if failure == "reasoning_status":
        response.output[0].status = "in_progress"
    if failure == "incomplete":
        response.status = "incomplete"
    context, request, create = setup_session(TimeoutError() if failure == "ambiguous" else response)

    async def scenario():
        with context as session:
            expected = {
                "incomplete": ProviderIncompleteError,
                "ambiguous": ProviderTimeoutError,
            }.get(failure, ContinuationUnsupportedError)
            with pytest.raises(expected):
                await session.next_action(request)
            with pytest.raises(ContinuationUnsupportedError):
                await session.next_action(request)
            assert create.await_count == 1

    asyncio.run(scenario())
