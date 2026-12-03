"""No-storage provider contract for explicitly authorized live evaluation."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseUsage,
)
from openai.types.responses.response import IncompleteDetails

from repopilot.providers.adapters.openai import OpenAIModelProvider
from repopilot.providers.base import (
    ContinuationUnsupportedError,
    ModelIdentifier,
    ModelMessage,
    ModelRequest,
    ModelRole,
    ToolCallResponse,
)
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.proposals import create_patch_proposal_registry

MODEL = ModelIdentifier("openai", "gpt-test-model")
PATCH = "def target(a, b):\n    return a + b\n"
DIGEST = "a" * 64
pytestmark = pytest.mark.contract


def _proposal(
    content: str,
    *,
    usage: bool = True,
    call_id: str = "proposal-live-1",
    input_tokens: int = 12,
    output_tokens: int = 4,
) -> Response:
    import json

    return Response.model_construct(
        id="resp_live",
        model=MODEL.model_id,
        previous_response_id=None,
        status="completed",
        output=[
            ResponseFunctionToolCall(
                name="propose_patch",
                call_id=call_id,
                arguments=json.dumps(
                    {
                        "schema_version": 1,
                        "replacements": [
                            {
                                "path": "src/target.py",
                                "operation": "replace_text",
                                "expected_sha256": DIGEST,
                                "content": content,
                            }
                        ],
                    }
                ),
                type="function_call",
                status="completed",
            )
        ],
        usage=(
            ResponseUsage.model_construct(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                input_tokens_details=None,
                output_tokens_details=None,
            )
            if usage
            else None
        ),
    )


def _setup(
    *responses: Response,
    max_input_tokens: int = 10_000,
    max_output_tokens: int = 500,
    max_requests: int = 4,
):
    client = MagicMock()
    create = AsyncMock(side_effect=responses)
    client.with_options.return_value.responses.create = create
    provider = OpenAIModelProvider(client=client)
    run_id, workspace = uuid4(), object()
    context = provider.live_evaluation_session(
        run_id=run_id,
        model=MODEL,
        workspace_binding=workspace,
        approved_path="src/target.py",
        approved_sha256=DIGEST,
        max_requests=max_requests,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
    )
    schemas = tuple(create_readonly_tool_registry().export_schemas()) + tuple(
        create_patch_proposal_registry().export_schemas()
    )
    request = ModelRequest(
        MODEL,
        (ModelMessage(ModelRole.SYSTEM, "rules"), ModelMessage(ModelRole.USER, "task")),
        schemas,
        run_id=run_id,
        workspace_binding=workspace,
    )
    return context, request, create, workspace, run_id


def test_live_evaluation_proposals_use_no_storage_and_keep_scope() -> None:
    context, request, create, workspace, run_id = _setup(_proposal(PATCH))

    async def scenario() -> None:
        with context as session:
            session.validate_scope(request)
            result = await session.next_action(request)
            assert isinstance(result, ToolCallResponse)
            assert result.tool_calls[0].arguments["replacements"][0]["content"] == PATCH
            repair = ModelRequest(
                MODEL,
                (
                    ModelMessage(ModelRole.SYSTEM, "repair"),
                    ModelMessage(ModelRole.USER, "bounded public failure"),
                ),
                tuple(create_patch_proposal_registry().export_schemas()),
                run_id=run_id,
                workspace_binding=workspace,
            )
            session.validate_scope(repair)

    asyncio.run(scenario())
    args = create.await_args.kwargs
    assert args["store"] is False
    assert args["previous_response_id"] != "resp_live"
    assert args["max_output_tokens"] == 500
    assert [tool["name"] for tool in args["tools"]] == [
        "repo_read_text",
        "propose_patch",
    ]
    assert create.await_count == 1


def test_live_evaluation_repair_is_a_fresh_bound_no_storage_request() -> None:
    context, request, create, workspace, run_id = _setup(
        _proposal(PATCH), _proposal(PATCH, call_id="proposal-live-2")
    )

    async def scenario() -> None:
        with context as session:
            first = await session.next_action(request)
            assert isinstance(first, ToolCallResponse)
            repair = ModelRequest(
                MODEL,
                (
                    ModelMessage(ModelRole.SYSTEM, "repair"),
                    ModelMessage(ModelRole.USER, "bounded public failure"),
                ),
                tuple(create_patch_proposal_registry().export_schemas()),
                run_id=run_id,
                workspace_binding=workspace,
            )
            second = await session.next_action(repair)
            assert isinstance(second, ToolCallResponse)
            assert second.tool_calls[0].id != first.tool_calls[0].id

    asyncio.run(scenario())
    assert create.await_count == 2
    assert all(call.kwargs["store"] is False for call in create.await_args_list)
    assert [call.kwargs["max_output_tokens"] for call in create.await_args_list] == [500, 496]
    assert [tool["name"] for tool in create.await_args_list[1].kwargs["tools"]] == ["propose_patch"]


def test_live_read_continuation_sends_correlated_full_history_without_server_state() -> None:
    first_response = Response.model_construct(
        id="resp_read",
        model=MODEL.model_id,
        previous_response_id=None,
        status="completed",
        output=[
            ResponseFunctionToolCall(
                name="repo_read_text",
                call_id="read-call-1",
                arguments='{"path":"src/target.py","max_bytes":8192,"max_lines":100}',
                type="function_call",
                status="completed",
            )
        ],
        usage=ResponseUsage.model_construct(
            input_tokens=12,
            output_tokens=4,
            total_tokens=16,
            input_tokens_details=None,
            output_tokens_details=None,
        ),
    )
    context, request, create, workspace, run_id = _setup(
        first_response, _proposal(PATCH, call_id="proposal-after-read")
    )

    async def scenario() -> None:
        with context as session:
            read = await session.next_action(request)
            assert isinstance(read, ToolCallResponse)
            continuation = ModelRequest(
                MODEL,
                (
                    *request.messages,
                    ModelMessage(ModelRole.ASSISTANT, "", read.tool_calls),
                    ModelMessage(
                        ModelRole.TOOL,
                        "approved source bytes",
                        tool_call_id=read.tool_calls[0].id,
                    ),
                ),
                request.tools,
                run_id=run_id,
                workspace_binding=workspace,
                continuation=read.continuation,
            )
            session.validate_scope(continuation)
            proposal = await session.next_action(continuation)
            assert isinstance(proposal, ToolCallResponse)

    asyncio.run(scenario())
    assert create.await_count == 2
    second = create.await_args_list[1].kwargs
    assert second["store"] is False
    assert second["input"][0]["role"] == "system"
    assert second["input"][1]["role"] == "user"
    assert second["input"][2]["type"] == "function_call"
    assert second["input"][3]["type"] == "function_call_output"
    assert second["input"][3]["call_id"] == "read-call-1"


def test_missing_usage_allows_no_followup_request_and_wrong_binding_is_rejected() -> None:
    context, request, create, workspace, run_id = _setup(_proposal(PATCH, usage=False))

    async def scenario() -> None:
        with context as session:
            bad = ModelRequest(
                MODEL,
                request.messages,
                request.tools,
                run_id=run_id,
                workspace_binding=object(),
            )
            with pytest.raises(ContinuationUnsupportedError):
                await session.next_action(bad)
            response = await session.next_action(request)
            assert isinstance(response, ToolCallResponse)
            repair = ModelRequest(
                MODEL,
                (
                    ModelMessage(ModelRole.SYSTEM, "repair"),
                    ModelMessage(ModelRole.USER, "feedback"),
                ),
                tuple(create_patch_proposal_registry().export_schemas()),
                run_id=run_id,
                workspace_binding=workspace,
            )
            with pytest.raises(ContinuationUnsupportedError):
                await session.next_action(repair)

    asyncio.run(scenario())
    assert create.await_count == 1


def _text_response(*, status: str = "completed", usage: bool = True) -> Response:
    return Response.model_construct(
        id="resp_text",
        model=MODEL.model_id,
        previous_response_id=None,
        status=status,
        incomplete_details=(
            IncompleteDetails.model_construct(reason="max_output_tokens", message=None)
            if status == "incomplete"
            else None
        ),
        output=[
            ResponseOutputMessage(
                id="msg_text",
                type="message",
                status="completed",
                role="assistant",
                content=[
                    ResponseOutputText(
                        annotations=[], text="I will inspect this.", type="output_text"
                    )
                ],
            )
        ],
        usage=(
            ResponseUsage.model_construct(
                input_tokens=19,
                output_tokens=480,
                total_tokens=499,
                input_tokens_details=None,
                output_tokens_details=None,
            )
            if usage
            else None
        ),
    )


def test_live_text_response_is_classified_and_usage_retained_without_retry() -> None:
    context, request, create, *_ = _setup(_text_response())

    async def scenario() -> None:
        from repopilot.providers.base import TextResponse

        with context as session:
            result = await session.next_action(request)
            assert isinstance(result, TextResponse)
            assert result.text == "I will inspect this."
            assert result.usage is not None
            assert result.usage.input_tokens == 19
            assert result.usage.output_tokens == 480

    asyncio.run(scenario())
    assert create.await_count == 1
    assert create.await_args.kwargs["tool_choice"] == "required"
    assert create.await_args.kwargs["parallel_tool_calls"] is False


def test_live_incomplete_response_preserves_usage_and_reason_without_retry() -> None:
    from repopilot.providers.base import ProviderIncompleteError

    context, request, create, *_ = _setup(_text_response(status="incomplete"))

    async def scenario() -> None:
        with context as session:
            with pytest.raises(ProviderIncompleteError) as raised:
                await session.next_action(request)
            assert raised.value.usage is not None
            assert raised.value.usage.input_tokens == 19
            assert raised.value.usage.output_tokens == 480
            assert raised.value.failure_code == "incomplete_response"

    asyncio.run(scenario())
    assert create.await_count == 1


def test_invalid_tool_response_preserves_trustworthy_usage_without_retry() -> None:
    bad = Response.model_construct(
        id="resp_bad_tool",
        model=MODEL.model_id,
        previous_response_id=None,
        status="completed",
        output=[
            ResponseFunctionToolCall(
                name="unknown_tool",
                call_id="bad-tool-1",
                arguments="{}",
                type="function_call",
                status="completed",
            )
        ],
        usage=ResponseUsage.model_construct(
            input_tokens=13,
            output_tokens=8,
            total_tokens=21,
            input_tokens_details=None,
            output_tokens_details=None,
        ),
    )
    context, request, create, *_ = _setup(bad)

    async def scenario() -> None:
        from repopilot.providers.base import InvalidProviderResponseError

        with context as session:
            with pytest.raises(InvalidProviderResponseError) as raised:
                await session.next_action(request)
            assert raised.value.usage is not None
            assert raised.value.usage.input_tokens == 13
            assert raised.value.usage.output_tokens == 8

    asyncio.run(scenario())
    assert create.await_count == 1


def test_provider_failure_without_response_has_no_usage_and_no_retry() -> None:
    context, request, create, *_ = _setup()
    create.side_effect = RuntimeError("injected transport failure")

    async def scenario() -> None:
        with context as session, pytest.raises(RuntimeError):
            await session.next_action(request)

    asyncio.run(scenario())
    assert create.await_count == 1


def test_live_scope_rejection_preserves_usage_without_retry() -> None:
    denied = Response.model_construct(
        id="resp_denied_read",
        model=MODEL.model_id,
        previous_response_id=None,
        status="completed",
        output=[
            ResponseFunctionToolCall(
                name="repo_read_text",
                call_id="read-denied-1",
                arguments='{"path":"src/other.py","max_bytes":128,"max_lines":10}',
                type="function_call",
                status="completed",
            )
        ],
        usage=ResponseUsage.model_construct(
            input_tokens=10,
            output_tokens=6,
            total_tokens=16,
            input_tokens_details=None,
            output_tokens_details=None,
        ),
    )
    context, request, create, *_ = _setup(denied)

    async def scenario() -> None:
        with context as session:
            with pytest.raises(ContinuationUnsupportedError) as raised:
                await session.next_action(request)
            assert raised.value.failure_code == "tool_scope_rejected"
            assert raised.value.usage is not None
            assert raised.value.usage.input_tokens == 10
            assert raised.value.usage.output_tokens == 6

    asyncio.run(scenario())
    assert create.await_count == 1


def test_repair_request_receives_only_remaining_cumulative_output_tokens() -> None:
    context, request, create, workspace, run_id = _setup(
        _proposal(PATCH, output_tokens=450),
        _proposal(PATCH, call_id="proposal-with-remaining-budget", output_tokens=50),
    )

    async def scenario() -> None:
        with context as session:
            first = await session.next_action(request)
            assert isinstance(first, ToolCallResponse)
            repair = ModelRequest(
                MODEL,
                (
                    ModelMessage(ModelRole.SYSTEM, "repair"),
                    ModelMessage(ModelRole.USER, "bounded public failure"),
                ),
                tuple(create_patch_proposal_registry().export_schemas()),
                run_id=run_id,
                workspace_binding=workspace,
            )
            second = await session.next_action(repair)
            assert isinstance(second, ToolCallResponse)

    asyncio.run(scenario())
    assert [call.kwargs["max_output_tokens"] for call in create.await_args_list] == [500, 50]


def test_output_usage_counts_reasoning_tokens_with_visible_output() -> None:
    response = _proposal(PATCH)
    response.usage = ResponseUsage.model_construct(
        input_tokens=12,
        output_tokens=250,
        total_tokens=262,
        input_tokens_details=None,
        output_tokens_details={"reasoning_tokens": 210},
    )
    context, request, create, *_ = _setup(response)

    async def scenario() -> None:
        with context as session:
            result = await session.next_action(request)
            assert isinstance(result, ToolCallResponse)
            assert result.usage is not None
            assert result.usage.output_tokens == 250

    asyncio.run(scenario())
    assert create.await_count == 1


def test_api_minimum_output_budget_is_enforced_before_session_creation() -> None:
    client = MagicMock()
    provider = OpenAIModelProvider(client=client)
    with (
        pytest.raises(ValueError),
        provider.live_evaluation_session(
            run_id=uuid4(),
            model=MODEL,
            workspace_binding=object(),
            approved_path="src/target.py",
            approved_sha256=DIGEST,
            max_requests=4,
            max_input_tokens=1000,
            max_output_tokens=15,
        ),
    ):
        pass


def test_known_cumulative_input_usage_limits_next_request_before_provider_io() -> None:
    context, request, create, workspace, run_id = _setup(
        _proposal(PATCH, input_tokens=19_800),
        _proposal(PATCH, call_id="proposal-over-input-budget"),
        max_input_tokens=20_000,
    )

    async def scenario() -> None:
        with context as session:
            first = await session.next_action(request)
            assert isinstance(first, ToolCallResponse)
            repair = ModelRequest(
                MODEL,
                (
                    ModelMessage(ModelRole.SYSTEM, "repair"),
                    ModelMessage(ModelRole.USER, "bounded public failure"),
                ),
                tuple(create_patch_proposal_registry().export_schemas()),
                run_id=run_id,
                workspace_binding=workspace,
            )
            with pytest.raises(ContinuationUnsupportedError) as raised:
                await session.next_action(repair)
            assert raised.value.failure_code == "input_token_budget_exceeded"

    asyncio.run(scenario())
    assert create.await_count == 1


def test_request_limit_cannot_be_exceeded_within_the_session() -> None:
    context, request, create, workspace, run_id = _setup(_proposal(PATCH), max_requests=1)

    async def scenario() -> None:
        with context as session:
            first = await session.next_action(request)
            assert isinstance(first, ToolCallResponse)
            repair = ModelRequest(
                MODEL,
                (
                    ModelMessage(ModelRole.SYSTEM, "repair"),
                    ModelMessage(ModelRole.USER, "bounded public failure"),
                ),
                tuple(create_patch_proposal_registry().export_schemas()),
                run_id=run_id,
                workspace_binding=workspace,
            )
            with pytest.raises(ContinuationUnsupportedError):
                await session.next_action(repair)

    asyncio.run(scenario())
    assert create.await_count == 1


def test_duplicate_tool_call_id_across_turns_is_rejected() -> None:
    context, request, create, workspace, run_id = _setup(
        _proposal(PATCH, call_id="reused-call-id"),
        _proposal(PATCH, call_id="reused-call-id"),
    )

    async def scenario() -> None:
        with context as session:
            first = await session.next_action(request)
            assert isinstance(first, ToolCallResponse)
            repair = ModelRequest(
                MODEL,
                (
                    ModelMessage(ModelRole.SYSTEM, "repair"),
                    ModelMessage(ModelRole.USER, "bounded public failure"),
                ),
                tuple(create_patch_proposal_registry().export_schemas()),
                run_id=run_id,
                workspace_binding=workspace,
            )
            with pytest.raises(ContinuationUnsupportedError):
                await session.next_action(repair)

    asyncio.run(scenario())
    assert create.await_count == 2
