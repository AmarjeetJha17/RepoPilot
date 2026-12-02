"""Injected SDK contract tests for no-storage Gemini evaluation sessions."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from google import genai
from google.genai import types

from repopilot.providers.adapters.gemini import GeminiModelProvider
from repopilot.providers.base import (
    ContinuationUnsupportedError,
    InvalidProviderResponseError,
    ModelIdentifier,
    ModelMessage,
    ModelRequest,
    ModelRole,
    ProviderIncompleteError,
    ProviderPermanentError,
    ToolCallResponse,
)
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.proposals import create_patch_proposal_registry

MODEL = ModelIdentifier("gemini", "gemini-3.5-flash-lite")
DIGEST = "a" * 64
PATCH = "def target(a, b):\n    return a + b\n"
pytestmark = pytest.mark.contract


def _response(
    *,
    call_name: str = "propose_patch",
    call_args: dict[str, object] | None = None,
    call_id: str = "call-one",
    provider_function_id: str | None = None,
    signature: bytes | None = b"opaque-signature",
    prompt: int | None = 12,
    candidates: int | None = 4,
    thoughts: int | None = 3,
    finish_reason: str = "STOP",
) -> types.GenerateContentResponse:
    arguments = call_args or {
        "schema_version": 1,
        "replacements": [
            {
                "path": "src/target.py",
                "operation": "replace_text",
                "expected_sha256": DIGEST,
                "content": PATCH,
            }
        ],
    }
    return types.GenerateContentResponse(
        model_version="gemini-3.5-flash-lite",
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id=provider_function_id,
                                name=call_name,
                                args=arguments,
                            ),
                            thought_signature=signature,
                        )
                    ],
                ),
                finish_reason=finish_reason,
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt,
            candidates_token_count=candidates,
            thoughts_token_count=thoughts,
            tool_use_prompt_token_count=0,
            total_token_count=(
                None
                if prompt is None or candidates is None or thoughts is None
                else prompt + candidates + thoughts
            ),
        ),
    )


def _setup(*responses: types.GenerateContentResponse, max_input_tokens: int = 10_000):
    client = MagicMock()
    send = AsyncMock(side_effect=responses)
    client.aio.models.generate_content = send
    provider = GeminiModelProvider(client=client)
    run_id, workspace = uuid4(), object()
    session = provider.live_evaluation_session(
        run_id=run_id,
        model=MODEL,
        workspace_binding=workspace,
        approved_path="src/target.py",
        approved_sha256=DIGEST,
        max_requests=4,
        max_input_tokens=max_input_tokens,
        max_output_tokens=500,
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
    return provider, session, request, send, workspace, run_id


def test_gemini_request_disables_automatic_execution_and_retries() -> None:
    provider, session_context, request, send, _, _ = _setup(_response())

    async def scenario() -> None:
        with session_context as session:
            result = await session.next_action(request)
            assert isinstance(result, ToolCallResponse)
            assert result.tool_calls[0].name == "propose_patch"
        await provider.close()

    asyncio.run(scenario())
    kwargs = send.await_args.kwargs
    config = kwargs["config"]
    assert config.automatic_function_calling.disable is True
    assert config.http_options.retry_options.attempts == 1
    assert [item.name for item in config.tools[0].function_declarations] == [
        "repo_read_text",
        "propose_patch",
    ]
    assert config.max_output_tokens == 500


def test_gemini_records_reported_model_identity() -> None:
    provider, session_context, request, _, _, _ = _setup(_response())

    async def scenario() -> None:
        with session_context as session:
            await session.next_action(request)
            assert session.resolved_model_id == "gemini-3.5-flash-lite"
        await provider.close()

    asyncio.run(scenario())


def test_gemini_rejects_a_resolved_model_identity_mismatch() -> None:
    response = _response()
    response.model_version = "gemini-2.5-flash"
    provider, session_context, request, send, _, _ = _setup(response)

    async def scenario() -> None:
        with session_context as session, pytest.raises(InvalidProviderResponseError):
            await session.next_action(request)
            assert session.resolved_model_id is None
        await provider.close()

    asyncio.run(scenario())
    assert send.await_count == 1


def test_gemini_rejects_deprecated_model_instead_of_mapping_it() -> None:
    provider = GeminiModelProvider(client=MagicMock())

    with (
        pytest.raises(ValueError, match="Invalid live evaluation scope"),
        provider.live_evaluation_session(
            run_id=uuid4(),
            model=ModelIdentifier("gemini", "gemini-2.5-flash"),
            workspace_binding=object(),
            approved_path="src/target.py",
            approved_sha256=DIGEST,
            max_requests=2,
            max_input_tokens=1_000,
            max_output_tokens=100,
        ),
    ):
        pass


def test_gemini_read_continuation_preserves_thought_signature_and_counts_thoughts_once() -> None:
    read = _response(
        call_name="repo_read_text",
        call_args={"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
        call_id="read-one",
        provider_function_id="provider-read-one",
        signature=b"must-round-trip-opaque",
    )
    repair = _response(call_id="proposal-after-read", thoughts=0)
    provider, session_context, request, send, workspace, run_id = _setup(read, repair)

    async def scenario() -> None:
        with session_context as session:
            first = await session.next_action(request)
            assert isinstance(first, ToolCallResponse)
            assert first.usage is not None
            assert first.usage.output_tokens == 7
            followup = ModelRequest(
                MODEL,
                (
                    *request.messages,
                    ModelMessage(ModelRole.ASSISTANT, "", first.tool_calls),
                    ModelMessage(
                        ModelRole.TOOL,
                        "approved source bytes",
                        tool_call_id=first.tool_calls[0].id,
                    ),
                ),
                request.tools,
                run_id=run_id,
                workspace_binding=workspace,
                continuation=first.continuation,
            )
            await session.next_action(followup)
        await provider.close()

    asyncio.run(scenario())
    initial_config = send.await_args_list[0].kwargs["config"]
    assert '"src/target.py"' in initial_config.system_instruction
    declarations = initial_config.tools[0].function_declarations
    read_declaration = next(item for item in declarations if item.name == "repo_read_text")
    proposal_declaration = next(item for item in declarations if item.name == "propose_patch")
    assert "src/target.py" in read_declaration.description
    assert "src/target.py" in proposal_declaration.description
    read_path = read_declaration.parameters_json_schema["properties"]["path"]
    assert "src/target.py" in read_path["description"]
    proposal_path = proposal_declaration.parameters_json_schema["properties"]["replacements"][
        "items"
    ]["properties"]["path"]
    assert "src/target.py" in proposal_path["description"]
    kwargs = send.await_args_list[1].kwargs
    sent_contents = kwargs["contents"]
    assert sent_contents[1] == read.candidates[0].content
    assert sent_contents[2].parts[0].function_response.response == {
        "output": "approved source bytes"
    }
    assert sent_contents[2].parts[0].function_response.id == "provider-read-one"
    assert sent_contents[2].parts[0].function_response.name == "repo_read_text"
    assert [
        item.name
        for item in send.await_args_list[1].kwargs["config"].tools[0].function_declarations
    ] == ["repo_read_text", "propose_patch"]
    assert send.await_count == 2


def test_gemini_signed_turn_is_forwarded_verbatim_without_fabricating_signature() -> None:
    read = _response(
        call_name="repo_read_text",
        call_args={"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
        provider_function_id="provider-read-signature-case",
        signature=b"opaque-signature-bytes",
    )
    provider, session_context, request, send, workspace, run_id = _setup(
        read, _response(thoughts=0)
    )

    async def scenario() -> None:
        with session_context as session:
            first = await session.next_action(request)
            followup = ModelRequest(
                MODEL,
                (
                    *request.messages,
                    ModelMessage(ModelRole.ASSISTANT, "", first.tool_calls),
                    ModelMessage(
                        ModelRole.TOOL,
                        "approved read result",
                        tool_call_id=first.tool_calls[0].id,
                    ),
                ),
                request.tools,
                run_id=run_id,
                workspace_binding=workspace,
                continuation=first.continuation,
            )
            await session.next_action(followup)
        await provider.close()

    asyncio.run(scenario())
    sent_turn = send.await_args_list[1].kwargs["contents"][1]
    assert sent_turn is read.candidates[0].content
    assert sent_turn.parts[0].thought_signature == b"opaque-signature-bytes"


def test_gemini_signature_on_another_original_part_is_preserved() -> None:
    read = _response(
        call_name="repo_read_text",
        call_args={"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
        signature=None,
    )
    read.candidates[0].content.parts.append(
        types.Part(thought=True, thought_signature=b"signature-on-following-part")
    )
    provider, session_context, request, send, workspace, run_id = _setup(
        read, _response(thoughts=0)
    )

    async def scenario() -> None:
        with session_context as session:
            first = await session.next_action(request)
            followup = ModelRequest(
                MODEL,
                (
                    *request.messages,
                    ModelMessage(ModelRole.ASSISTANT, "", first.tool_calls),
                    ModelMessage(
                        ModelRole.TOOL,
                        "approved read result",
                        tool_call_id=first.tool_calls[0].id,
                    ),
                ),
                request.tools,
                run_id=run_id,
                workspace_binding=workspace,
                continuation=first.continuation,
            )
            await session.next_action(followup)
        await provider.close()

    asyncio.run(scenario())
    sent_turn = send.await_args_list[1].kwargs["contents"][1]
    assert sent_turn is read.candidates[0].content
    assert sent_turn.parts[1].thought_signature == b"signature-on-following-part"


def test_gemini_rejects_read_turn_without_any_thought_signature() -> None:
    read = _response(
        call_name="repo_read_text",
        call_args={"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
        signature=None,
    )
    provider, session_context, request, send, _, _ = _setup(read)

    async def scenario() -> None:
        with session_context as session, pytest.raises(InvalidProviderResponseError) as raised:
            await session.next_action(request)
        assert raised.value.failure_code == "provider_protocol_failure"
        assert raised.value.usage is not None
        assert raised.value.usage.input_tokens == 12
        await provider.close()

    asyncio.run(scenario())
    assert send.await_count == 1


def test_gemini_rejects_reused_provider_function_id_before_another_continuation() -> None:
    read = _response(
        call_name="repo_read_text",
        call_args={"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
        provider_function_id="provider-id-reused",
    )
    repeated = _response(
        call_name="repo_read_text",
        call_args={"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
        provider_function_id="provider-id-reused",
    )
    provider, session_context, request, send, workspace, run_id = _setup(read, repeated)

    async def scenario() -> None:
        with session_context as session:
            first = await session.next_action(request)
            followup = ModelRequest(
                MODEL,
                (
                    *request.messages,
                    ModelMessage(ModelRole.ASSISTANT, "", first.tool_calls),
                    ModelMessage(
                        ModelRole.TOOL,
                        "approved read result",
                        tool_call_id=first.tool_calls[0].id,
                    ),
                ),
                request.tools,
                run_id=run_id,
                workspace_binding=workspace,
                continuation=first.continuation,
            )
            with pytest.raises(ContinuationUnsupportedError) as raised:
                await session.next_action(followup)
            assert raised.value.failure_code == "invalid_tool_continuation"
            assert raised.value.usage is not None
        await provider.close()

    asyncio.run(scenario())
    assert send.await_count == 2


def test_gemini_missing_candidates_and_incomplete_finish_keep_usage_classification() -> None:
    missing = types.GenerateContentResponse(
        model_version=MODEL.model_id,
        candidates=[],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=12,
            candidates_token_count=0,
            thoughts_token_count=0,
            tool_use_prompt_token_count=0,
            total_token_count=12,
        ),
    )
    provider, session_context, request, send, _, _ = _setup(missing)

    async def missing_candidate() -> None:
        with session_context as session, pytest.raises(InvalidProviderResponseError) as raised:
            await session.next_action(request)
        assert raised.value.failure_code == "provider_protocol_failure"
        assert raised.value.usage is not None
        assert raised.value.usage.input_tokens == 12
        await provider.close()

    asyncio.run(missing_candidate())
    assert send.await_count == 1

    incomplete = _response(finish_reason="MAX_TOKENS")
    provider, session_context, request, send, _, _ = _setup(incomplete)

    async def truncated() -> None:
        with session_context as session, pytest.raises(ProviderIncompleteError) as raised:
            await session.next_action(request)
        assert raised.value.usage is not None
        assert raised.value.usage.input_tokens == 12
        await provider.close()

    asyncio.run(truncated())
    assert send.await_count == 1


def test_gemini_second_request_http_rejection_reports_safe_stage_and_code() -> None:
    read = _response(
        call_name="repo_read_text",
        call_args={"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
        provider_function_id="provider-read-http-error",
        signature=b"provider-rejected-opaque-signature",
    )
    api_error = genai.errors.APIError(400, {"error": {"message": "opaque provider detail"}})
    provider, session_context, request, send, workspace, run_id = _setup(read, api_error)  # type: ignore[arg-type]

    async def scenario() -> None:
        with session_context as session:
            first = await session.next_action(request)
            followup = ModelRequest(
                MODEL,
                (
                    *request.messages,
                    ModelMessage(ModelRole.ASSISTANT, "", first.tool_calls),
                    ModelMessage(
                        ModelRole.TOOL,
                        "approved read result",
                        tool_call_id=first.tool_calls[0].id,
                    ),
                ),
                request.tools,
                run_id=run_id,
                workspace_binding=workspace,
                continuation=first.continuation,
            )
            with pytest.raises(ProviderPermanentError) as raised:
                await session.next_action(followup)
            assert raised.value.failure_code == "provider_request_rejected"
            assert raised.value.failure_stage == "read_continuation"
            assert raised.value.usage is None
        await provider.close()

    asyncio.run(scenario())
    assert send.await_count == 2


def test_gemini_rejects_multiple_calls_and_unknown_usage_stops_followup() -> None:
    multi = _response()
    multi.candidates[0].content.parts.append(
        types.Part(function_call=types.FunctionCall(name="propose_patch", args={}))
    )
    provider, session_context, request, send, workspace, run_id = _setup(multi)

    async def malformed() -> None:
        with session_context as session, pytest.raises(ContinuationUnsupportedError) as raised:
            await session.next_action(request)
            assert raised.value.failure_code == "provider_protocol_failure"
        await provider.close()

    asyncio.run(malformed())
    assert send.await_count == 1


@pytest.mark.parametrize(
    ("name", "arguments", "expected_code"),
    [
        ("not_a_tool", {"x": 1}, "unknown_function"),
        ("repo_search_literal", {"paths": ["src/target.py"], "query": "x"}, "disallowed_function"),
        ("repo_read_text", None, "malformed_arguments"),
        ("propose_patch", {}, "malformed_arguments"),
    ],
)
def test_gemini_rejection_codes_preserve_provider_usage(
    name: str, arguments: object, expected_code: str
) -> None:
    response = _response(call_name=name)
    response.candidates[0].content.parts[0].function_call = types.FunctionCall.model_construct(
        name=name,
        args=arguments,
    )
    provider, session_context, request, send, _, _ = _setup(response)

    async def scenario() -> None:
        with session_context as session, pytest.raises(ContinuationUnsupportedError) as raised:
            await session.next_action(request)
        assert raised.value.failure_code == expected_code
        assert raised.value.usage is not None
        assert raised.value.usage.input_tokens == 12
        assert raised.value.usage.output_tokens == 7
        await provider.close()

    asyncio.run(scenario())
    assert send.await_count == 1


def test_gemini_rejects_an_in_scope_tool_name_with_an_out_of_scope_path() -> None:
    response = _response(
        call_name="repo_read_text",
        call_args={"path": "src/other.py"},
    )
    provider, session_context, request, _, _, _ = _setup(response)

    async def scenario() -> None:
        with session_context as session, pytest.raises(ContinuationUnsupportedError) as raised:
            await session.next_action(request)
        assert raised.value.failure_code == "disallowed_source_path"
        assert raised.value.usage is not None
        assert raised.value.usage.input_tokens == 12
        assert raised.value.usage.output_tokens == 7
        await provider.close()

    asyncio.run(scenario())

    unknown = _response(prompt=None, candidates=None, thoughts=None)
    provider, session_context, request, send, workspace, run_id = _setup(unknown)

    async def unknown_usage() -> None:
        with session_context as session:
            first = await session.next_action(request)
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
            assert isinstance(first, ToolCallResponse)
        await provider.close()

    asyncio.run(unknown_usage())
    assert send.await_count == 1


def test_gemini_repair_turn_exposes_only_patch_proposal() -> None:
    provider, session_context, request, send, workspace, run_id = _setup(
        _response(call_id="initial-proposal"), _response(call_id="repair-proposal")
    )

    async def scenario() -> None:
        with session_context as session:
            await session.next_action(request)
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
            result = await session.next_action(repair)
            assert isinstance(result, ToolCallResponse)
        await provider.close()

    asyncio.run(scenario())
    declarations = send.await_args_list[1].kwargs["config"].tools[0].function_declarations
    assert [item.name for item in declarations] == ["propose_patch"]
    assert send.await_count == 2


def test_gemini_rejects_invalid_local_tool_continuation() -> None:
    read = _response(
        call_name="repo_read_text",
        call_args={"path": "src/target.py"},
        call_id="read-once",
    )
    provider, session_context, request, send, workspace, run_id = _setup(read)

    async def scenario() -> None:
        with session_context as session:
            first = await session.next_action(request)
            continuation = ModelRequest(
                MODEL,
                (
                    *request.messages,
                    ModelMessage(ModelRole.ASSISTANT, "", first.tool_calls),
                    ModelMessage(
                        ModelRole.TOOL,
                        "approved source bytes",
                        tool_call_id=first.tool_calls[0].id,
                    ),
                ),
                request.tools,
                run_id=run_id,
                workspace_binding=workspace,
                continuation=object(),
            )
            with pytest.raises(ContinuationUnsupportedError) as raised:
                await session.next_action(continuation)
            assert raised.value.failure_code == "invalid_tool_continuation"
            assert raised.value.failure_stage == "read_continuation"
        await provider.close()

    asyncio.run(scenario())
    assert send.await_count == 1


def test_gemini_rejects_mismatched_tool_response_call_id_before_request() -> None:
    read = _response(
        call_name="repo_read_text",
        call_args={"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
        provider_function_id="provider-read-correlation",
    )
    provider, session_context, request, send, workspace, run_id = _setup(read, _response())

    async def scenario() -> None:
        with session_context as session:
            first = await session.next_action(request)
            mismatched = ModelRequest(
                MODEL,
                (
                    *request.messages,
                    ModelMessage(ModelRole.ASSISTANT, "", first.tool_calls),
                    ModelMessage(
                        ModelRole.TOOL,
                        "approved read result",
                        tool_call_id="different-call-id",
                    ),
                ),
                request.tools,
                run_id=run_id,
                workspace_binding=workspace,
                continuation=first.continuation,
            )
            with pytest.raises(ContinuationUnsupportedError) as raised:
                await session.next_action(mismatched)
            assert raised.value.failure_code == "invalid_tool_continuation"
            assert raised.value.failure_stage == "read_continuation"
        await provider.close()

    asyncio.run(scenario())
    assert send.await_count == 1


def test_gemini_input_byte_ceiling_blocks_request_before_provider_call() -> None:
    provider, session_context, request, send, _, _ = _setup(_response(), max_input_tokens=1)

    async def scenario() -> None:
        with session_context as session, pytest.raises(ContinuationUnsupportedError):
            session.validate_scope(request)
        await provider.close()

    asyncio.run(scenario())
    assert send.await_count == 0
