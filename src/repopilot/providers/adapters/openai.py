"""OpenAI Responses API adapter for the provider-neutral model contracts."""

import asyncio
import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import cast
from uuid import UUID

import openai
from openai import AsyncOpenAI
from openai.types.responses import FunctionToolParam, Response, ResponseInputParam
from openai.types.responses.response_reasoning_item import ResponseReasoningItem

from repopilot.agent.contracts import ToolCall
from repopilot.providers.base import (
    ContinuationUnsupportedError,
    FinishReason,
    InvalidProviderResponseError,
    ModelIdentifier,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelRole,
    ProviderAuthenticationError,
    ProviderIncompleteError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TextResponse,
    TokenUsage,
    ToolCallResponse,
)
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.proposals import create_patch_proposal_registry

_PROVIDER_ID = "openai"


class OpenAICredentialsMissingError(ProviderAuthenticationError):
    """Missing SDK credentials with safe, actionable setup guidance."""

    safe_message = "Set OPENAI_API_KEY before using the OpenAI model provider."


class OpenAIModelProvider:
    """Make bounded, non-streaming Responses API calls without executing proposed tools."""

    supports_conversation_continuation = False
    allows_repository_feedback = False

    def __init__(self, *, client: AsyncOpenAI | None = None) -> None:
        self._owns_client = client is None
        try:
            self._client = client if client is not None else AsyncOpenAI(max_retries=0)
        except openai.OpenAIError as error:
            raise OpenAICredentialsMissingError() from error

    async def close(self) -> None:
        """Close the SDK client only when this adapter created it."""
        if self._owns_client:
            await self._client.close()

    async def next_action(self, request: ModelRequest) -> ModelResponse:
        """Request one response, propagate cancellation, and expose only safe typed failures."""
        if request.model.provider_id != _PROVIDER_ID:
            raise ProviderPermanentError()
        if request.continuation is not None:
            raise ContinuationUnsupportedError()
        input_items = _translate_messages(request.messages)
        tools = _translate_tools(request.tools)
        response = await self._create(request, input_items, tools)
        return _normalize_response(response, {str(tool["name"]) for tool in tools})

    @contextmanager
    def stored_read_session(
        self,
        *,
        run_id: UUID,
        model: ModelIdentifier,
        workspace_binding: object,
        approved_path: str,
        approved_sha256: str,
    ) -> Iterator["StoredReadSession"]:
        """Open one foreground run after operator consent to storage and exact file disclosure."""
        session = StoredReadSession(
            self, run_id, model, workspace_binding, approved_path, approved_sha256
        )
        try:
            yield session
        finally:
            session.expire()

    @contextmanager
    def live_evaluation_session(
        self,
        *,
        run_id: UUID,
        model: ModelIdentifier,
        workspace_binding: object,
        approved_path: str,
        approved_sha256: str,
        max_requests: int,
        max_input_tokens: int,
        max_output_tokens: int,
    ) -> Iterator["LiveEvaluationSession"]:
        """Open a no-storage, run-bound session for one explicitly authorized evaluation."""
        session = LiveEvaluationSession(
            self,
            run_id,
            model,
            workspace_binding,
            approved_path,
            approved_sha256,
            max_requests,
            max_input_tokens,
            max_output_tokens,
        )
        try:
            yield session
        finally:
            session.expire()

    async def _create(
        self,
        request: ModelRequest,
        input_items: list[dict[str, object]],
        tools: list[dict[str, object]],
        *,
        stored: bool = False,
        previous: str | None = None,
        no_store: bool = False,
        max_output_tokens: int | None = None,
        require_tool: bool = False,
    ) -> Response:
        try:
            async with asyncio.timeout(request.timeout_seconds):
                return await self._client.with_options(max_retries=0).responses.create(
                    model=request.model.model_id,
                    input=cast(ResponseInputParam, input_items),
                    tools=cast(list[FunctionToolParam], tools),
                    timeout=request.timeout_seconds,
                    store=True if stored else False if no_store else openai.omit,
                    previous_response_id=previous if previous else openai.omit,
                    max_output_tokens=(
                        1024 if stored else max_output_tokens if max_output_tokens else openai.omit
                    ),
                    tool_choice="required" if require_tool else openai.omit,
                    parallel_tool_calls=False if require_tool else openai.omit,
                )
        except openai.AuthenticationError as error:
            raise ProviderAuthenticationError() from error
        except openai.RateLimitError as error:
            raise ProviderRateLimitError() from error
        except openai.APITimeoutError as error:
            raise ProviderTimeoutError() from error
        except openai.APIConnectionError as error:
            raise ProviderUnavailableError() from error
        except openai.APIResponseValidationError as error:
            raise InvalidProviderResponseError() from error
        except openai.APIStatusError as error:
            if error.status_code == 408:
                raise ProviderTimeoutError() from error
            if error.status_code >= 500:
                raise ProviderUnavailableError() from error
            raise ProviderPermanentError() from error
        except openai.APIError as error:
            raise ProviderPermanentError() from error
        except TimeoutError as error:
            raise ProviderTimeoutError() from error


class LiveEvaluationSession:
    """Stateless full-history session with exact run scope and cumulative request limits."""

    supports_conversation_continuation = True
    allows_repository_feedback = True

    def __init__(
        self,
        provider: OpenAIModelProvider,
        run_id: UUID,
        model: ModelIdentifier,
        workspace_binding: object,
        path: str,
        sha256: str,
        max_requests: int,
        max_input_tokens: int,
        max_output_tokens: int,
    ) -> None:
        if (
            workspace_binding is None
            or model.provider_id != _PROVIDER_ID
            or not re.fullmatch(r"[a-zA-Z0-9_./-]{1,240}", path)
            or ".." in path.split("/")
            or not re.fullmatch(r"[a-f0-9]{64}", sha256)
            or not 1 <= max_requests <= 4
            or not 1 <= max_input_tokens <= 32_000
            or not 16 <= max_output_tokens <= 8_000
        ):
            raise ValueError("Invalid live evaluation scope.")
        self._provider = provider
        self._run_id = run_id
        self._model = model
        self._workspace = workspace_binding
        self._path = path
        self._sha256 = sha256
        self._max_requests = max_requests
        self._max_input_tokens = max_input_tokens
        self._max_output_tokens = max_output_tokens
        self._requests = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._active = True
        self._expired = False
        self._token: object | None = None
        self._phase = "initial"
        self._history_size = 0
        self._expected: tuple[str, ...] = ()
        self._approved_calls = False
        self._seen_calls: set[str] = set()
        self._usage_unknown = False

    def expire(self) -> None:
        self._expired = True
        self._active = False
        self._token = None
        self._expected = ()
        self._seen_calls.clear()

    @property
    def real_provider_request(self) -> bool:
        """True only when backed by the adapter-owned SDK client, never an injected fake."""
        return self._provider._owns_client

    def validate_scope(self, request: ModelRequest) -> None:
        self._prepare_request(request, preflight=True)

    def _prepare_request(
        self, request: ModelRequest, *, preflight: bool
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        items = self._input(request, preflight=preflight)
        tools = (
            _stored_session_tools(request.tools)
            if self._phase in ("initial", "awaiting_tool")
            else _translate_tools(tuple(create_patch_proposal_registry().export_schemas()))
        )
        encoded = json.dumps(
            {"input": items, "tools": tools}, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        remaining_input_tokens = self._max_input_tokens - self._input_tokens
        if len(encoded) > remaining_input_tokens:
            raise ContinuationUnsupportedError(failure_code="input_token_budget_exceeded")
        return items, tools

    def _input(self, request: ModelRequest, *, preflight: bool = False) -> list[dict[str, object]]:
        if (
            not self._active
            or self._expired
            or self._usage_unknown
            or request.run_id != self._run_id
            or request.model != self._model
            or request.workspace_binding is not self._workspace
            or request.continuation is not self._token
            or self._requests >= self._max_requests
        ):
            raise ContinuationUnsupportedError()
        if self._max_output_tokens - self._output_tokens < 16:
            raise ContinuationUnsupportedError(failure_code="output_token_budget_exhausted")
        if self._phase in ("initial", "awaiting_tool"):
            _stored_session_tools(request.tools)
            if self._phase == "initial":
                if tuple(message.role for message in request.messages) != (
                    ModelRole.SYSTEM,
                    ModelRole.USER,
                ):
                    raise ContinuationUnsupportedError()
                return _translate_messages(request.messages)
            return self._outputs(request.messages, consume=not preflight)
        if self._phase == "repair":
            tools = _translate_tools(request.tools)
            proposal = _translate_tools(tuple(create_patch_proposal_registry().export_schemas()))
            if tools != proposal or tuple(message.role for message in request.messages) != (
                ModelRole.SYSTEM,
                ModelRole.USER,
            ):
                raise ContinuationUnsupportedError()
            return _translate_messages(request.messages)
        raise ContinuationUnsupportedError()

    async def next_action(self, request: ModelRequest) -> ModelResponse:
        items, tools = self._prepare_request(request, preflight=False)
        remaining_output_tokens = self._max_output_tokens - self._output_tokens
        self._active = False
        self._token = None
        self._requests += 1
        response = await self._provider._create(
            request,
            items,
            tools,
            no_store=True,
            max_output_tokens=remaining_output_tokens,
            require_tool=True,
        )
        if not isinstance(response, Response):
            raise InvalidProviderResponseError()
        try:
            usage = _normalize_usage(getattr(response, "usage", None))
        except InvalidProviderResponseError:
            usage = None
        if len(response.model_dump_json(warnings=False).encode("utf-8")) > 32_768:
            raise InvalidProviderResponseError(usage)
        if response.status == "incomplete" or response.incomplete_details is not None:
            raise ProviderIncompleteError(usage)
        try:
            result = _normalize_response(response, {str(tool["name"]) for tool in tools})
        except (InvalidProviderResponseError, ContinuationUnsupportedError) as error:
            error.usage = usage
            error.failure_code = (
                "tool_scope_rejected"
                if isinstance(error, ContinuationUnsupportedError)
                else "invalid_tool_call"
            )
            raise
        if result.model != self._model:
            raise InvalidProviderResponseError(result.usage)
        if result.usage is None:
            self._usage_unknown = True
        else:
            usage_input = result.usage.input_tokens
            usage_output = result.usage.output_tokens
            if usage_input is None or usage_output is None:
                self._usage_unknown = True
            else:
                self._input_tokens += usage_input
                self._output_tokens += usage_output
                if (
                    self._input_tokens > self._max_input_tokens
                    or self._output_tokens > self._max_output_tokens
                ):
                    raise ContinuationUnsupportedError(
                        usage=result.usage, failure_code="reported_token_limit_exceeded"
                    )
        if self._phase == "initial" or self._phase == "awaiting_tool":
            if isinstance(result, TextResponse):
                self._phase = "done"
                return result
            if isinstance(result, ToolCallResponse):
                if len(result.tool_calls) != 1:
                    raise ContinuationUnsupportedError(
                        usage=result.usage, failure_code="tool_scope_rejected"
                    )
                call = result.tool_calls[0]
                if call.id in self._seen_calls:
                    raise ContinuationUnsupportedError(
                        usage=result.usage, failure_code="tool_scope_rejected"
                    )
                self._seen_calls.add(call.id)
                if call.name == "propose_patch":
                    self._phase = "repair"
                    self._active = not self._usage_unknown and self._requests < self._max_requests
                    return result
                if call.name != "repo_read_text" or call.arguments.get("path") != self._path:
                    raise ContinuationUnsupportedError(
                        usage=result.usage, failure_code="tool_scope_rejected"
                    )
                if call.arguments.get("expected_sha256") not in (None, self._sha256):
                    raise ContinuationUnsupportedError(
                        usage=result.usage, failure_code="tool_scope_rejected"
                    )
                self._expected = (call.id,)
                self._approved_calls = True
                self._history_size = len(request.messages)
                self._phase = "awaiting_tool"
                self._token = object()
                self._active = not self._usage_unknown and self._requests < self._max_requests
                return replace(result, continuation=self._token)
            raise ContinuationUnsupportedError(
                usage=result.usage, failure_code="tool_scope_rejected"
            )
        if self._phase == "repair":
            if not isinstance(result, ToolCallResponse) or len(result.tool_calls) != 1:
                raise ContinuationUnsupportedError(
                    usage=result.usage, failure_code="tool_scope_rejected"
                )
            call = result.tool_calls[0]
            if call.name != "propose_patch" or call.id in self._seen_calls:
                raise ContinuationUnsupportedError(
                    usage=result.usage, failure_code="tool_scope_rejected"
                )
            self._seen_calls.add(call.id)
            self._phase = "done"
            self._active = False
            return result
        raise ContinuationUnsupportedError(usage=result.usage, failure_code="tool_scope_rejected")

    def _outputs(
        self, messages: tuple[ModelMessage, ...], *, consume: bool = True
    ) -> list[dict[str, object]]:
        delta = messages[self._history_size :]
        if (
            not self._approved_calls
            or len(delta) != 2
            or delta[0].role is not ModelRole.ASSISTANT
            or tuple(call.id for call in delta[0].tool_calls) != self._expected
            or delta[1].role is not ModelRole.TOOL
            or delta[1].tool_call_id != self._expected[0]
        ):
            raise ContinuationUnsupportedError()
        if consume:
            self._approved_calls = False
            self._token = None
        return _translate_messages(messages)


class StoredReadSession:
    """Single-run disclosure grant. A failed or cancelled send consumes its local reference."""

    supports_conversation_continuation = True
    allows_repository_feedback = True

    def __init__(
        self,
        provider: OpenAIModelProvider,
        run_id: UUID,
        model: ModelIdentifier,
        workspace_binding: object,
        path: str,
        sha256: str,
    ) -> None:
        if (
            workspace_binding is None
            or model.provider_id != _PROVIDER_ID
            or not re.fullmatch(r"[a-zA-Z0-9_-]+\.py", path)
            or not re.fullmatch(r"[a-f0-9]{64}", sha256)
        ):
            raise ValueError("Invalid stored read scope.")
        self._provider = provider
        self._run_id = run_id
        self._model = model
        self._workspace = workspace_binding
        self._path = path
        self._sha256 = sha256
        self._active = True
        self._token: object | None = None
        self._previous: str | None = None
        self._expected: tuple[str, ...] = ()
        self._approved_calls = False
        self._seen: set[str] = set()
        self._responses: set[str] = set()
        self._requests = self._bytes = self._history_size = 0
        self._expired = False

    def expire(self) -> None:
        self._expired = True
        self._previous = self._token = None
        self._responses.clear()

    def validate_scope(self, request: ModelRequest) -> None:
        """Check run binding and actual disclosures before reserving a model request."""
        self._input(request)

    def _input(self, request: ModelRequest) -> list[dict[str, object]]:
        if (
            not self._active
            or self._expired
            or request.run_id != self._run_id
            or request.model != self._model
            or request.workspace_binding is not self._workspace
            or request.continuation is not self._token
            or self._requests >= 3
        ):
            raise ContinuationUnsupportedError()
        if self._previous is None:
            if tuple(m.role for m in request.messages) != (ModelRole.SYSTEM, ModelRole.USER):
                raise ContinuationUnsupportedError()
            return _translate_messages(request.messages)
        return self._outputs(request.messages[self._history_size :])

    async def next_action(self, request: ModelRequest) -> ModelResponse:
        items = self._input(request)
        self._active = False
        previous = self._previous
        self._token = self._previous = None
        tools = _stored_session_tools(request.tools)
        if previous is not None:
            self._bytes += sum(len(str(item["output"]).encode()) for item in items)
        self._requests += 1
        response = await self._provider._create(
            request, items, tools, stored=True, previous=previous
        )
        if (
            self._expired
            or not isinstance(response, Response)
            or response.model != self._model.model_id
            or response.previous_response_id != previous
            or not isinstance(response.id, str)
            or not re.fullmatch(r"resp_[A-Za-z0-9_-]{1,200}", response.id)
            or response.id in self._responses
        ):
            raise ContinuationUnsupportedError()
        if response.status == "incomplete":
            raise ProviderIncompleteError(_normalize_usage(response.usage))
        if len(response.model_dump_json(warnings=False).encode()) > 32768:
            raise ContinuationUnsupportedError()
        result = _normalize_response(response, {str(tool["name"]) for tool in tools}, stored=True)
        if isinstance(result, ToolCallResponse):
            if any(call.name == "propose_patch" for call in result.tool_calls):
                if len(result.tool_calls) != 1:
                    raise ContinuationUnsupportedError()
                self._responses.add(response.id)
                return result
            self._expected = tuple(c.id for c in result.tool_calls)
            self._approved_calls = all(
                c.arguments.get("path") == self._path for c in result.tool_calls
            )
            if self._seen.intersection(self._expected):
                raise ContinuationUnsupportedError()
            self._seen.update(self._expected)
            self._responses.add(response.id)
            self._previous, self._token = response.id, object()
            self._history_size = len(request.messages)
            self._active = True
            return replace(result, continuation=self._token)
        return result

    def _outputs(self, delta: tuple[ModelMessage, ...]) -> list[dict[str, object]]:
        if (
            not self._approved_calls
            or len(delta) != 1 + len(self._expected)
            or delta[0].role is not ModelRole.ASSISTANT
            or tuple(c.id for c in delta[0].tool_calls) != self._expected
        ):
            raise ContinuationUnsupportedError()
        items: list[dict[str, object]] = []
        total = self._bytes
        for call, msg in zip(delta[0].tool_calls, delta[1:], strict=True):
            if (
                msg.role is not ModelRole.TOOL
                or msg.tool_call_id != call.id
                or msg.tool_calls
                or call.name != "repo_read_text"
                or call.arguments.get("path") != self._path
            ):
                raise ContinuationUnsupportedError()
            total += len(msg.content.encode())
            if total > 4096:
                raise ContinuationUnsupportedError()
            try:
                envelope = json.loads(msg.content, object_pairs_hook=_unique_json_object)
            except (ValueError, RecursionError):
                raise ContinuationUnsupportedError() from None
            payload = envelope.get("payload") if isinstance(envelope, dict) else None
            content = payload.get("text") if isinstance(payload, dict) else None
            if (
                not isinstance(content, str)
                or hashlib.sha256(content.encode()).hexdigest() != self._sha256
            ):
                raise ContinuationUnsupportedError()
            lines = len(content.splitlines())
            expected = {
                "status": "success",
                "executed": True,
                "truncated": False,
                "reason_code": None,
                "trust": "untrusted_repository_data",
                "payload": {
                    "text": content,
                    "path": self._path,
                    "sha256": self._sha256,
                    "baseline_matches": True,
                    "truncated": False,
                    "start_line": 1,
                    "end_line_exclusive": lines + 1,
                    "total_lines": lines,
                },
            }
            # Canonicalize to exclude extra fields, duplicate keys and arbitrary whitespace.
            encoded = json.dumps(
                envelope, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            )
            if encoded != json.dumps(
                expected, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            ):
                raise ContinuationUnsupportedError()
            items.append({"type": "function_call_output", "call_id": call.id, "output": encoded})
        return items


def _translate_messages(messages: tuple[ModelMessage, ...]) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    seen_calls: set[str] = set()
    seen_results: set[str] = set()
    for message in messages:
        if message.role is ModelRole.TOOL:
            call_id = message.tool_call_id
            if (
                not isinstance(call_id, str)
                or not call_id.strip()
                or call_id not in seen_calls
                or call_id in seen_results
            ):
                raise ProviderPermanentError()
            if message.tool_calls:
                raise ProviderPermanentError()
            seen_results.add(call_id)
            items.append(
                {"type": "function_call_output", "call_id": call_id, "output": message.content}
            )
            continue
        if message.tool_call_id is not None:
            raise ProviderPermanentError()
        if message.role is not ModelRole.ASSISTANT and message.tool_calls:
            raise ProviderPermanentError()
        if message.role is ModelRole.ASSISTANT and message.tool_calls and message.content:
            raise ProviderPermanentError()
        if message.role is not ModelRole.ASSISTANT or message.content:
            items.append(
                {"type": "message", "role": message.role.value, "content": message.content}
            )
        for call in message.tool_calls:
            if (
                not isinstance(call.id, str)
                or not call.id.strip()
                or not isinstance(call.name, str)
                or not call.name.strip()
                or not isinstance(call.arguments, Mapping)
                or call.id in seen_calls
            ):
                raise ProviderPermanentError()
            try:
                arguments = json.dumps(
                    dict(call.arguments),
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                )
            except (TypeError, ValueError) as error:
                raise ProviderPermanentError() from error
            seen_calls.add(call.id)
            items.append(
                {
                    "type": "function_call",
                    "call_id": call.id,
                    "name": call.name,
                    "arguments": arguments,
                }
            )
    if not items:
        raise ProviderPermanentError()
    return items


def _translate_tools(tools: tuple[Mapping[str, object], ...]) -> list[dict[str, object]]:
    translated: list[dict[str, object]] = []
    names: set[str] = set()
    for tool in tools:
        if set(tool) - {"name", "description", "parameters", "strict"}:
            raise ProviderPermanentError()
        name = tool.get("name")
        parameters = tool.get("parameters")
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in names
            or not isinstance(parameters, Mapping)
            or parameters.get("type") != "object"
            or (
                parameters.get("properties") is not None
                and not isinstance(parameters.get("properties"), Mapping)
            )
        ):
            raise ProviderPermanentError()
        description = tool.get("description")
        strict = tool.get("strict")
        if description is not None and not isinstance(description, str):
            raise ProviderPermanentError()
        if strict is not None and not isinstance(strict, bool):
            raise ProviderPermanentError()
        names.add(name)
        function_tool = {
            "type": "function",
            "name": name,
            **({"description": description} if description is not None else {}),
            "parameters": dict(parameters),
            **({"strict": strict} if strict is not None else {}),
        }
        try:
            json.dumps(function_tool, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ProviderPermanentError() from error
        translated.append(function_tool)
    return translated


def _stored_session_tools(
    tools: tuple[Mapping[str, object], ...],
) -> list[dict[str, object]]:
    """Expose only the trusted exact read and proposal schemas in a disclosure session."""
    translated = _translate_tools(tools)
    readonly = _translate_tools(tuple(create_readonly_tool_registry().export_schemas()))
    proposal = _translate_tools(tuple(create_patch_proposal_registry().export_schemas()))
    if translated not in (readonly, readonly + proposal):
        raise ContinuationUnsupportedError()
    return [tool for tool in translated if tool["name"] in {"repo_read_text", "propose_patch"}]


def _normalize_response(
    response: object, allowed_tool_names: set[str], *, stored: bool = False
) -> ModelResponse:
    if (
        not isinstance(response, Response)
        or response.status != "completed"
        or response.incomplete_details is not None
    ):
        raise InvalidProviderResponseError()
    model_id = getattr(response, "model", None)
    output = getattr(response, "output", None)
    if not isinstance(model_id, str) or not model_id.strip() or not isinstance(output, list):
        raise InvalidProviderResponseError()
    model = ModelIdentifier(provider_id=_PROVIDER_ID, model_id=model_id)
    usage = _normalize_usage(getattr(response, "usage", None))
    texts: list[str] = []
    calls: list[ToolCall] = []
    call_ids: set[str] = set()
    for item in output:
        if stored and isinstance(item, ResponseReasoningItem):
            if item.type != "reasoning" or not item.id or item.status not in (None, "completed"):
                raise ContinuationUnsupportedError()
            continue  # The server retains the original item in the referenced response.
        if getattr(item, "status", "completed") != "completed":
            raise InvalidProviderResponseError()
        item_type = getattr(item, "type", None)
        if item_type == "message":
            if getattr(item, "role", None) != "assistant":
                raise InvalidProviderResponseError()
            content = getattr(item, "content", None)
            if not isinstance(content, list):
                raise InvalidProviderResponseError()
            for part in content:
                if getattr(part, "type", None) != "output_text":
                    raise InvalidProviderResponseError()
                text = getattr(part, "text", None)
                if not isinstance(text, str):
                    raise InvalidProviderResponseError()
                texts.append(text)
        elif item_type == "function_call":
            call_id = getattr(item, "call_id", None)
            name = getattr(item, "name", None)
            arguments = getattr(item, "arguments", None)
            if (
                not isinstance(call_id, str)
                or not call_id.strip()
                or call_id in call_ids
                or not isinstance(name, str)
                or not name.strip()
                or name not in allowed_tool_names
                or not isinstance(arguments, str)
            ):
                raise InvalidProviderResponseError()
            try:
                parsed = json.loads(
                    arguments,
                    object_pairs_hook=_unique_json_object,
                    parse_constant=_reject_json_constant,
                )
            except (json.JSONDecodeError, RecursionError, ValueError) as error:
                raise InvalidProviderResponseError() from error
            if not isinstance(parsed, dict):
                raise InvalidProviderResponseError()
            call_ids.add(call_id)
            calls.append(ToolCall(id=call_id, name=name, arguments=parsed))
        else:
            if stored:
                raise ContinuationUnsupportedError()
            # Reasoning and other output items need provider continuation data not in ModelResponse.
            raise InvalidProviderResponseError()
    if calls and texts and any(text.strip() for text in texts):
        raise InvalidProviderResponseError()
    if calls:
        return ToolCallResponse(
            model=model,
            tool_calls=tuple(calls),
            finish_reason=FinishReason.TOOL_CALLS,
            usage=usage,
        )
    text = "".join(texts)
    if not text.strip():
        raise InvalidProviderResponseError()
    return TextResponse(model=model, text=text, finish_reason=FinishReason.STOP, usage=usage)


def _normalize_usage(usage: object) -> TokenUsage | None:
    if usage is None:
        return None
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    try:
        return TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)
    except (TypeError, InvalidProviderResponseError) as error:
        raise InvalidProviderResponseError() from error


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key in provider JSON object.")
        result[key] = value
    return result
