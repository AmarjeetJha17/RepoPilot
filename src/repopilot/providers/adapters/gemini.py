"""Google Gemini adapter with an explicitly scoped, no-storage evaluation session."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, cast
from uuid import UUID, uuid4

from google import genai
from google.genai import types

from repopilot.agent.contracts import ToolCall
from repopilot.providers.base import (
    ContinuationUnsupportedError,
    FinishReason,
    InvalidProviderResponseError,
    ModelIdentifier,
    ModelMessage,
    ModelProviderError,
    ModelRequest,
    ModelResponse,
    ModelRole,
    ProviderAuthenticationError,
    ProviderFailureCode,
    ProviderIncompleteError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderRequestStage,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TextResponse,
    TokenUsage,
    ToolCallFailureCode,
    ToolCallResponse,
)
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.errors import ToolRegistryError, ToolRegistryErrorCode
from repopilot.tools.proposals import create_patch_proposal_registry

_PROVIDER_ID = "gemini"
_SUPPORTED_MODEL_ID = "gemini-3.5-flash-lite"
_INITIAL_TOOLS = frozenset({"repo_read_text", "propose_patch"})
_REPAIR_TOOLS = frozenset({"propose_patch"})
_KNOWN_FUNCTIONS = frozenset(
    schema["name"]
    for schema in (
        *create_readonly_tool_registry().export_schemas(),
        *create_patch_proposal_registry().export_schemas(),
    )
)
_MAX_RESPONSE_BYTES = 32_768


class GeminiCredentialsMissingError(ProviderAuthenticationError):
    """Missing explicit Gemini API key with safe setup guidance."""

    safe_message = "Set GEMINI_API_KEY before using the Gemini model provider."


class GeminiModelProvider:
    """Make one bounded Gemini request at a time; proposed calls are never SDK-executed."""

    supports_conversation_continuation = False
    allows_repository_feedback = False

    def __init__(self, *, client: genai.Client | object | None = None) -> None:
        self._owns_client = client is None
        if client is not None:
            self._client: Any = client
            return
        key = os.environ.get("GEMINI_API_KEY")
        if not key or not key.strip():
            raise GeminiCredentialsMissingError()
        self._client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aio.aclose()

    async def next_action(self, request: ModelRequest) -> ModelResponse:
        if (
            request.model.provider_id != _PROVIDER_ID
            or request.model.model_id != _SUPPORTED_MODEL_ID
            or request.continuation is not None
        ):
            raise ContinuationUnsupportedError(
                failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value
            )
        contents, system_instruction = _translate_initial_messages(request.messages)
        tools = _declarations(request.tools)
        result, _, _ = await self._generate(
            request,
            contents,
            system_instruction,
            tools,
            max_output_tokens=None,
        )
        return result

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
    ) -> Iterator[GeminiLiveEvaluationSession]:
        session = GeminiLiveEvaluationSession(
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

    async def _generate(
        self,
        request: ModelRequest,
        contents: list[types.Content],
        system_instruction: str,
        tools: list[types.Tool],
        *,
        max_output_tokens: int | None,
    ) -> tuple[ModelResponse, types.Content, str | None]:
        if request.model.model_id != _SUPPORTED_MODEL_ID:
            raise InvalidProviderResponseError()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=cast(list[Any], tools),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            max_output_tokens=max_output_tokens,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
                timeout=max(1, int(request.timeout_seconds * 1000)),
            ),
        )
        try:
            async with asyncio.timeout(request.timeout_seconds):
                response = await self._client.aio.models.generate_content(
                    model=request.model.model_id,
                    contents=contents,
                    config=config,
                )
        except genai.errors.APIError as error:
            status = getattr(error, "code", None)
            if status == 401 or status == 403:
                raise ProviderAuthenticationError() from error
            if status == 429:
                raise ProviderRateLimitError() from error
            if status == 408:
                raise ProviderTimeoutError() from error
            if isinstance(status, int) and status >= 500:
                raise ProviderUnavailableError() from error
            if status == 400:
                raise ProviderPermanentError(
                    failure_code=_classify_request_rejection(error)
                ) from None
            raise ProviderPermanentError() from error
        except TimeoutError as error:
            raise ProviderTimeoutError() from error
        if not isinstance(response, types.GenerateContentResponse):
            raise InvalidProviderResponseError(
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value
            )
        resolved_model_id = response.model_version
        if resolved_model_id is not None and resolved_model_id != request.model.model_id:
            raise InvalidProviderResponseError(
                _usage(response.usage_metadata),
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
            )
        if len(response.model_dump_json(exclude_none=True).encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise InvalidProviderResponseError(
                _usage(response.usage_metadata),
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
            )
        if not response.candidates or len(response.candidates) != 1:
            raise InvalidProviderResponseError(
                _usage(response.usage_metadata),
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
            )
        candidate = response.candidates[0]
        if candidate.finish_reason in {
            types.FinishReason.MAX_TOKENS,
            types.FinishReason.SAFETY,
            types.FinishReason.RECITATION,
            types.FinishReason.BLOCKLIST,
            types.FinishReason.PROHIBITED_CONTENT,
            types.FinishReason.SPII,
            types.FinishReason.IMAGE_SAFETY,
            types.FinishReason.IMAGE_PROHIBITED_CONTENT,
            types.FinishReason.IMAGE_RECITATION,
            types.FinishReason.NO_IMAGE,
        }:
            raise ProviderIncompleteError(_usage(response.usage_metadata))
        if candidate.finish_reason is types.FinishReason.MALFORMED_FUNCTION_CALL:
            raise ContinuationUnsupportedError(
                usage=_usage(response.usage_metadata),
                failure_code=ToolCallFailureCode.MALFORMED_ARGUMENTS.value,
            )
        if candidate.finish_reason is types.FinishReason.UNEXPECTED_TOOL_CALL:
            raise ContinuationUnsupportedError(
                usage=_usage(response.usage_metadata),
                failure_code=ToolCallFailureCode.DISALLOWED_FUNCTION.value,
            )
        if candidate.finish_reason is not types.FinishReason.STOP:
            raise InvalidProviderResponseError(
                _usage(response.usage_metadata),
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
            )
        content = candidate.content
        if content is None or not content.parts:
            raise InvalidProviderResponseError(
                _usage(response.usage_metadata),
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
            )
        calls: list[ToolCall] = []
        texts: list[str] = []
        for part in content.parts:
            if part.function_call is not None:
                function_call = part.function_call
                if not isinstance(function_call.name, str) or not function_call.name:
                    raise ContinuationUnsupportedError(
                        usage=_usage(response.usage_metadata),
                        failure_code=ToolCallFailureCode.UNKNOWN_FUNCTION.value,
                    )
                declared_names = {tool.name for tool in tools[0].function_declarations or []}
                if function_call.name not in declared_names:
                    failure_code = (
                        ToolCallFailureCode.DISALLOWED_FUNCTION
                        if function_call.name in _KNOWN_FUNCTIONS
                        else ToolCallFailureCode.UNKNOWN_FUNCTION
                    )
                    raise ContinuationUnsupportedError(
                        usage=_usage(response.usage_metadata), failure_code=failure_code.value
                    )
                if not isinstance(function_call.args, Mapping):
                    raise ContinuationUnsupportedError(
                        usage=_usage(response.usage_metadata),
                        failure_code=ToolCallFailureCode.MALFORMED_ARGUMENTS.value,
                    )
                calls.append(
                    ToolCall(
                        id=f"gemini-{uuid4().hex}",
                        name=function_call.name,
                        arguments=dict(function_call.args),
                    )
                )
            elif part.text is not None and not part.thought:
                texts.append(part.text)
            elif part.thought_signature is not None or part.thought:
                # Opaque reasoning metadata is kept only in the session's in-memory raw turn.
                continue
            else:
                raise InvalidProviderResponseError(
                    _usage(response.usage_metadata),
                    failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
                )
        usage = _usage(response.usage_metadata)
        if calls:
            if texts:
                raise InvalidProviderResponseError(
                    usage,
                    failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
                )
            return (
                ToolCallResponse(
                    request.model,
                    tuple(calls),
                    FinishReason.TOOL_CALLS,
                    usage,
                ),
                content,
                resolved_model_id,
            )
        if not texts or not "".join(texts).strip():
            raise ProviderIncompleteError(usage)
        return (
            TextResponse(request.model, "".join(texts), FinishReason.STOP, usage),
            content,
            resolved_model_id,
        )


class GeminiLiveEvaluationSession:
    """Run-bound, ephemeral history with exact tool scope and cumulative reported usage."""

    supports_conversation_continuation = True
    allows_repository_feedback = True

    def __init__(
        self,
        provider: GeminiModelProvider,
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
            or model.model_id != _SUPPORTED_MODEL_ID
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
        self._phase = "initial"
        self._active = True
        self._expired = False
        self._usage_unknown = False
        self._continuation: object | None = None
        self._raw_tool_turn: types.Content | None = None
        self._expected_call_id: str | None = None
        self._expected_provider_call_id: str | None = None
        self._history_size = 0
        self._history_prefix: tuple[ModelMessage, ...] | None = None
        self._seen_call_ids: set[str] = set()
        self._seen_provider_call_ids: set[str] = set()
        self.resolved_model_id: str | None = None

    @property
    def real_provider_request(self) -> bool:
        return self._provider._owns_client

    def expire(self) -> None:
        self._expired = True
        self._active = False
        self._continuation = None
        self._raw_tool_turn = None
        self._expected_call_id = None
        self._expected_provider_call_id = None
        self._seen_call_ids.clear()
        self._seen_provider_call_ids.clear()

    def validate_scope(self, request: ModelRequest) -> None:
        self._prepare(request, preflight=True)

    def _prepare(
        self, request: ModelRequest, *, preflight: bool
    ) -> tuple[list[types.Content], str, list[types.Tool]]:
        if (
            not self._active
            or self._expired
            or self._usage_unknown
            or request.run_id != self._run_id
            or request.model != self._model
            or request.workspace_binding is not self._workspace
            or request.continuation is not self._continuation
            or self._requests >= self._max_requests
        ):
            raise ContinuationUnsupportedError(
                failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value
            )
        remaining_output = self._max_output_tokens - self._output_tokens
        if remaining_output < 16:
            raise ContinuationUnsupportedError(failure_code="output_token_budget_exhausted")
        names = _tool_names(request.tools)
        if self._phase in ("initial", "awaiting_read"):
            if names not in (
                frozenset(
                    schema["name"] for schema in create_readonly_tool_registry().export_schemas()
                ),
                frozenset(
                    schema["name"]
                    for schema in (
                        *create_readonly_tool_registry().export_schemas(),
                        *create_patch_proposal_registry().export_schemas(),
                    )
                ),
            ):
                raise ContinuationUnsupportedError(
                    failure_code=ToolCallFailureCode.SCOPE_POLICY_REJECTED.value
                )
        elif self._phase == "repair":
            expected = frozenset(
                schema["name"] for schema in create_patch_proposal_registry().export_schemas()
            )
            if names != expected:
                raise ContinuationUnsupportedError(
                    failure_code=ToolCallFailureCode.SCOPE_POLICY_REJECTED.value
                )
        else:
            raise ContinuationUnsupportedError(
                failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value
            )
        if self._phase == "initial":
            if tuple(item.role for item in request.messages) != (ModelRole.SYSTEM, ModelRole.USER):
                raise ContinuationUnsupportedError(
                    failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value
                )
            content, system = _translate_initial_messages(request.messages)
        elif self._phase == "awaiting_read":
            if self._raw_tool_turn is None or self._expected_call_id is None:
                raise ContinuationUnsupportedError(
                    failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value
                )
            delta = request.messages[self._history_size :]
            if (
                self._history_prefix is None
                or request.messages[:2] != self._history_prefix
                or len(request.messages) < 2
                or request.messages[0].role is not ModelRole.SYSTEM
                or request.messages[1].role is not ModelRole.USER
                or len(delta) != 2
                or delta[0].role is not ModelRole.ASSISTANT
                or tuple(call.id for call in delta[0].tool_calls) != (self._expected_call_id,)
                or delta[1].role is not ModelRole.TOOL
                or delta[1].tool_call_id != self._expected_call_id
                or len(delta[1].content.encode("utf-8")) > 32_768
            ):
                raise ContinuationUnsupportedError(
                    failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value
                )
            if not preflight:
                self._continuation = None
            feedback = types.Content(
                role="tool",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=self._expected_provider_call_id,
                            name="repo_read_text",
                            response={"output": delta[1].content},
                        )
                    )
                ],
            )
            initial_contents, system = _translate_initial_messages(request.messages[:2])
            content = [*initial_contents, self._raw_tool_turn, feedback]
        else:
            if tuple(item.role for item in request.messages) != (ModelRole.SYSTEM, ModelRole.USER):
                raise ContinuationUnsupportedError(
                    failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value
                )
            content, system = _translate_initial_messages(request.messages)
            if not preflight:
                self._continuation = None
        selected_schemas = tuple(
            schema
            for schema in request.tools
            if schema.get("name") in (_REPAIR_TOOLS if self._phase == "repair" else _INITIAL_TOOLS)
        )
        system = _scope_system_instruction(system, self._path, self._phase)
        schemas = _declarations(selected_schemas, approved_path=self._path)
        encoded_size = len(system.encode("utf-8")) + sum(
            len(item.model_dump_json(exclude_none=True).encode("utf-8")) for item in content
        )
        remaining_input = self._max_input_tokens - self._input_tokens
        if encoded_size > remaining_input:
            raise ContinuationUnsupportedError(failure_code="input_token_budget_exceeded")
        return content, system, schemas

    async def next_action(self, request: ModelRequest) -> ModelResponse:
        stage = self._request_stage()
        try:
            contents, system, tools = self._prepare(request, preflight=False)
        except ModelProviderError as error:
            error.failure_stage = stage.value
            raise
        remaining_output = self._max_output_tokens - self._output_tokens
        self._active = False
        self._requests += 1
        try:
            result, raw_content, resolved_model_id = await self._provider._generate(
                request,
                contents,
                system,
                tools,
                max_output_tokens=remaining_output,
            )
        except ModelProviderError as error:
            error.failure_stage = stage.value
            raise
        if result.model != self._model:
            raise InvalidProviderResponseError(result.usage, failure_stage=stage)
        if resolved_model_id is not None:
            if self.resolved_model_id not in (None, resolved_model_id):
                raise InvalidProviderResponseError(result.usage, failure_stage=stage)
            self.resolved_model_id = resolved_model_id
        usage = result.usage
        if usage is None or usage.input_tokens is None or usage.output_tokens is None:
            self._usage_unknown = True
        else:
            self._input_tokens += usage.input_tokens
            self._output_tokens += usage.output_tokens
            if (
                self._input_tokens > self._max_input_tokens
                or self._output_tokens > self._max_output_tokens
            ):
                raise ContinuationUnsupportedError(
                    usage=usage, failure_code="reported_token_limit_exceeded"
                )
        if self._phase in ("initial", "awaiting_read"):
            if isinstance(result, TextResponse):
                self._phase = "done"
                return result
            if not isinstance(result, ToolCallResponse) or len(result.tool_calls) != 1:
                raise ContinuationUnsupportedError(
                    usage=usage,
                    failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
                )
            call = result.tool_calls[0]
            if call.id in self._seen_call_ids:
                raise ContinuationUnsupportedError(
                    usage=usage,
                    failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value,
                    failure_stage=stage,
                )
            provider_call_id = self._provider_function_call_id(raw_content, call.name, usage, stage)
            if provider_call_id is not None and provider_call_id in self._seen_provider_call_ids:
                raise ContinuationUnsupportedError(
                    usage=usage,
                    failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value,
                    failure_stage=stage,
                )
            if provider_call_id is not None:
                self._seen_provider_call_ids.add(provider_call_id)
            try:
                if call.name == "repo_read_text":
                    create_readonly_tool_registry().validate_call(call)
                elif call.name == "propose_patch":
                    create_patch_proposal_registry().validate_call(call)
            except ToolRegistryError as error:
                failure_code = (
                    ToolCallFailureCode.UNKNOWN_FUNCTION
                    if error.code is ToolRegistryErrorCode.UNKNOWN_TOOL
                    else ToolCallFailureCode.MALFORMED_ARGUMENTS
                )
                raise ContinuationUnsupportedError(
                    usage=usage, failure_code=failure_code.value
                ) from None
            self._seen_call_ids.add(call.id)
            if call.name == "propose_patch":
                self._phase = "repair"
                self._active = not self._usage_unknown and self._requests < self._max_requests
                return result
            if call.name != "repo_read_text" or call.arguments.get("path") != self._path:
                failure_code = (
                    ToolCallFailureCode.DISALLOWED_SOURCE_PATH
                    if call.name == "repo_read_text"
                    else ToolCallFailureCode.DISALLOWED_FUNCTION
                    if call.name in _KNOWN_FUNCTIONS
                    else ToolCallFailureCode.UNKNOWN_FUNCTION
                )
                raise ContinuationUnsupportedError(usage=usage, failure_code=failure_code.value)
            if not any(
                isinstance(part.thought_signature, bytes) and part.thought_signature
                for part in raw_content.parts or []
            ):
                raise InvalidProviderResponseError(
                    usage,
                    failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
                )
            if call.arguments.get("expected_sha256") not in (None, self._sha256):
                raise ContinuationUnsupportedError(
                    usage=usage,
                    failure_code=ToolCallFailureCode.SCOPE_POLICY_REJECTED.value,
                )
            self._raw_tool_turn = raw_content
            self._expected_call_id = call.id
            self._expected_provider_call_id = provider_call_id
            self._history_size = len(request.messages)
            self._history_prefix = request.messages[:2]
            self._phase = "awaiting_read"
            self._continuation = object()
            self._active = not self._usage_unknown and self._requests < self._max_requests
            return ToolCallResponse(
                result.model,
                result.tool_calls,
                result.finish_reason,
                result.usage,
                self._continuation,
            )
        if self._phase == "repair":
            if (
                not isinstance(result, ToolCallResponse)
                or len(result.tool_calls) != 1
                or result.tool_calls[0].name != "propose_patch"
                or result.tool_calls[0].id in self._seen_call_ids
            ):
                failure_code = (
                    ToolCallFailureCode.DISALLOWED_FUNCTION
                    if isinstance(result, ToolCallResponse)
                    and result.tool_calls
                    and result.tool_calls[0].name != "propose_patch"
                    else ToolCallFailureCode.INVALID_TOOL_CONTINUATION
                )
                raise ContinuationUnsupportedError(usage=usage, failure_code=failure_code.value)
            try:
                create_patch_proposal_registry().validate_call(result.tool_calls[0])
            except ToolRegistryError:
                raise ContinuationUnsupportedError(
                    usage=usage,
                    failure_code=ToolCallFailureCode.MALFORMED_ARGUMENTS.value,
                ) from None
            self._seen_call_ids.add(result.tool_calls[0].id)
            self._phase = "done"
            return result
        raise ContinuationUnsupportedError(
            usage=usage, failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value
        )

    def _request_stage(self) -> ProviderRequestStage:
        return {
            "initial": ProviderRequestStage.INITIAL_PROPOSAL,
            "awaiting_read": ProviderRequestStage.READ_CONTINUATION,
            "repair": ProviderRequestStage.REPAIR,
        }.get(self._phase, ProviderRequestStage.INITIAL_PROPOSAL)

    @staticmethod
    def _provider_function_call_id(
        content: types.Content,
        expected_name: str,
        usage: TokenUsage | None,
        stage: ProviderRequestStage,
    ) -> str | None:
        function_calls = [part.function_call for part in content.parts or [] if part.function_call]
        if len(function_calls) != 1 or function_calls[0].name != expected_name:
            raise InvalidProviderResponseError(
                usage,
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
                failure_stage=stage,
            )
        call_id = function_calls[0].id
        if call_id is not None and (not call_id or len(call_id) > 256):
            raise InvalidProviderResponseError(
                usage,
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value,
                failure_stage=stage,
            )
        return call_id


def _tool_names(schemas: tuple[Mapping[str, object], ...]) -> frozenset[str]:
    names = [schema.get("name") for schema in schemas]
    if len(names) != len(set(names)) or any(not isinstance(name, str) for name in names):
        raise ContinuationUnsupportedError(
            failure_code=ToolCallFailureCode.SCOPE_POLICY_REJECTED.value
        )
    return frozenset(cast(list[str], names))


def _classify_request_rejection(error: genai.errors.APIError) -> str:
    """Map known HTTP 400 validation messages to redacted stable reason codes."""
    message = error.message
    if not isinstance(message, str) or len(message) > 4_096:
        return ProviderFailureCode.REQUEST_REJECTED.value
    normalized = re.sub(r"[^a-z0-9]+", " ", message.casefold()).strip()
    words = set(normalized.split())
    if "thoughtsignature" in normalized.replace(" ", "") or {"thought", "signature"} <= words:
        if (
            words & {"invalid", "rejected", "expired", "mismatch"}
            or {
                "not",
                "valid",
            }
            <= words
        ):
            return ProviderFailureCode.INVALID_THOUGHT_SIGNATURE.value
        if words & {"missing", "required", "unavailable", "absent"}:
            return ProviderFailureCode.MISSING_THOUGHT_SIGNATURE.value
    if (
        {"function", "response"} <= words
        and "id" in words
        and words
        & {
            "mismatch",
            "match",
            "correspond",
            "correlation",
        }
    ):
        return ProviderFailureCode.MISMATCHED_FUNCTION_RESPONSE.value
    if words & {"tool", "tools", "functiondeclaration", "functiondeclarations"} and words & {
        "invalid",
        "unsupported",
        "unknown",
        "configuration",
        "declaration",
    }:
        return ProviderFailureCode.INVALID_TOOL_CONFIGURATION.value
    return ProviderFailureCode.REQUEST_REJECTED.value


def _declarations(
    schemas: tuple[Mapping[str, object], ...], *, approved_path: str | None = None
) -> list[types.Tool]:
    declarations: list[types.FunctionDeclaration] = []
    for schema in schemas:
        name = schema.get("name")
        description = schema.get("description")
        parameters = schema.get("parameters")
        if (
            not isinstance(name, str)
            or not isinstance(description, str)
            or not isinstance(parameters, Mapping)
        ):
            raise InvalidProviderResponseError(
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value
            )
        clean = _gemini_schema(parameters)
        if approved_path is not None:
            description, clean = _describe_live_scope(name, description, clean, approved_path)
        declarations.append(
            types.FunctionDeclaration(
                name=name,
                description=description,
                parameters_json_schema=clean,
            )
        )
    return [types.Tool(function_declarations=declarations)]


def _describe_live_scope(
    name: str, description: str, schema: dict[str, object], approved_path: str
) -> tuple[str, dict[str, object]]:
    """Attach the exact authorized path to Gemini descriptions and path argument schemas."""
    encoded_path = json.dumps(approved_path, ensure_ascii=True)
    if name == "repo_read_text":
        description += f" The only permitted path is exactly {encoded_path}; pass it unchanged."
        properties = schema.get("properties")
        path_schema = properties.get("path") if isinstance(properties, dict) else None
    elif name == "propose_patch":
        description += (
            " Submit schema_version 1 with exactly one replacement. Set its path to the only "
            f"permitted path, exactly {encoded_path}; use operation replace_text and include "
            "expected_sha256 and content."
        )
        properties = schema.get("properties")
        replacements = properties.get("replacements") if isinstance(properties, dict) else None
        items = replacements.get("items") if isinstance(replacements, dict) else None
        item_properties = items.get("properties") if isinstance(items, dict) else None
        path_schema = item_properties.get("path") if isinstance(item_properties, dict) else None
    else:
        return description, schema
    if isinstance(path_schema, dict):
        path_schema["description"] = f"Exact authorized relative POSIX path: {encoded_path}."
    return description, schema


def _scope_system_instruction(system: str, approved_path: str, phase: str) -> str:
    """Give the model the exact path restriction enforced by its live session."""
    encoded_path = json.dumps(approved_path, ensure_ascii=True)
    actions = (
        "Use this exact path for repo_read_text and the single propose_patch replacement."
        if phase == "initial"
        else "Use this exact path for the single propose_patch replacement."
    )
    return (
        f"{system}\n\nLive evaluation scope: the only authorized repository path is "
        f"{encoded_path}, as a normalized relative POSIX path. {actions} Do not use ./, "
        "absolute paths, or any other file path. Follow the declared argument schema exactly."
    )


def _gemini_schema(
    value: Mapping[str, object], definitions: Mapping[str, object] | None = None
) -> dict[str, object]:
    definitions = definitions or cast(Mapping[str, object], value.get("$defs", {}))
    if "$ref" in value:
        ref = value["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
            raise InvalidProviderResponseError(
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value
            )
        target = definitions.get(ref.removeprefix("#/$defs/"))
        if not isinstance(target, Mapping):
            raise InvalidProviderResponseError(
                failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value
            )
        return _gemini_schema(target, definitions)
    result: dict[str, object] = {}
    for key, item in value.items():
        if key in {"$defs", "title", "description", "default", "additionalProperties"}:
            if key == "description" and isinstance(item, str):
                result[key] = item
            continue
        if key == "anyOf":
            variants = (
                [candidate for candidate in item if isinstance(candidate, Mapping)]
                if isinstance(item, list)
                else []
            )
            non_null = [candidate for candidate in variants if candidate.get("type") != "null"]
            if len(non_null) != 1:
                raise InvalidProviderResponseError(
                    failure_code=ToolCallFailureCode.PROVIDER_PROTOCOL_FAILURE.value
                )
            result.update(_gemini_schema(non_null[0], definitions))
        elif key == "const":
            result["enum"] = [item]
        elif key == "properties" and isinstance(item, Mapping):
            result[key] = {
                str(k): _gemini_schema(v, definitions)
                for k, v in item.items()
                if isinstance(v, Mapping)
            }
        elif key == "items" and isinstance(item, Mapping):
            result[key] = _gemini_schema(item, definitions)
        elif isinstance(item, list) and key != "required":
            result[key] = item
        elif isinstance(item, Mapping):
            result[key] = _gemini_schema(item, definitions)
        else:
            result[key] = item
    return result


def _translate_initial_messages(
    messages: tuple[ModelMessage, ...],
) -> tuple[list[types.Content], str]:
    if tuple(message.role for message in messages) != (ModelRole.SYSTEM, ModelRole.USER):
        raise ContinuationUnsupportedError(
            failure_code=ToolCallFailureCode.INVALID_TOOL_CONTINUATION.value
        )
    system, user = messages
    return [
        types.Content(role="user", parts=[types.Part.from_text(text=user.content)])
    ], system.content


def _usage(raw: types.GenerateContentResponseUsageMetadata | None) -> TokenUsage | None:
    if raw is None:
        return None
    prompt = raw.prompt_token_count
    candidates = raw.candidates_token_count
    total = raw.total_token_count
    thoughts = raw.thoughts_token_count or 0
    tool_input = raw.tool_use_prompt_token_count or 0
    if (
        not isinstance(prompt, int)
        or isinstance(prompt, bool)
        or not isinstance(candidates, int)
        or isinstance(candidates, bool)
        or not isinstance(total, int)
        or isinstance(total, bool)
        or total != prompt + candidates + thoughts + tool_input
    ):
        return None
    return TokenUsage(input_tokens=prompt + tool_input, output_tokens=candidates + thoughts)
