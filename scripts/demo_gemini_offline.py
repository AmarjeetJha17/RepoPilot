"""Run a deterministic injected Gemini tool-call demonstration without network access."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from google.genai import types

from repopilot.providers.adapters.gemini import GeminiModelProvider
from repopilot.providers.base import ModelIdentifier, ModelMessage, ModelRequest, ModelRole
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.proposals import create_patch_proposal_registry


async def _run() -> dict[str, object]:
    model = ModelIdentifier("gemini", "gemini-3.5-flash-lite")
    response = types.GenerateContentResponse(
        model_version="gemini-3.5-flash-lite",
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name="propose_patch",
                                args={
                                    "schema_version": 1,
                                    "replacements": [
                                        {
                                            "path": "src/demo.py",
                                            "operation": "replace_text",
                                            "expected_sha256": "a" * 64,
                                            "content": "def answer() -> int:\n    return 42\n",
                                        }
                                    ],
                                },
                            )
                        )
                    ],
                ),
                finish_reason="STOP",
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=40,
            candidates_token_count=12,
            thoughts_token_count=0,
            tool_use_prompt_token_count=0,
            total_token_count=52,
        ),
    )
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(return_value=response)
    provider = GeminiModelProvider(client=client)
    run_id, workspace = uuid4(), object()
    schemas = tuple(create_readonly_tool_registry().export_schemas()) + tuple(
        create_patch_proposal_registry().export_schemas()
    )
    request = ModelRequest(
        model,
        (
            ModelMessage(ModelRole.SYSTEM, "Return one patch proposal for this synthetic task."),
            ModelMessage(ModelRole.USER, "Create a function that returns 42."),
        ),
        schemas,
        run_id=run_id,
        workspace_binding=workspace,
    )
    try:
        with provider.live_evaluation_session(
            run_id=run_id,
            model=model,
            workspace_binding=workspace,
            approved_path="src/demo.py",
            approved_sha256="a" * 64,
            max_requests=2,
            max_input_tokens=2_000,
            max_output_tokens=100,
        ) as session:
            result = await session.next_action(request)
        return {
            "mode": "offline_injected_gemini",
            "provider_contacted": False,
            "automatic_function_execution": False,
            "request_count": client.aio.models.generate_content.await_count,
            "tool_calls": [call.name for call in getattr(result, "tool_calls", ())],
            "tool_schema_names": [
                declaration.name
                for declaration in client.aio.models.generate_content.await_args.kwargs["config"]
                .tools[0]
                .function_declarations
            ],
        }
    finally:
        await provider.close()


def main() -> int:
    print(json.dumps(asyncio.run(_run()), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
