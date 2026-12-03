"""Exercise the live provider contract with injected responses and no API call."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

from openai.types.responses import Response, ResponseFunctionToolCall, ResponseUsage

from repopilot.application.repair_demo import run_repair_loop_demo
from repopilot.providers.adapters.openai import OpenAIModelProvider
from repopilot.providers.base import ModelIdentifier, ModelProvider
from repopilot.sandbox.docker_backend import DockerContext, ReadinessStatus, diagnose_docker
from repopilot.sandbox.execution import SandboxConfig

_MODEL = ModelIdentifier("openai", "gpt-offline-demo")
_BASELINE = "def add(a: int, b: int) -> int:\n    return 0\n"
_WRONG = "def add(a: int, b: int) -> int:\n    return a - b\n"
_FIXED = "def add(a: int, b: int) -> int:\n    return a + b\n"


def _usage() -> ResponseUsage:
    return ResponseUsage.model_construct(
        input_tokens=24,
        output_tokens=12,
        total_tokens=36,
        input_tokens_details=None,
        output_tokens_details=None,
    )


def _function_response(
    response_id: str,
    name: str,
    call_id: str,
    arguments: dict[str, object],
) -> Response:
    return Response.model_construct(
        id=response_id,
        model=_MODEL.model_id,
        previous_response_id=None,
        status="completed",
        output=[
            ResponseFunctionToolCall(
                name=name,
                call_id=call_id,
                arguments=json.dumps(arguments),
                type="function_call",
                status="completed",
            )
        ],
        usage=_usage(),
    )


def _responses(source_sha256: str) -> tuple[Response, ...]:
    wrong_sha256 = hashlib.sha256(_WRONG.encode()).hexdigest()

    def proposal(response_id: str, call_id: str, expected_sha256: str, content: str) -> Response:
        return _function_response(
            response_id,
            "propose_patch",
            call_id,
            {
                "schema_version": 1,
                "replacements": [
                    {
                        "path": "src/add.py",
                        "operation": "replace_text",
                        "expected_sha256": expected_sha256,
                        "content": content,
                    }
                ],
            },
        )

    return (
        _function_response(
            "resp_demo_read",
            "repo_read_text",
            "demo-read-call",
            {"path": "src/add.py", "max_bytes": 8192, "max_lines": 100},
        ),
        proposal("resp_demo_initial", "demo-initial-call", source_sha256, _WRONG),
        proposal("resp_demo_repair", "demo-repair-call", wrong_sha256, _FIXED),
    )


@asynccontextmanager
async def _provider_session(
    run_id: UUID,
    model: ModelIdentifier,
    workspace_binding: object,
    approved_path: str,
    approved_sha256: str,
) -> AsyncIterator[ModelProvider]:
    client = MagicMock()
    client.with_options.return_value.responses.create = AsyncMock(
        side_effect=_responses(approved_sha256)
    )
    provider = OpenAIModelProvider(client=client)
    try:
        with provider.live_evaluation_session(
            run_id=run_id,
            model=model,
            workspace_binding=workspace_binding,
            approved_path=approved_path,
            approved_sha256=approved_sha256,
            max_requests=4,
            max_input_tokens=32_000,
            max_output_tokens=5_000,
        ) as session:
            yield session
    finally:
        await provider.close()


async def _run(image: str, docker_context: DockerContext) -> dict[str, object]:
    sandbox = SandboxConfig(image)
    with TemporaryDirectory(prefix="repopilot-live-demo-preflight-") as temporary:
        readiness = await diagnose_docker(sandbox, Path(temporary), docker_context=docker_context)
    if readiness.status is not ReadinessStatus.READY:
        return {
            "outcome": "NOT_RUN",
            "provider_kind": "injected_openai_mock",
            "provider_contacted": False,
            "docker_probe": "NOT_RUN",
            "reason": readiness.reason.value,
            "oracle_evaluated": False,
        }
    report = await run_repair_loop_demo(
        approved_image=image,
        docker_context=docker_context.value,
        provider_session_factory=_provider_session,
        provider_model=_MODEL,
        score_with_private_oracle=True,
    )
    return {
        "outcome": report.outcome,
        "failure_reason": report.failure_reason,
        "initial_proposal_status": report.initial_proposal_status,
        "provider_kind": report.provider_kind,
        "provider_contacted": False,
        "provider_requests": report.provider_requests,
        "input_tokens": report.input_tokens,
        "output_tokens": report.output_tokens,
        "attempt_statuses": report.attempt_statuses,
        "check_statuses": report.check_statuses,
        "real_docker_used": report.real_backend_used,
        "oracle_evaluated": report.oracle_evaluated,
        "oracle_task_passed": report.oracle_task_passed,
        "oracle_regression_passed": report.oracle_regression_passed,
        "oracle_workspace_unchanged": report.oracle_workspace_unchanged,
        "all_required_checks_passed": report.all_required_checks_passed,
        "source_unchanged": report.source_repository_unchanged,
        "live_application_enabled": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Approved local image@sha256 digest")
    parser.add_argument(
        "--docker-context",
        choices=tuple(context.value for context in DockerContext),
        default=DockerContext.ROOTLESS.value,
    )
    args = parser.parse_args()
    report = asyncio.run(_run(args.image, DockerContext(args.docker_context)))
    print(json.dumps(report, sort_keys=True))
    return 0 if report.get("all_required_checks_passed") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
