"""Operator-only probe using a fresh synthetic repository and stored OpenAI responses."""

import argparse
import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from openai import AsyncOpenAI

from repopilot.agent.budget import BudgetConfig
from repopilot.agent.multistep import MultiStepAgentOrchestrator, MultiStepConfig, MultiStepOutcome
from repopilot.context import RepositoryIntelligence
from repopilot.providers.adapters.openai import OpenAIModelProvider
from repopilot.providers.base import ModelIdentifier
from repopilot.sandbox.workspace import WorkspaceManager, workspace_identity_for_handle
from repopilot.security.capabilities import Capability
from repopilot.security.policy import AuthorizationContext, DefaultPolicyEngine, ExecutionWorkspace
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.dispatcher import ReadOnlyToolDispatcher

FILE = "example.py"
CONTENT = b"VALUE = 17\n"


async def probe(provider: OpenAIModelProvider, model_name: str) -> str:
    """Run only against the generated fixture. Return a content-free outcome."""
    with TemporaryDirectory(prefix="repopilot-openai-") as temp:
        source = Path(temp) / "source"
        source.mkdir()
        (source / FILE).write_bytes(CONTENT)
        staging = Path(temp) / "staging"
        staging.mkdir()
        with WorkspaceManager(temp_root=staging) as manager:
            handle = manager.prepare(source)
            run_id = uuid4()
            model = ModelIdentifier("openai", model_name)
            registry = create_readonly_tool_registry()
            dispatcher = ReadOnlyToolDispatcher(
                registry=registry,
                policy_engine=DefaultPolicyEngine(registry),
                manager=manager,
                handle=handle,
                intelligence=RepositoryIntelligence(manager, handle),
                authorization=AuthorizationContext(
                    str(run_id),
                    handle.staging_root,
                    ExecutionWorkspace.STAGING,
                    workspace_identity_for_handle(handle),
                    frozenset({Capability.REPOSITORY_READ}),
                ),
            )
            with provider.stored_read_session(
                run_id=run_id,
                model=model,
                workspace_binding=dispatcher.disclosure_binding,
                approved_path=FILE,
                approved_sha256=hashlib.sha256(CONTENT).hexdigest(),
            ) as session:
                result = await MultiStepAgentOrchestrator(
                    provider=session, registry=registry, dispatcher=dispatcher
                ).run(
                    MultiStepConfig(
                        "Read example.py with repo_read_text, then report the value of VALUE.",
                        model,
                        run_id,
                        allow_repository_feedback=True,
                        max_feedback_bytes=4096,
                        budget_limits=BudgetConfig(
                            max_model_requests=3,
                            max_run_seconds=90,
                            max_tool_calls_per_response=2,
                            max_total_tool_calls=3,
                            max_reported_input_tokens=8192,
                            max_reported_output_tokens=3072,
                        ),
                    )
                )
            if (source / FILE).read_bytes() != CONTENT:
                return "source_integrity_failure"
            if result.outcome is MultiStepOutcome.TEXT_RESPONSE:
                return "continuation_observed" if result.tool_results else "partial"
            return result.error_code.value if result.error_code else result.outcome.value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exact Responses API model snapshot")
    parser.add_argument(
        "--approve-paid-stored-fixture",
        action="store_true",
        help="Approve paid OpenAI requests and provider storage of the task and fixture results",
    )
    args = parser.parse_args()
    key = os.environ.get("OPENAI_API_KEY")
    if not args.approve_paid_stored_fixture or not key or sys.platform != "linux":
        print("LIVE_TEST_NOT_RUN")
        return 2

    async def run() -> str:
        async with AsyncOpenAI(
            api_key=key, base_url="https://api.openai.com/v1", max_retries=0
        ) as client:
            return await probe(OpenAIModelProvider(client=client), args.model)

    try:
        outcome = asyncio.run(run())
    except KeyboardInterrupt:
        outcome = "cancelled"
    except Exception:
        outcome = "probe_failure"
    print(json.dumps({"outcome": outcome}))
    return 0 if outcome == "continuation_observed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
