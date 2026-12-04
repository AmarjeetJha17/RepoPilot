from dataclasses import FrozenInstanceError
from uuid import UUID

import pytest

from repopilot.application.cli_workflow import ProviderSessionContext, _RunBoundInjectedProvider
from repopilot.providers.base import (
    ContinuationUnsupportedError,
    ModelIdentifier,
    ModelMessage,
    ModelRequest,
    ModelRole,
)
from repopilot.providers.mock import MockModelProvider
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.proposals import create_patch_proposal_registry


def _request(context, tools):
    return ModelRequest(
        context.model,
        (ModelMessage(ModelRole.USER, "synthetic"),),
        tuple(tools),
        5.0,
        run_id=context.run_id,
        workspace_binding=context.workspace_binding,
    )


def test_provider_session_context_is_immutable_and_run_bound():
    context = ProviderSessionContext(
        run_id=UUID("12345678-1234-5678-1234-567812345678"),
        model=ModelIdentifier("openai", "gpt-test-model"),
        workspace_binding=object(),
        source_path="src/target.py",
        source_sha256="a" * 64,
        max_requests=4,
        max_input_tokens=12000,
        max_output_tokens=4000,
        max_wall_seconds=180,
    )

    assert context.model.model_id == "gpt-test-model"
    assert "workspace_binding" not in repr(context)
    with pytest.raises(FrozenInstanceError):
        context.source_path = "src/other.py"


@pytest.mark.parametrize(
    "updates",
    [
        {"model": ModelIdentifier("gemini", "gemini-test")},
        {"max_requests": 5},
        {"max_wall_seconds": 181},
        {"max_repairs": 1},
        {"allow_verification_feedback": True},
        {"workspace_binding": None},
    ],
)
def test_provider_session_context_rejects_unapproved_scope(updates):
    values = {
        "run_id": UUID("12345678-1234-5678-1234-567812345678"),
        "model": ModelIdentifier("openai", "gpt-test-model"),
        "workspace_binding": object(),
        "source_path": "src/target.py",
        "source_sha256": "a" * 64,
        "max_requests": 4,
        "max_input_tokens": 12000,
        "max_output_tokens": 4000,
        "max_wall_seconds": 180,
    }
    with pytest.raises((TypeError, ValueError)):
        ProviderSessionContext(**(values | updates))


def test_run_bound_provider_allows_only_repair_tool_after_feedback_consent():
    context = ProviderSessionContext(
        run_id=UUID("12345678-1234-5678-1234-567812345678"),
        model=ModelIdentifier("openai", "gpt-test-model"),
        workspace_binding=object(),
        source_path="src/target.py",
        source_sha256="a" * 64,
        max_requests=4,
        max_input_tokens=12000,
        max_output_tokens=4000,
        max_wall_seconds=180,
        max_repairs=1,
        allow_verification_feedback=True,
    )
    provider = _RunBoundInjectedProvider(MockModelProvider(()), context)
    repair_tools = create_patch_proposal_registry().export_schemas()
    initial_tools = create_readonly_tool_registry(
        allowed_names=("repo_read_text",)
    ).export_schemas()
    initial_tools.extend(repair_tools)

    provider.validate_scope(_request(context, repair_tools))
    provider.validate_scope(_request(context, initial_tools))
    with pytest.raises(ContinuationUnsupportedError):
        provider.validate_scope(_request(context, initial_tools + initial_tools[:1]))
