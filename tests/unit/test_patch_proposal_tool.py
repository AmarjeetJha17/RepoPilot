"""Strict model-facing contract for one-file patch proposals."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from repopilot.agent.contracts import ToolCall
from repopilot.tools.errors import ToolRegistryError, ToolRegistryErrorCode
from repopilot.tools.proposals import PatchProposalArguments, create_patch_proposal_registry

pytestmark = pytest.mark.unit

CONTENT = "def add(a: int, b: int) -> int:\n    return a + b\n"


def _arguments(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "schema_version": 1,
        "replacements": [
            {
                "path": "src/example.py",
                "operation": "replace_text",
                "expected_sha256": "a" * 64,
                "content": CONTENT,
            }
        ],
    }
    result.update(overrides)
    return result


def test_proposal_tool_requires_explicit_version_and_one_replacement() -> None:
    registry = create_patch_proposal_registry()
    assert registry.names == ("propose_patch",)

    validated = registry.validate_call(ToolCall("proposal-1", "propose_patch", _arguments()))

    assert isinstance(validated.arguments, PatchProposalArguments)
    assert validated.arguments.schema_version == 1
    assert len(validated.arguments.replacements) == 1


@pytest.mark.parametrize(
    "arguments",
    [
        {"replacements": []},
        _arguments(schema_version=2),
        _arguments(extra="forbidden"),
        _arguments(replacements=[]),
        _arguments(replacements=[_arguments()["replacements"][0]] * 2),
        _arguments(replacements=[{**_arguments()["replacements"][0], "operation": "delete"}]),
        _arguments(replacements=[{**_arguments()["replacements"][0], "expected_sha256": "bad"}]),
    ],
)
def test_proposal_tool_rejects_malformed_contract(arguments: dict[str, object]) -> None:
    with pytest.raises((ToolRegistryError, ValidationError)):
        create_patch_proposal_registry().validate_call(
            ToolCall("proposal-1", "propose_patch", arguments)
        )


def test_proposal_tool_rejects_arguments_over_registry_ceiling() -> None:
    arguments = _arguments(
        replacements=[
            {
                **_arguments()["replacements"][0],
                "content": "x" * 16_500,
            }
        ]
    )

    with pytest.raises(ToolRegistryError) as caught:
        create_patch_proposal_registry().validate_call(
            ToolCall("proposal-1", "propose_patch", arguments)
        )

    assert caught.value.code is ToolRegistryErrorCode.ARGUMENTS_TOO_LARGE
