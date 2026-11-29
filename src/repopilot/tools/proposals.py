"""Strict model-facing contract for proposing, but not applying, one file replacement."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from repopilot.sandbox.patches import FileReplacement
from repopilot.tools.definition import ToolDefinition
from repopilot.tools.registry import ToolRegistry


class PatchProposalArguments(BaseModel):
    """Versioned single-file replacement request with no workspace or permission fields."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal[1]
    replacements: tuple[FileReplacement, ...] = Field(min_length=1, max_length=1)


def create_patch_proposal_registry() -> ToolRegistry:
    """Return a schema-only proposal registry; it has no execution capability."""
    return ToolRegistry(
        (
            ToolDefinition(
                name="propose_patch",
                description=(
                    "Propose one complete replacement for an existing eligible UTF-8 file. "
                    "This submits a proposal and does not authorize or apply it."
                ),
                arguments_model=PatchProposalArguments,
            ),
        )
    )
