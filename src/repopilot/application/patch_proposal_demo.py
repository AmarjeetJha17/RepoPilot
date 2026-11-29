"""Offline model-proposal demonstration over a disposable synthetic repository."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from repopilot.agent.budget import BudgetConfig
from repopilot.agent.contracts import ToolCall
from repopilot.agent.multistep import MultiStepConfig
from repopilot.application.patch_proposals import PatchProposalOrchestrator
from repopilot.application.patch_staging import PatchStager
from repopilot.context import RepositoryIntelligence
from repopilot.providers.base import FinishReason, ModelIdentifier, ToolCallResponse
from repopilot.providers.mock import MockModelProvider
from repopilot.sandbox.patches import DiffPreview
from repopilot.sandbox.workspace import WorkspaceManager, workspace_identity_for_handle
from repopilot.security.capabilities import Capability
from repopilot.security.policy import AuthorizationContext, DefaultPolicyEngine, ExecutionWorkspace
from repopilot.tools import create_readonly_tool_registry
from repopilot.tools.dispatcher import ReadOnlyToolDispatcher

_MODEL = ModelIdentifier("mock", "patch-proposal-demo-v1")
_PATH = "src/add.py"
_BEFORE = "def add(a: int, b: int) -> int:\n    return a - b\n"
_AFTER = "def add(a: int, b: int) -> int:\n    return a + b\n"


@dataclass(frozen=True, slots=True)
class PatchProposalDemoReport:
    """Synthetic-only facts; no host paths, repository contents, or provider data."""

    outcome: str
    run_id: str | None
    model_requests: int
    proposal_call_id: str | None
    proposal_content_sha256: str | None
    staged_content_sha256: str | None
    source_sha256_before: str
    source_sha256_after: str
    source_repository_unchanged: bool
    diff: str
    diff_truncated: bool
    diff_trust: str | None
    live_application_enabled: bool = False
    docker_execution: str = "NOT_RUN"
    independent_verification: bool = False
    failure_code: str | None = None


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


async def run_patch_proposal_demo(*, temp_parent: Path | None = None) -> PatchProposalDemoReport:
    """Have a scripted mock propose a replacement, then stage it in a temporary workspace."""
    source_digest = _digest(_BEFORE.encode())
    source_after_digest = source_digest
    staged_digest: str | None = None
    proposal_digest: str | None = None
    proposal_call_id: str | None = None
    diff = DiffPreview("", False, 0, 0)
    outcome = "failed"
    failure_code: str | None = None
    model_requests = 0
    unchanged = False
    report_run_id: str | None = None

    try:
        with TemporaryDirectory(prefix="repopilot-patch-proposal-", dir=temp_parent) as temp:
            root = Path(temp)
            source = root / "repository"
            staging_root = root / "staging"
            source_file = source / _PATH
            source_file.parent.mkdir(parents=True)
            staging_root.mkdir()
            source_file.write_text(_BEFORE, encoding="utf-8", newline="")
            original = source_file.read_bytes()
            source_digest = _digest(original)
            run_id = uuid4()
            report_run_id = str(run_id)
            registry = create_readonly_tool_registry()
            provider = MockModelProvider(
                (
                    ToolCallResponse(
                        _MODEL,
                        (
                            ToolCall(
                                "mock-read-1",
                                "repo_read_text",
                                {"path": _PATH, "max_bytes": 8_192, "max_lines": 100},
                            ),
                        ),
                        FinishReason.TOOL_CALLS,
                    ),
                    ToolCallResponse(
                        _MODEL,
                        (
                            ToolCall(
                                "mock-proposal-1",
                                "propose_patch",
                                {
                                    "schema_version": 1,
                                    "replacements": [
                                        {
                                            "path": _PATH,
                                            "operation": "replace_text",
                                            "expected_sha256": source_digest,
                                            "content": _AFTER,
                                        }
                                    ],
                                },
                            ),
                        ),
                        FinishReason.TOOL_CALLS,
                    ),
                )
            )
            manager = WorkspaceManager(temp_root=staging_root)
            try:
                handle = manager.prepare(source)
                authorization = AuthorizationContext(
                    str(run_id),
                    handle.staging_root,
                    ExecutionWorkspace.STAGING,
                    workspace_identity_for_handle(handle),
                    frozenset(
                        {
                            Capability.REPOSITORY_READ,
                            Capability.REPOSITORY_SEARCH,
                            Capability.STAGED_FILE_MODIFICATION,
                        }
                    ),
                )
                dispatcher = ReadOnlyToolDispatcher(
                    registry=registry,
                    policy_engine=DefaultPolicyEngine(registry),
                    authorization=authorization,
                    manager=manager,
                    handle=handle,
                    intelligence=RepositoryIntelligence(manager, handle),
                )
                stager = PatchStager(manager, handle, authorization)
                workflow = PatchProposalOrchestrator(
                    provider=provider,
                    registry=registry,
                    dispatcher=dispatcher,
                    manager=manager,
                    handle=handle,
                    stager=stager,
                )
                result = await workflow.run(
                    MultiStepConfig(
                        "Fix add so it sums its two inputs.",
                        _MODEL,
                        run_id,
                        allow_repository_feedback=True,
                        budget_limits=BudgetConfig(
                            max_model_requests=3,
                            max_run_seconds=60,
                            max_tool_calls_per_response=2,
                            max_total_tool_calls=4,
                        ),
                    ),
                    allow_staged_writes=True,
                )
                outcome = result.status.value
                model_requests = result.run.budget_snapshot.model_requests
                proposal_call_id = result.run.proposal_call_id
                if result.run.patch_proposal is not None:
                    proposal_digest = _digest(
                        result.run.patch_proposal.replacements[0].content.encode("utf-8")
                    )
                if result.diff is not None:
                    diff = result.diff
                staged = manager.read_access(handle).read_bytes(_PATH, max_bytes=8_192)
                staged_digest = _digest(staged.content)
                source_after_digest = _digest(source_file.read_bytes())
                unchanged = original == source_file.read_bytes()
                if staged_digest != proposal_digest:
                    outcome = "staged_content_mismatch"
                    failure_code = "staged_content_mismatch"
                elif not unchanged:
                    outcome = "source_integrity_failure"
                    failure_code = "source_integrity_failure"
            finally:
                manager.close()
    except asyncio.CancelledError:
        outcome = "cancelled"
        failure_code = "cancelled"
    except Exception:
        outcome = "demo_failure"
        failure_code = "demo_failure"

    return PatchProposalDemoReport(
        outcome,
        report_run_id,
        model_requests,
        proposal_call_id,
        proposal_digest,
        staged_digest,
        source_digest,
        source_after_digest,
        unchanged,
        diff.text,
        diff.truncated,
        "untrusted_model_generated" if diff is not None else None,
        failure_code=failure_code,
    )
