"""Opt-in end-to-end staged-workflow verification with the approved local rootless image."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from contextlib import asynccontextmanager

import pytest

from repopilot.agent.contracts import ToolCall
from repopilot.application.cli_workflow import WorkflowFacade, WorkflowRequest
from repopilot.application.disclosure_consent import ConsentDecision
from repopilot.providers.base import (
    FinishReason,
    ModelIdentifier,
    TokenUsage,
    ToolCallResponse,
)
from repopilot.providers.mock import MockModelProvider
from repopilot.sandbox.workspace import WorkspaceManager

IMAGE = (
    "amarjeet04/repopilot-verifier@"
    "sha256:03e2dd7896e0a87f4c8599e7ec0b906518d72f78f387b61c92fcce16ea29f9d3"
)
MODEL = ModelIdentifier("openai", "gpt-test-model")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not sys.platform.startswith("linux")
        or os.environ.get("REPOPILOT_RUN_INJECTED_ROOTLESS_ACCEPTANCE") != "1",
        reason="Set REPOPILOT_RUN_INJECTED_ROOTLESS_ACCEPTANCE=1 on Linux to opt in.",
    ),
]


class _Provider:
    supports_conversation_continuation = True
    allows_repository_feedback = True

    def __init__(self, responses):
        self._delegate = MockModelProvider(responses)
        self.requests = []

    async def next_action(self, request):
        self.requests.append(request)
        return await self._delegate.next_action(request)


def test_injected_staged_candidate_passes_fixed_rootless_checks_when_available(tmp_path):
    repository = tmp_path / "synthetic-repository"
    source = repository / "src/target.py"
    test_file = repository / "tests/test_target.py"
    source.parent.mkdir(parents=True)
    test_file.parent.mkdir(parents=True)
    source.write_text("def value():\n    return 1\n", encoding="utf-8")
    test_file.write_text(
        "from pathlib import Path\n"
        "namespace = {}\n"
        "source = Path('/workspace/src/target.py')\n"
        "exec(compile(source.read_bytes(), str(source), 'exec'), namespace)\n"
        "\ndef test_value():\n    assert namespace['value']() == 2\n",
        encoding="utf-8",
    )
    original = source.read_bytes()
    source_hash = hashlib.sha256(original).hexdigest()
    replacement = "def value():\n    return 2\n"
    responses = (
        ToolCallResponse(
            MODEL,
            (
                ToolCall(
                    "read-1",
                    "repo_read_text",
                    {"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
                ),
            ),
            FinishReason.TOOL_CALLS,
            TokenUsage(40, 16),
        ),
        ToolCallResponse(
            MODEL,
            (
                ToolCall(
                    "proposal-1",
                    "propose_patch",
                    {
                        "schema_version": 1,
                        "replacements": [
                            {
                                "path": "src/target.py",
                                "operation": "replace_text",
                                "expected_sha256": source_hash,
                                "content": replacement,
                            }
                        ],
                    },
                ),
            ),
            FinishReason.TOOL_CALLS,
            TokenUsage(48, 20),
        ),
    )
    provider = _Provider(responses)
    staging_parent = tmp_path / "owned-workspaces"
    staging_parent.mkdir()

    @asynccontextmanager
    async def provider_factory(_context):
        yield provider

    request = WorkflowRequest(
        repository=repository,
        task="Change value to two.",
        source_path="src/target.py",
        mode="execute",
        provider="openai",
        model=MODEL.model_id,
        max_requests=4,
        max_input_tokens=12000,
        max_output_tokens=4000,
        max_wall_seconds=180,
        max_repairs=1,
        repair_enabled=True,
        allow_verification_feedback=True,
        verification={
            "image": IMAGE,
            "test_paths": ("tests/test_target.py",),
            "context": "rootless",
        },
    )
    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
        ).execute_injected(request, provider_factory=provider_factory)
    )

    if report.verification == "sandbox_unavailable":
        pytest.skip("Approved local image or rootless Docker readiness is unavailable.")
    assert report.staging == "staged"
    assert report.verification == "passed" and report.verified is True, tuple(
        (check.command, check.status, check.exit_code, check.cleanup)
        for check in report.verification_checks
    )
    assert tuple(check.command for check in report.verification_checks) == (
        "python-syntax",
        "pytest",
    )
    assert all(
        check.real_container and check.cleanup == "removed" for check in report.verification_checks
    )
    assert report.provider_request_count == len(provider.requests) == 2
    assert report.repair_enabled is True and report.repair_attempts == 0
    assert report.source_unchanged is True and source.read_bytes() == original
    assert list(staging_parent.iterdir()) == []


def test_injected_two_repairs_reverify_final_candidate_with_rootless_docker(tmp_path):
    repository = tmp_path / "synthetic-repository"
    source = repository / "src/target.py"
    test_file = repository / "tests/test_target.py"
    source.parent.mkdir(parents=True)
    test_file.parent.mkdir(parents=True)
    source.write_text("def value():\n    return 1\n", encoding="utf-8")
    test_file.write_text(
        "from pathlib import Path\n"
        "namespace = {}\n"
        "source = Path('/workspace/src/target.py')\n"
        "exec(compile(source.read_bytes(), str(source), 'exec'), namespace)\n"
        "\ndef test_value():\n    assert namespace['value']() == 2\n",
        encoding="utf-8",
    )
    original = source.read_bytes()
    original_hash = hashlib.sha256(original).hexdigest()
    wrong_one = "def value():\n    return 0\n"
    wrong_one_hash = hashlib.sha256(wrong_one.encode()).hexdigest()
    wrong_two = "def value():\n    return 3\n"
    wrong_two_hash = hashlib.sha256(wrong_two.encode()).hexdigest()
    correct = "def value():\n    return 2\n"

    def proposal(call_id, expected_sha256, content):
        return ToolCallResponse(
            MODEL,
            (
                ToolCall(
                    call_id,
                    "propose_patch",
                    {
                        "schema_version": 1,
                        "replacements": [
                            {
                                "path": "src/target.py",
                                "operation": "replace_text",
                                "expected_sha256": expected_sha256,
                                "content": content,
                            }
                        ],
                    },
                ),
            ),
            FinishReason.TOOL_CALLS,
            TokenUsage(48, 20),
        )

    responses = (
        ToolCallResponse(
            MODEL,
            (
                ToolCall(
                    "read-1",
                    "repo_read_text",
                    {"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
                ),
            ),
            FinishReason.TOOL_CALLS,
            TokenUsage(40, 16),
        ),
        proposal("proposal-1", original_hash, wrong_one),
        proposal("proposal-2", wrong_one_hash, wrong_two),
        proposal("proposal-3", wrong_two_hash, correct),
    )
    provider = _Provider(responses)
    staging_parent = tmp_path / "owned-workspaces"
    staging_parent.mkdir()

    @asynccontextmanager
    async def provider_factory(_context):
        yield provider

    request = WorkflowRequest(
        repository=repository,
        task="Change value to two.",
        source_path="src/target.py",
        mode="execute",
        provider="openai",
        model=MODEL.model_id,
        max_requests=4,
        max_input_tokens=12000,
        max_output_tokens=4000,
        max_wall_seconds=180,
        max_repairs=2,
        repair_enabled=True,
        allow_verification_feedback=True,
        verification={
            "image": IMAGE,
            "test_paths": ("tests/test_target.py",),
            "context": "rootless",
        },
    )
    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
        ).execute_injected(request, provider_factory=provider_factory)
    )

    if report.verification == "sandbox_unavailable":
        pytest.skip("Approved local image or rootless Docker readiness is unavailable.")
    assert report.status == "staged"
    assert report.verification == "passed" and report.verified is True
    assert report.repair_enabled is True and report.repair_attempts == 2
    assert report.provider_request_count == len(provider.requests) == 4
    assert report.usage_status == "known"
    assert report.input_tokens == 184 and report.output_tokens == 76
    assert report.final_candidate_sha256 == hashlib.sha256(correct.encode()).hexdigest()
    assert tuple(check.command for check in report.verification_checks) == (
        "python-syntax",
        "pytest",
    )
    assert all(
        check.real_container and check.cleanup == "removed" for check in report.verification_checks
    )
    repair_user_messages = [
        [message.content for message in request_item.messages if message.role.value == "user"][-1]
        for request_item in provider.requests[2:]
    ]
    assert len(repair_user_messages) == 2
    expected_checks = [
        {
            "check_id": "python-syntax",
            "status": "passed",
            "failure_category": None,
            "exit_code": 0,
            "relative_paths": ["src/target.py"],
        },
        {
            "check_id": "pytest",
            "status": "failed",
            "failure_category": "check_failed",
            "exit_code": 1,
            "relative_paths": ["tests/test_target.py"],
        },
    ]
    for feedback, candidate_hash in zip(
        repair_user_messages, (wrong_one_hash, wrong_two_hash), strict=True
    ):
        assert "INJECTED OUTPUT MUST NOT BE DISCLOSED" not in feedback
        projection = json.loads(feedback.split("verification_feedback_json=", maxsplit=1)[1])
        assert projection == {
            "schema": "safe-verification-v1",
            "candidate_sha256": candidate_hash,
            "checks": expected_checks,
        }
    assert source.read_bytes() == original
    assert report.source_unchanged is True
    assert list(staging_parent.iterdir()) == []


def test_injected_repair_that_still_fails_is_never_reported_verified(tmp_path):
    repository = tmp_path / "synthetic-repository"
    source = repository / "src/target.py"
    test_file = repository / "tests/test_target.py"
    source.parent.mkdir(parents=True)
    test_file.parent.mkdir(parents=True)
    source.write_text("def value():\n    return 1\n", encoding="utf-8")
    test_file.write_text(
        "from pathlib import Path\n"
        "namespace = {}\n"
        "source = Path('/workspace/src/target.py')\n"
        "exec(compile(source.read_bytes(), str(source), 'exec'), namespace)\n"
        "\ndef test_value():\n    assert namespace['value']() == 2\n",
        encoding="utf-8",
    )
    original = source.read_bytes()
    initial_hash = hashlib.sha256(original).hexdigest()
    first_candidate = "def value():\n    return 0\n"
    first_hash = hashlib.sha256(first_candidate.encode()).hexdigest()
    repair_candidate = "def value():\n    return 3\n"
    responses = (
        ToolCallResponse(
            MODEL,
            (
                ToolCall(
                    "read-1",
                    "repo_read_text",
                    {"path": "src/target.py", "max_bytes": 8192, "max_lines": 100},
                ),
            ),
            FinishReason.TOOL_CALLS,
            TokenUsage(40, 16),
        ),
        ToolCallResponse(
            MODEL,
            (
                ToolCall(
                    "proposal-1",
                    "propose_patch",
                    {
                        "schema_version": 1,
                        "replacements": [
                            {
                                "path": "src/target.py",
                                "operation": "replace_text",
                                "expected_sha256": initial_hash,
                                "content": first_candidate,
                            }
                        ],
                    },
                ),
            ),
            FinishReason.TOOL_CALLS,
            TokenUsage(48, 20),
        ),
        ToolCallResponse(
            MODEL,
            (
                ToolCall(
                    "repair-1",
                    "propose_patch",
                    {
                        "schema_version": 1,
                        "replacements": [
                            {
                                "path": "src/target.py",
                                "operation": "replace_text",
                                "expected_sha256": first_hash,
                                "content": repair_candidate,
                            }
                        ],
                    },
                ),
            ),
            FinishReason.TOOL_CALLS,
            TokenUsage(52, 22),
        ),
    )
    provider = _Provider(responses)
    staging_parent = tmp_path / "owned-workspaces"
    staging_parent.mkdir()

    @asynccontextmanager
    async def provider_factory(_context):
        yield provider

    request = WorkflowRequest(
        repository=repository,
        task="Change value to two.",
        source_path="src/target.py",
        mode="execute",
        provider="openai",
        model=MODEL.model_id,
        max_requests=3,
        max_input_tokens=12000,
        max_output_tokens=4000,
        max_wall_seconds=180,
        max_repairs=1,
        repair_enabled=True,
        allow_verification_feedback=True,
        verification={
            "image": IMAGE,
            "test_paths": ("tests/test_target.py",),
            "context": "rootless",
        },
    )
    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
        ).execute_injected(request, provider_factory=provider_factory)
    )

    if report.verification == "sandbox_unavailable":
        pytest.skip("Approved local image or rootless Docker readiness is unavailable.")
    assert report.status == "verification_failed"
    assert report.verification == "failed" and report.verified is False
    assert report.repair_attempts == 1 and report.provider_request_count == 3
    assert report.final_candidate_sha256 == hashlib.sha256(repair_candidate.encode()).hexdigest()
    assert report.verification_checks[-1].status == "failed"
    assert report.container_cleanup == "removed"
    assert source.read_bytes() == original and report.source_unchanged is True
    assert list(staging_parent.iterdir()) == []
