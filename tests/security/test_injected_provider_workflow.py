from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest

from repopilot.application.cli_workflow import WorkflowFacade, WorkflowRequest
from repopilot.application.disclosure_consent import ConsentDecision
from repopilot.providers.base import FinishReason, ModelIdentifier, TextResponse, TokenUsage
from repopilot.sandbox.workspace import WorkspaceManager

pytestmark = pytest.mark.security


def test_injected_execution_never_constructs_sdk_docker_or_opens_network(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    source = root / "src/target.py"
    source.parent.mkdir(parents=True)
    source.write_text("def value():\n    return 1\n", encoding="utf-8")
    owned_workspace_root = tmp_path / "owned"
    owned_workspace_root.mkdir()

    def forbidden(*_args, **_kwargs):
        pytest.fail("SDK, Docker, or network constructor used by the injected workflow")

    for path in (
        "repopilot.providers.adapters.openai.OpenAIModelProvider.__init__",
        "repopilot.providers.adapters.gemini.GeminiModelProvider.__init__",
        "repopilot.sandbox.docker_backend.DockerCliBackend.__init__",
    ):
        monkeypatch.setattr(path, forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)

    class TranscriptProvider:
        supports_conversation_continuation = True
        allows_repository_feedback = True

        async def next_action(self, _request):
            return TextResponse(
                ModelIdentifier("openai", "gpt-test-model"),
                "raw-provider-transcript-marker",
                FinishReason.STOP,
                TokenUsage(1, 1),
            )

    @asynccontextmanager
    async def factory(_context):
        yield TranscriptProvider()

    request = WorkflowRequest(
        repository=root,
        task="private-task-marker",
        source_path="src/target.py",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
    )
    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=owned_workspace_root),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        ).execute_injected(request, provider_factory=factory)
    )

    serialized = report.model_dump_json()
    assert report.status == "provider_failed"
    assert report.provider_request_count == 1
    assert "raw-provider-transcript-marker" not in serialized
    assert "private-task-marker" not in serialized
    assert str(root) not in serialized
    assert report.verified is False and report.verification == "not_requested"


def test_unapproved_verification_image_never_constructs_provider_or_docker(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "src/target.py").write_text("def value():\n    return 1\n", encoding="utf-8")
    (root / "tests/test_target.py").write_text(
        "def test_value():\n    assert True\n", encoding="utf-8"
    )
    workspace_root = tmp_path / "workspaces"
    workspace_root.mkdir()
    provider_calls = []
    docker_calls = []

    @asynccontextmanager
    async def provider_factory(_context):
        provider_calls.append(True)
        pytest.fail("unapproved image must block before provider construction")
        yield None

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=workspace_root),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image="example.invalid/repopilot@sha256:" + "a" * 64,
            readiness_probe=lambda *_args: pytest.fail("unapproved image must not probe Docker"),
            sandbox_backend_factory=lambda *_args: docker_calls.append(True),
        ).execute_injected(
            WorkflowRequest(
                repository=root,
                task="Change the value.",
                source_path="src/target.py",
                mode="execute",
                provider="openai",
                model="gpt-test-model",
                verification={
                    "image": "example.invalid/repopilot@sha256:" + "b" * 64,
                    "test_paths": ("tests/test_target.py",),
                    "context": "rootless",
                },
            ),
            provider_factory=provider_factory,
        )
    )

    assert report.status == "blocked" and report.failure_code == "approved_image_mismatch"
    assert report.verification == "sandbox_unavailable" and report.verified is False
    assert provider_calls == docker_calls == []


def test_production_prepare_keeps_repair_enabled_execution_blocked(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "src/target.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "tests/test_target.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    workspace_root = tmp_path / "workspaces"
    workspace_root.mkdir()
    image = "example.invalid/repopilot@sha256:" + "a" * 64

    request = WorkflowRequest(
        repository=root,
        task="Change the value.",
        source_path="src/target.py",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
        max_requests=3,
        max_repairs=1,
        repair_enabled=True,
        allow_verification_feedback=True,
        verification={
            "image": image,
            "test_paths": ("tests/test_target.py",),
            "context": "rootless",
        },
    )
    report = WorkflowFacade(
        workspace=lambda: WorkspaceManager(temp_root=workspace_root),
        consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        approved_verification_image=image,
    ).prepare(request)

    assert report.status == "blocked"
    assert report.reason == "execution_unavailable"
    assert report.provider_contacted is False
    assert report.repair_attempts == 0
