from __future__ import annotations

import asyncio
import hashlib
from contextlib import asynccontextmanager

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
from repopilot.sandbox.docker_backend import DockerReadiness, ReadinessReason, ReadinessStatus
from repopilot.sandbox.execution import BackendExecution
from repopilot.sandbox.workspace import WorkspaceManager

IMAGE = (
    "amarjeet04/repopilot-verifier@"
    "sha256:03e2dd7896e0a87f4c8599e7ec0b906518d72f78f387b61c92fcce16ea29f9d3"
)
MODEL = ModelIdentifier("openai", "gpt-test-model")


class _Backend:
    def __init__(self, *, fails_pytest: bool) -> None:
        self.specs = {}
        self.fails_pytest = fails_pytest
        self.cleaned = []

    async def create(self, spec):
        identifier = f"container-{len(self.specs)}"
        self.specs[identifier] = spec
        return identifier

    async def execute(self, container_id, max_runtime, output_limit):
        spec = self.specs[container_id]
        is_pytest = "pytest" in spec.argv
        failed = is_pytest and self.fails_pytest
        return BackendExecution(
            1 if failed else 0,
            "INJECTED OUTPUT MUST NOT BE DISCLOSED" if failed else "",
            "",
            real_container=False,
            isolation_inspected=False,
            execution_started=True,
            execution_duration_seconds=0.01,
        )

    async def cleanup(self, container_id, max_runtime):
        self.cleaned.append(container_id)
        return True


class _Provider:
    supports_conversation_continuation = True
    allows_repository_feedback = True

    def __init__(self, responses):
        self.delegate = MockModelProvider(responses)
        self.requests = []

    async def next_action(self, request):
        self.requests.append(request)
        return await self.delegate.next_action(request)


def _responses(source_sha256: str, replacement: str):
    return (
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
                                "expected_sha256": source_sha256,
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


def _request(repository, *, repair_enabled: bool):
    return WorkflowRequest(
        repository=repository,
        task="Change value to two.",
        source_path="src/target.py",
        mode="execute",
        provider="openai",
        model=MODEL.model_id,
        max_requests=3 if repair_enabled else 2,
        max_repairs=1 if repair_enabled else 0,
        repair_enabled=repair_enabled,
        allow_verification_feedback=repair_enabled,
        verification={
            "image": IMAGE,
            "test_paths": ("tests/test_target.py",),
            "context": "rootless",
        },
    )


def _repository(tmp_path):
    repository = tmp_path / "repo"
    (repository / "src").mkdir(parents=True)
    (repository / "tests").mkdir()
    source = repository / "src/target.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    (repository / "tests/test_target.py").write_text(
        "def test_public_target():\n    assert True\n", encoding="utf-8"
    )
    return repository, source, source.read_bytes()


def test_fake_backend_pass_never_produces_verified_workflow_result(tmp_path):
    repository, source, original = _repository(tmp_path)
    staging_parent = tmp_path / "owned-workspaces"
    staging_parent.mkdir()
    provider = _Provider(_responses(hashlib.sha256(original).hexdigest(), "VALUE = 2\n"))
    backend = _Backend(fails_pytest=False)

    @asynccontextmanager
    async def provider_factory(context):
        assert context.max_repairs == 0
        assert context.allow_verification_feedback is False
        yield provider

    async def readiness(_config, _root, _context):
        return DockerReadiness(
            ReadinessStatus.READY,
            ReadinessReason.READY,
            IMAGE.split("@", maxsplit=1)[1],
        )

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=readiness,
            sandbox_backend_factory=lambda _context: backend,
        ).execute_injected(
            _request(repository, repair_enabled=False), provider_factory=provider_factory
        )
    )

    assert report.provider_request_count == 2
    assert report.staging == "staged"
    assert report.verification == "incomplete"
    assert report.verified is False
    assert report.repair_attempts == 0
    assert report.final_candidate_sha256 == hashlib.sha256(b"VALUE = 2\n").hexdigest()
    assert report.source_unchanged is True and source.read_bytes() == original
    assert len(backend.cleaned) == 2


def test_failed_fake_check_does_not_send_repair_feedback_to_provider(tmp_path):
    repository, source, original = _repository(tmp_path)
    staging_parent = tmp_path / "owned-workspaces"
    staging_parent.mkdir()
    provider = _Provider(_responses(hashlib.sha256(original).hexdigest(), "VALUE = 2\n"))
    backend = _Backend(fails_pytest=True)

    @asynccontextmanager
    async def provider_factory(context):
        assert context.max_repairs == 1
        assert context.allow_verification_feedback is True
        yield provider

    async def readiness(_config, _root, _context):
        return DockerReadiness(
            ReadinessStatus.READY,
            ReadinessReason.READY,
            IMAGE.split("@", maxsplit=1)[1],
        )

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda preview: (
                ConsentDecision.APPROVED
                if preview.verification_feedback_contract == "safe-verification-v1"
                else ConsentDecision.DENIED
            ),
            approved_verification_image=IMAGE,
            readiness_probe=readiness,
            sandbox_backend_factory=lambda _context: backend,
        ).execute_injected(
            _request(repository, repair_enabled=True), provider_factory=provider_factory
        )
    )

    assert report.provider_request_count == len(provider.requests) == 2
    assert report.repair_attempts == 0
    assert report.verified is False
    assert all(
        "INJECTED OUTPUT MUST NOT BE DISCLOSED" not in message.content
        for request in provider.requests
        for message in request.messages
    )
    assert source.read_bytes() == original
    assert list(staging_parent.iterdir()) == []
