from __future__ import annotations

import asyncio
import hashlib
from contextlib import asynccontextmanager
from io import StringIO
from types import SimpleNamespace
from uuid import UUID

import pytest
import typer
from rich.console import Console

from repopilot.agent.contracts import ToolCall
from repopilot.application import cli_workflow
from repopilot.application.cli_workflow import (
    VerificationCheck,
    WorkflowFacade,
    WorkflowRequest,
)
from repopilot.application.disclosure_consent import (
    ConsentDecision,
    DisclosureGrantAuthority,
    GrantLifecycle,
)
from repopilot.cli.main import _display
from repopilot.providers.base import (
    FinishReason,
    ModelIdentifier,
    ProviderPermanentError,
    ProviderTimeoutError,
    TokenUsage,
    ToolCallResponse,
)
from repopilot.providers.mock import MockModelProvider
from repopilot.sandbox.docker_backend import (
    DockerContext,
    DockerReadiness,
    ReadinessReason,
    ReadinessStatus,
)
from repopilot.sandbox.execution import BackendExecution, ContainerSpec
from repopilot.sandbox.workspace import WorkspaceManager
from repopilot.ui.workflow import render_workflow

pytestmark = pytest.mark.integration

MODEL = ModelIdentifier("openai", "gpt-test-model")
PATH = "src/target.py"
BEFORE = "def value():\n    return 1\n"
AFTER = "def value():\n    return 2\n"
RUN_ID = UUID("12345678-1234-5678-1234-567812345678")
IMAGE = "example.invalid/repopilot@sha256:" + "a" * 64


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "repo"
    target = root / PATH
    target.parent.mkdir(parents=True)
    target.write_text(BEFORE, encoding="utf-8")
    return root


def _request(root, **updates):
    values = {
        "repository": root,
        "task": "Change the return value to two.",
        "source_path": PATH,
        "mode": "execute",
        "provider": "openai",
        "model": MODEL.model_id,
        "max_requests": 4,
        "max_input_tokens": 12000,
        "max_output_tokens": 4000,
        "max_wall_seconds": 30,
    }
    return WorkflowRequest(**(values | updates))


def _tool_responses(*, usage=True, read_path=PATH, proposal_path=PATH, expected_hash=None):
    source_hash = expected_hash or hashlib.sha256(BEFORE.encode()).hexdigest()
    read = ToolCallResponse(
        MODEL,
        (
            ToolCall(
                "read-1",
                "repo_read_text",
                {"path": read_path, "max_bytes": 8192, "max_lines": 100},
            ),
        ),
        FinishReason.TOOL_CALLS,
        TokenUsage(100, 40) if usage else None,
    )
    proposal = ToolCallResponse(
        MODEL,
        (
            ToolCall(
                "proposal-1",
                "propose_patch",
                {
                    "schema_version": 1,
                    "replacements": [
                        {
                            "path": proposal_path,
                            "operation": "replace_text",
                            "expected_sha256": source_hash,
                            "content": AFTER,
                        }
                    ],
                },
            ),
        ),
        FinishReason.TOOL_CALLS,
        TokenUsage(120, 60) if usage else None,
    )
    return read, proposal


class _CapturingProvider:
    supports_conversation_continuation = True
    allows_repository_feedback = True

    def __init__(self, provider):
        self.provider = provider
        self.requests = []

    async def next_action(self, request):
        self.requests.append(request)
        return await self.provider.next_action(request)


class _VerificationBackend:
    def __init__(
        self,
        *,
        exit_codes=(0, 0),
        execution_started=True,
        cleanup_ok=True,
        after_execute=None,
        truncated=False,
    ):
        self.exit_codes = list(exit_codes)
        self.execution_started = execution_started
        self.cleanup_ok = cleanup_ok
        self.created = []
        self.executions = []
        self.cleaned = []
        self.after_execute = after_execute
        self.truncated = truncated

    async def create(self, spec: ContainerSpec):
        self.created.append(spec)
        return f"container-{len(self.created)}"

    async def execute(self, container_id: str, max_runtime: float, output_limit: int):
        self.executions.append((container_id, max_runtime, output_limit))
        exit_code = self.exit_codes.pop(0)
        if self.after_execute is not None:
            self.after_execute(len(self.executions))
        return BackendExecution(
            exit_code,
            "private-container-output-marker",
            "",
            truncated=self.truncated,
            real_container=False,
            isolation_inspected=False,
            execution_started=self.execution_started,
            execution_duration_seconds=0.1,
        )

    async def cleanup(self, container_id: str, max_runtime: float):
        self.cleaned.append(container_id)
        return self.cleanup_ok


def _verified_request(
    root, *, image=IMAGE, test_paths=("tests/test_public.py",), max_wall_seconds=30
):
    test_file = root / "tests/test_public.py"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text("def test_public():\n    assert True\n", encoding="utf-8")
    return _request(
        root,
        max_wall_seconds=max_wall_seconds,
        verification={"image": image, "test_paths": test_paths, "context": "rootless"},
    )


def _ready_probe(calls):
    async def probe(config, staging_root, context):
        calls.append((config.image, staging_root, context))
        return DockerReadiness(
            ReadinessStatus.READY,
            ReadinessReason.READY,
            config.image.split("@")[1],
        )

    return probe


def test_authorized_read_continuation_proposal_stages_only_in_owned_workspace(repository, tmp_path):
    source = repository / PATH
    source_before = source.read_bytes()
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    manager = WorkspaceManager(temp_root=staging_parent)
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    provider = _CapturingProvider(MockModelProvider(_tool_responses()))
    factory_contexts = []

    @asynccontextmanager
    async def factory(context):
        factory_contexts.append(context)
        assert authority.lifecycle(context.run_id) is GrantLifecycle.CONSUMED
        yield provider

    facade = WorkflowFacade(
        workspace=lambda: manager,
        run_id=lambda: RUN_ID,
        consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        grant_authority=authority,
    )

    report = asyncio.run(facade.execute_injected(_request(repository), provider_factory=factory))

    assert report.status == "staged"
    assert report.reason == "patch_staged"
    assert report.consent_status == "approved"
    assert report.provider_contacted and report.provider_request_count == 2
    assert report.usage_status == "known"
    assert report.input_tokens == 220 and report.output_tokens == 100
    assert report.staging == "staged" and report.verification == "not_requested"
    assert report.verified is False
    assert report.source_unchanged is True
    assert report.diff_trust == "untrusted_model_generated"
    assert "-    return 1" in report.patch_diff and "+    return 2" in report.patch_diff
    assert source.read_bytes() == source_before
    assert list(staging_parent.iterdir()) == []
    assert authority.lifecycle(RUN_ID) is GrantLifecycle.CONSUMED
    assert len(factory_contexts) == 1
    context = factory_contexts[0]
    assert context.run_id == RUN_ID and context.model == MODEL
    assert context.source_path == PATH
    assert context.source_sha256 == hashlib.sha256(source_before).hexdigest()
    assert len(provider.requests) == 2
    assert all(item.run_id == RUN_ID and item.model == MODEL for item in provider.requests)
    assert provider.requests[0].workspace_binding is context.workspace_binding
    assert tuple(tool["name"] for tool in provider.requests[0].tools) == (
        "repo_read_text",
        "propose_patch",
    )


def test_injected_execution_without_provider_factory_never_prepares_workspace(repository):
    facade = WorkflowFacade(workspace=lambda: pytest.fail("workspace must remain unopened"))

    report = asyncio.run(facade.execute_injected(_request(repository)))

    assert report.status == "blocked" and report.reason == "execution_unavailable"
    assert report.provider_contacted is False


def test_injected_execution_rejects_wall_budget_over_180_before_workspace(repository):
    factory_calls = []

    @asynccontextmanager
    async def factory(_context):
        factory_calls.append(True)
        yield _CapturingProvider(MockModelProvider(()))

    facade = WorkflowFacade(workspace=lambda: pytest.fail("workspace must remain unopened"))
    report = asyncio.run(
        facade.execute_injected(
            _request(repository, max_wall_seconds=181), provider_factory=factory
        )
    )

    assert report.status == "blocked" and report.reason == "execution_unavailable"
    assert not factory_calls and not report.provider_contacted


def test_denied_injected_consent_never_constructs_provider(repository):
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    factory_calls = []

    @asynccontextmanager
    async def factory(_context):
        factory_calls.append(True)
        yield _CapturingProvider(MockModelProvider(()))

    facade = WorkflowFacade(
        run_id=lambda: RUN_ID,
        consent_presenter=lambda _preview: ConsentDecision.DENIED,
        grant_authority=authority,
    )
    report = asyncio.run(facade.execute_injected(_request(repository), provider_factory=factory))

    assert report.reason == "consent_denied" and report.consent_status == "denied"
    assert not factory_calls and authority.lifecycle(RUN_ID) is None


def test_grant_consumption_failure_never_constructs_provider(repository, monkeypatch):
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    factory_calls = []

    def reject_consume(*_args, **_kwargs):
        from repopilot.application.disclosure_consent import ConsentGrantError

        raise ConsentGrantError("consent_invalidated")

    monkeypatch.setattr(authority, "validate_and_consume", reject_consume)

    @asynccontextmanager
    async def factory(_context):
        factory_calls.append(True)
        yield _CapturingProvider(MockModelProvider(()))

    facade = WorkflowFacade(
        run_id=lambda: RUN_ID,
        consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        grant_authority=authority,
    )
    report = asyncio.run(facade.execute_injected(_request(repository), provider_factory=factory))

    assert report.status == "blocked" and report.reason == "consent_invalidated"
    assert not factory_calls and report.provider_contacted is False
    assert authority.lifecycle(RUN_ID) is GrantLifecycle.INVALIDATED


def test_keyboard_interrupt_before_grant_consumption_invalidates_unused_grant(
    repository, tmp_path, monkeypatch
):
    source = repository / PATH
    original = source.read_bytes()
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)
    factory_calls = []

    def interrupt_before_consume(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(authority, "validate_and_consume", interrupt_before_consume)

    @asynccontextmanager
    async def factory(_context):
        factory_calls.append(True)
        yield _CapturingProvider(MockModelProvider(()))

    facade = WorkflowFacade(
        workspace=lambda: WorkspaceManager(temp_root=staging_parent),
        run_id=lambda: RUN_ID,
        consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        grant_authority=authority,
    )

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(facade.execute_injected(_request(repository), provider_factory=factory))

    assert authority.lifecycle(RUN_ID) is GrantLifecycle.INVALIDATED
    assert not factory_calls
    assert source.read_bytes() == original
    assert list(staging_parent.iterdir()) == []


def test_deadline_expiring_during_component_setup_prevents_provider_factory(
    repository, tmp_path, monkeypatch
):
    source = repository / PATH
    original = source.read_bytes()
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    current_time = [0.0]
    original_registry_factory = cli_workflow.create_readonly_tool_registry

    def expire_during_registry_setup(**kwargs):
        current_time[0] = 2.0
        return original_registry_factory(**kwargs)

    monkeypatch.setattr(
        "repopilot.application.cli_workflow.create_readonly_tool_registry",
        expire_during_registry_setup,
    )
    factory_calls = []

    @asynccontextmanager
    async def factory(_context):
        factory_calls.append(True)
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            run_id=lambda: RUN_ID,
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            grant_authority=DisclosureGrantAuthority(monotonic_clock=lambda: 10.0),
            monotonic_clock=lambda: current_time[0],
        ).execute_injected(_request(repository, max_wall_seconds=1), provider_factory=factory)
    )

    assert report.status == "budget_exhausted"
    assert report.failure_code == "wall_time_deadline_exceeded"
    assert report.provider_contacted is False and not factory_calls
    assert report.source_unchanged is True
    assert source.read_bytes() == original and list(staging_parent.iterdir()) == []


def test_missing_provider_usage_never_stages_candidate(repository, tmp_path):
    source = repository / PATH
    original = source.read_bytes()
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    provider = _CapturingProvider(MockModelProvider(_tool_responses(usage=False)))

    @asynccontextmanager
    async def factory(_context):
        yield provider

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        ).execute_injected(_request(repository), provider_factory=factory)
    )

    assert report.status == "budget_exhausted"
    assert report.reason == "usage_unavailable"
    assert report.provider_request_count == 1
    assert report.usage_status == "unknown"
    assert report.input_tokens is None and report.output_tokens is None
    assert report.staging == "not_run" and report.patch_diff is None
    assert source.read_bytes() == original and list(staging_parent.iterdir()) == []
    assert len(provider.requests) == 1


@pytest.mark.parametrize(
    ("call", "expected_reason"),
    [
        (ToolCall("x", "repo_search_literal", {"paths": [PATH], "query": "x"}), "unknown_function"),
        (ToolCall("x", "propose_patch", {}), "malformed_arguments"),
        (
            ToolCall(
                "x",
                "propose_patch",
                {
                    "schema_version": 1,
                    "replacements": [
                        {
                            "path": "src/other.py",
                            "operation": "replace_text",
                            "expected_sha256": hashlib.sha256(BEFORE.encode()).hexdigest(),
                            "content": AFTER,
                        }
                    ],
                },
            ),
            "disallowed_source_path",
        ),
        (
            ToolCall(
                "x",
                "propose_patch",
                {
                    "schema_version": 1,
                    "replacements": [
                        {
                            "path": PATH,
                            "operation": "replace_text",
                            "expected_sha256": "0" * 64,
                            "content": AFTER,
                        }
                    ],
                },
            ),
            "source_changed",
        ),
    ],
)
def test_rejected_tool_or_proposal_never_stages_or_changes_source(
    repository, tmp_path, call, expected_reason
):
    source = repository / PATH
    original = source.read_bytes()
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    response = ToolCallResponse(MODEL, (call,), FinishReason.TOOL_CALLS, TokenUsage(2, 1))
    provider = _CapturingProvider(MockModelProvider((response,)))

    @asynccontextmanager
    async def factory(_context):
        yield provider

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        ).execute_injected(_request(repository), provider_factory=factory)
    )

    assert report.status != "staged"
    assert report.staging != "staged"
    assert report.failure_code == expected_reason
    assert report.source_unchanged is True
    assert report.provider_request_count == len(provider.requests) == 1
    assert source.read_bytes() == original
    assert list(staging_parent.iterdir()) == []


@pytest.mark.parametrize("error", [ProviderPermanentError(), ProviderTimeoutError()])
def test_provider_error_and_timeout_do_not_retry_or_stage(repository, tmp_path, error):
    source = repository / PATH
    original = source.read_bytes()
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    provider = _CapturingProvider(MockModelProvider((error,)))

    @asynccontextmanager
    async def factory(_context):
        yield provider

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        ).execute_injected(_request(repository), provider_factory=factory)
    )

    assert report.status == "provider_failed"
    assert report.provider_contacted is True and report.provider_request_count == 1
    assert report.staging == "not_run" and report.patch_diff is None
    assert len(provider.requests) == 1
    assert source.read_bytes() == original and list(staging_parent.iterdir()) == []


def test_provider_response_with_wrong_model_is_rejected_without_retry(repository, tmp_path):
    source = repository / PATH
    original = source.read_bytes()
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    response = ToolCallResponse(
        ModelIdentifier("openai", "gpt-wrong-model"),
        (
            ToolCall(
                "x",
                "propose_patch",
                {
                    "schema_version": 1,
                    "replacements": [
                        {
                            "path": PATH,
                            "operation": "replace_text",
                            "expected_sha256": hashlib.sha256(BEFORE.encode()).hexdigest(),
                            "content": AFTER,
                        }
                    ],
                },
            ),
        ),
        FinishReason.TOOL_CALLS,
        TokenUsage(2, 1),
    )
    provider = _CapturingProvider(MockModelProvider((response,)))

    @asynccontextmanager
    async def factory(_context):
        yield provider

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        ).execute_injected(_request(repository), provider_factory=factory)
    )

    assert report.status != "staged" and report.staging != "staged"
    assert report.provider_request_count == 1 and len(provider.requests) == 1
    assert source.read_bytes() == original and list(staging_parent.iterdir()) == []


def test_multiple_tool_calls_in_one_response_are_rejected_before_dispatch(repository, tmp_path):
    source = repository / PATH
    original = source.read_bytes()
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    response = ToolCallResponse(
        MODEL,
        (
            ToolCall("read", "repo_read_text", {"path": PATH}),
            ToolCall(
                "proposal",
                "propose_patch",
                {
                    "schema_version": 1,
                    "replacements": [
                        {
                            "path": PATH,
                            "operation": "replace_text",
                            "expected_sha256": hashlib.sha256(BEFORE.encode()).hexdigest(),
                            "content": AFTER,
                        }
                    ],
                },
            ),
        ),
        FinishReason.TOOL_CALLS,
        TokenUsage(2, 1),
    )
    provider = _CapturingProvider(MockModelProvider((response,)))

    @asynccontextmanager
    async def factory(_context):
        yield provider

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        ).execute_injected(_request(repository), provider_factory=factory)
    )

    assert report.status != "staged" and report.staging != "staged"
    assert report.provider_request_count == len(provider.requests) == 1
    assert source.read_bytes() == original and list(staging_parent.iterdir()) == []


def test_explicit_verification_uses_fixed_rootless_checks_but_fake_pass_is_unverified(
    repository, tmp_path
):
    source = repository / PATH
    original = source.read_bytes()
    request = _verified_request(repository, test_paths=("tests/test_public.py",))
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    readiness_calls = []
    backend = _VerificationBackend()

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=_ready_probe(readiness_calls),
            sandbox_backend_factory=lambda context: (
                backend
                if context is DockerContext.ROOTLESS
                else pytest.fail("only rootless context is allowed")
            ),
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.staging == "staged"
    assert report.verification == "incomplete" and report.verified is False
    assert len(report.verification_checks) == 2
    assert tuple(check.command for check in report.verification_checks) == (
        "python-syntax",
        "pytest",
    )
    assert all(
        check.status == "passed" and not check.real_container
        for check in report.verification_checks
    )
    assert len(readiness_calls) == 1 and readiness_calls[0][2] is DockerContext.ROOTLESS
    assert len(backend.created) == len(backend.executions) == len(backend.cleaned) == 2
    assert backend.created[0].argv[0] == backend.created[1].argv[0] == "python"
    assert "/workspace/src/target.py" in backend.created[0].argv
    assert "/workspace/tests/test_public.py" in backend.created[1].argv
    assert "private-container-output-marker" not in report.model_dump_json()
    assert report.source_unchanged is True
    assert source.read_bytes() == original and list(staging_parent.iterdir()) == []


def test_wrong_approved_image_and_missing_approved_digest_stop_before_docker(repository, tmp_path):
    request = _verified_request(repository, image=IMAGE)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    readiness_calls = []
    backend_calls = []

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    def backend_factory(_context):
        backend_calls.append(True)
        return _VerificationBackend()

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image="example.invalid/repopilot@sha256:" + "b" * 64,
            readiness_probe=_ready_probe(readiness_calls),
            sandbox_backend_factory=backend_factory,
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.verification == "sandbox_unavailable" and report.verified is False
    assert report.failure_code == "approved_image_mismatch"
    assert not readiness_calls and not backend_calls
    assert list(staging_parent.iterdir()) == []


def test_missing_approved_image_configuration_never_probes_docker(repository, tmp_path):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    calls = []

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            readiness_probe=lambda *_: calls.append("readiness"),
            sandbox_backend_factory=lambda *_: calls.append("backend"),
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.verification == "sandbox_unavailable" and report.verified is False
    assert report.failure_code == "approved_image_unavailable"
    assert not calls and list(staging_parent.iterdir()) == []


def test_rootless_readiness_failure_stops_before_backend_construction(
    repository, tmp_path, monkeypatch
):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    backend_calls = []

    async def not_ready(config, staging_root, context):
        return DockerReadiness(ReadinessStatus.NOT_READY, ReadinessReason.ROOTFUL)

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=not_ready,
            sandbox_backend_factory=lambda _: backend_calls.append(True),
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.verification == "sandbox_unavailable" and report.verified is False
    assert report.status == "blocked"
    assert report.failure_code == "sandbox_unavailable"
    assert not backend_calls and report.verification_checks == ()
    assert list(staging_parent.iterdir()) == []
    monkeypatch.setattr("repopilot.cli.main.render_workflow", lambda *_args: None)
    with pytest.raises(typer.Exit) as raised:
        _display(lambda: report, as_json=True)
    assert raised.value.exit_code == 3


def test_missing_verification_target_stops_before_readiness(repository, tmp_path):
    request = _verified_request(repository)
    (repository / "tests/test_public.py").unlink()
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    readiness_calls = []

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=_ready_probe(readiness_calls),
            sandbox_backend_factory=lambda _: _VerificationBackend(),
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.verification == "sandbox_unavailable" and report.verified is False
    assert report.failure_code == "verification_target_unavailable"
    assert not readiness_calls and list(staging_parent.iterdir()) == []


def test_symlinked_verification_target_is_not_disclosed_or_verified(repository, tmp_path):
    request = _verified_request(repository)
    external_test = tmp_path / "external-test.py"
    external_test.write_text("def test_external():\n    assert True\n", encoding="utf-8")
    selected_test = repository / "tests/test_public.py"
    selected_test.unlink()
    selected_test.symlink_to(external_test)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    provider_calls = []
    docker_calls = []

    @asynccontextmanager
    async def provider_factory(_context):
        provider_calls.append(True)
        pytest.fail("symlinked verification target must fail preflight")
        yield None

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=lambda *_args: docker_calls.append(True),
            sandbox_backend_factory=lambda *_args: docker_calls.append(True),
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.status == "blocked"
    assert report.failure_code in {"verification_target_unavailable", "workspace_failure"}
    assert report.provider_contacted is False and report.verified is False
    assert provider_calls == docker_calls == []
    assert selected_test.is_symlink() and list(staging_parent.iterdir()) == []


def test_staged_source_changed_during_readiness_never_constructs_sandbox_backend(
    repository, tmp_path
):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    backend_calls = []

    async def mutate_during_readiness(config, root, context):
        del config, context
        (root / PATH).write_text("def value():\n    return 999\n", encoding="utf-8")
        return DockerReadiness(
            ReadinessStatus.READY,
            ReadinessReason.READY,
            IMAGE.split("@")[1],
        )

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=mutate_during_readiness,
            sandbox_backend_factory=lambda _: backend_calls.append(True),
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.staging == "not_run"
    assert report.verification == "incomplete" and report.verified is False
    assert report.status == "blocked"
    assert report.failure_code == "workspace_integrity_failure"
    assert not backend_calls and list(staging_parent.iterdir()) == []


def test_staged_source_changed_during_check_stops_before_second_check(repository, tmp_path):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()

    def mutate_after_first_check(number):
        if number == 1:
            staged_target = backend.created[0].staging_root / PATH
            staged_target.write_text("def value():\n    return 999\n", encoding="utf-8")

    backend = _VerificationBackend(after_execute=mutate_after_first_check)

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=_ready_probe([]),
            sandbox_backend_factory=lambda _: backend,
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.verification == "incomplete" and report.verified is False
    assert report.status == "staging_failed"
    assert len(backend.created) == len(backend.executions) == len(backend.cleaned) == 1
    assert list(staging_parent.iterdir()) == []


def test_failed_verification_collects_complete_check_evidence(
    repository, tmp_path, monkeypatch, capsys
):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    backend = _VerificationBackend(exit_codes=(1, 0))

    provider = _CapturingProvider(MockModelProvider(_tool_responses()))

    @asynccontextmanager
    async def provider_factory(_context):
        yield provider

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=_ready_probe([]),
            sandbox_backend_factory=lambda _: backend,
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.verification == "failed" and report.verified is False
    assert report.status == "verification_failed"
    assert report.reason == report.failure_code == "command_failure_evidence_incomplete"
    assert len(report.verification_checks) == 2
    assert tuple(item.command for item in report.verification_checks) == (
        "python-syntax",
        "pytest",
    )
    assert backend.created[0].argv[0] == "python"
    assert len(backend.created) == len(backend.executions) == len(backend.cleaned) == 2
    assert len(provider.requests) == report.provider_request_count == 2
    assert list(staging_parent.iterdir()) == []

    monkeypatch.setattr("repopilot.cli.main.render_workflow", lambda *_args: None)
    with pytest.raises(typer.Exit) as raised:
        _display(lambda: report, as_json=True)
    assert raised.value.exit_code == 1

    render_workflow(report, as_json=True)
    json_output = capsys.readouterr().out
    assert f'"status":"{report.status}"' in json_output
    assert f'"reason":"{report.reason}"' in json_output

    rich_output = StringIO()
    monkeypatch.setattr(
        "repopilot.ui.workflow.Console",
        lambda: Console(file=rich_output, width=100, no_color=True),
    )
    render_workflow(report, as_json=False)
    assert f'"{report.status}"' in rich_output.getvalue()
    assert f'"{report.reason}"' in rich_output.getvalue()


def test_deadline_expired_by_readiness_prevents_backend_construction(repository, tmp_path):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    clock = [0.0]
    backend_calls = []

    async def readiness(config, root, context):
        clock[0] = 30.0
        return DockerReadiness(ReadinessStatus.READY, ReadinessReason.READY, IMAGE.split("@")[1])

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            monotonic_clock=lambda: clock[0],
            approved_verification_image=IMAGE,
            readiness_probe=readiness,
            sandbox_backend_factory=lambda _: backend_calls.append(True),
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.status == "budget_exhausted"
    assert report.failure_code == "wall_time_deadline_exceeded"
    assert report.verification == "timed_out" and report.verified is False
    assert not backend_calls and list(staging_parent.iterdir()) == []


def test_preprovider_readiness_timeout_uses_local_readiness_reason(repository, tmp_path):
    request = _verified_request(repository, max_wall_seconds=180)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    provider_calls = []
    backend_calls = []

    async def readiness_timeout(*_args):
        raise TimeoutError

    @asynccontextmanager
    async def provider_factory(_context):
        provider_calls.append(True)
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=readiness_timeout,
            sandbox_backend_factory=lambda *_: backend_calls.append(True),
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.status == "blocked"
    assert report.verification == "sandbox_unavailable"
    assert report.reason == report.failure_code == "readiness_timeout"
    assert report.provider_contacted is False and report.verified is False
    assert provider_calls == backend_calls == []
    assert list(staging_parent.iterdir()) == []


def test_deadline_expired_before_first_check_does_not_construct_execution(repository, tmp_path):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    clock = [0.0]
    backend = _VerificationBackend()

    def backend_factory(_context):
        clock[0] = 30.0
        return backend

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            monotonic_clock=lambda: clock[0],
            approved_verification_image=IMAGE,
            readiness_probe=_ready_probe([]),
            sandbox_backend_factory=backend_factory,
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.verification == "timed_out" and report.verified is False
    assert report.failure_code == "wall_time_deadline_exceeded"
    assert backend.created == backend.executions == backend.cleaned == []


def test_deadline_expiring_during_first_check_stops_before_second_check(repository, tmp_path):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    clock = [0.0]
    backend = _VerificationBackend(after_execute=lambda _number: clock.__setitem__(0, 30.0))

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            monotonic_clock=lambda: clock[0],
            approved_verification_image=IMAGE,
            readiness_probe=_ready_probe([]),
            sandbox_backend_factory=lambda _: backend,
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.status == "budget_exhausted"
    assert report.verification == "timed_out" and report.verified is False
    assert len(report.verification_checks) == 1
    assert len(backend.created) == len(backend.executions) == len(backend.cleaned) == 1
    assert list(staging_parent.iterdir()) == []


def test_deadline_expiring_at_final_evidence_decision_overrides_pass(
    repository, tmp_path, monkeypatch
):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    clock = [0.0]
    backend = _VerificationBackend()

    async def complete_candidate(_self, *_args, **_kwargs):
        return SimpleNamespace(candidate_count=0)

    def build_completed_report(report_factory, _request, _result):
        clock[0] = 30.0
        image_digest = IMAGE.split("@", maxsplit=1)[1]
        checks = tuple(
            VerificationCheck(
                command=command,
                candidate_sha256="e" * 64,
                status="passed",
                exit_code=0,
                duration_seconds=0.1,
                cleanup="removed",
                real_container=True,
                isolation_inspected=True,
                image_digest=image_digest,
                workspace_sha256="c" * 64,
                container_created=True,
                execution_started=True,
            )
            for command in ("python-syntax", "pytest")
        )
        return report_factory(
            "staged",
            "verification_passed",
            staging="staged",
            verification="passed",
            verified=True,
            source_unchanged=True,
            verification_checks=checks,
            final_candidate_sha256="e" * 64,
            container_cleanup="removed",
            warnings=("diff_truncated",),
        )

    monkeypatch.setattr(
        "repopilot.application.cli_workflow.RepairLoopOrchestrator.run",
        complete_candidate,
    )
    monkeypatch.setattr(
        "repopilot.application.cli_workflow._repair_workflow_report",
        build_completed_report,
    )

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            monotonic_clock=lambda: clock[0],
            approved_verification_image=IMAGE,
            readiness_probe=_ready_probe([]),
            sandbox_backend_factory=lambda _: backend,
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.status == "budget_exhausted"
    assert report.failure_code == "wall_time_deadline_exceeded"
    assert report.verification == "timed_out" and report.verified is False
    assert all(check.status == "passed" for check in report.verification_checks)
    assert report.final_candidate_sha256 == "e" * 64
    assert backend.created == backend.executions == backend.cleaned == []
    assert list(staging_parent.iterdir()) == []


def test_deadline_expiry_during_provider_session_cleanup_prevents_success_report(
    repository, tmp_path
):
    source = repository / PATH
    original = source.read_bytes()
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    clock = [0.0]

    @asynccontextmanager
    async def provider_factory(_context):
        try:
            yield _CapturingProvider(MockModelProvider(_tool_responses()))
        finally:
            clock[0] = 30.0

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            monotonic_clock=lambda: clock[0],
        ).execute_injected(
            _request(repository, max_wall_seconds=30), provider_factory=provider_factory
        )
    )

    assert report.status == "budget_exhausted"
    assert report.failure_code == "wall_time_deadline_exceeded"
    assert report.staging == "staged" and report.verification == "not_requested"
    assert report.verified is False
    assert source.read_bytes() == original and list(staging_parent.iterdir()) == []


@pytest.mark.parametrize(
    ("backend_options", "expected_verification", "expected_reason"),
    [
        ({"cleanup_ok": False}, "incomplete", "cleanup_failed"),
        ({"truncated": True}, "incomplete", "resource_limit"),
    ],
)
def test_incomplete_cleanup_or_truncated_output_never_verifies(
    repository, tmp_path, backend_options, expected_verification, expected_reason
):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    backend = _VerificationBackend(**backend_options)

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=_ready_probe([]),
            sandbox_backend_factory=lambda _: backend,
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.verification == expected_verification and report.verified is False
    assert report.status in {"verification_failed", "staging_failed"}
    assert report.status != "staged"
    assert report.reason == report.failure_code == expected_reason
    assert len(report.verification_checks) == 1
    assert len(backend.created) == len(backend.cleaned) == 1
    assert list(staging_parent.iterdir()) == []
    with pytest.raises(typer.Exit) as raised:
        _display(lambda: report, as_json=True)
    assert raised.value.exit_code == 1


def test_cancellation_during_sandbox_execution_cleans_container_and_reports_cancelled(
    repository, tmp_path
):
    request = _verified_request(repository)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    execution_started = asyncio.Event()

    class BlockingBackend(_VerificationBackend):
        async def execute(self, container_id: str, max_runtime: float, output_limit: int):
            self.executions.append((container_id, max_runtime, output_limit))
            execution_started.set()
            await asyncio.Event().wait()

    backend = BlockingBackend()

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    facade = WorkflowFacade(
        workspace=lambda: WorkspaceManager(temp_root=staging_parent),
        consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        approved_verification_image=IMAGE,
        readiness_probe=_ready_probe([]),
        sandbox_backend_factory=lambda _: backend,
    )

    async def run_and_cancel():
        task = asyncio.create_task(
            facade.execute_injected(request, provider_factory=provider_factory)
        )
        await asyncio.wait_for(execution_started.wait(), timeout=5)
        task.cancel()
        return await task

    report = asyncio.run(run_and_cancel())

    assert report.status == "cancelled"
    assert report.verification == "cancelled" and report.verified is False
    assert backend.cleaned == ["container-1"]
    assert list(staging_parent.iterdir()) == []


def test_readiness_local_timeout_is_not_misreported_as_run_deadline(repository, tmp_path):
    request = _verified_request(repository, max_wall_seconds=180)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    backend_calls = []

    async def readiness_timeout(*_args):
        raise TimeoutError

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=readiness_timeout,
            sandbox_backend_factory=lambda *_: backend_calls.append(True),
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.status == "blocked"
    assert report.verification == "sandbox_unavailable"
    assert report.reason == report.failure_code == "readiness_timeout"
    assert report.verified is False
    assert backend_calls == [] and list(staging_parent.iterdir()) == []


def test_deadline_expiry_during_readiness_remains_wall_time_timeout(repository, tmp_path):
    request = _verified_request(repository, max_wall_seconds=30)
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    clock = [0.0]
    backend_calls = []

    async def readiness_timeout(*_args):
        clock[0] = 30.0
        raise TimeoutError

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            monotonic_clock=lambda: clock[0],
            approved_verification_image=IMAGE,
            readiness_probe=readiness_timeout,
            sandbox_backend_factory=lambda *_: backend_calls.append(True),
        ).execute_injected(request, provider_factory=provider_factory)
    )

    assert report.status == "budget_exhausted"
    assert report.verification == "timed_out"
    assert report.reason == report.failure_code == "wall_time_deadline_exceeded"
    assert report.verified is False
    assert backend_calls == [] and list(staging_parent.iterdir()) == []


def test_not_requested_verification_never_probes_or_constructs_docker(repository, tmp_path):
    staging_parent = tmp_path / "owned-stage"
    staging_parent.mkdir()
    calls = []

    @asynccontextmanager
    async def provider_factory(_context):
        yield _CapturingProvider(MockModelProvider(_tool_responses()))

    report = asyncio.run(
        WorkflowFacade(
            workspace=lambda: WorkspaceManager(temp_root=staging_parent),
            consent_presenter=lambda _preview: ConsentDecision.APPROVED,
            approved_verification_image=IMAGE,
            readiness_probe=lambda *_: calls.append("readiness"),
            sandbox_backend_factory=lambda *_: calls.append("backend"),
        ).execute_injected(_request(repository), provider_factory=provider_factory)
    )

    assert report.verification == "not_requested" and report.verified is False
    assert not calls and list(staging_parent.iterdir()) == []
