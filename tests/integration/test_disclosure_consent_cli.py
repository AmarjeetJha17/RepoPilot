import json
import re
import socket
from uuid import UUID

import pytest
import typer
from typer.main import get_command
from typer.testing import CliRunner

from repopilot.application.cli_workflow import WorkflowFacade, WorkflowRequest
from repopilot.application.disclosure_consent import (
    ConsentDecision,
    DisclosureGrantAuthority,
    GrantLifecycle,
)
from repopilot.cli import main as cli_main
from repopilot.cli.main import app
from repopilot.sandbox.workspace import WorkspaceManager

runner = CliRunner()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    source = tmp_path / "src/target.py"
    source.parent.mkdir()
    source.write_text("SECRET_FIXTURE_MARKER = 'local-only'\n")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key-do-not-print")

    def forbidden(*_args, **_kwargs):
        pytest.fail("provider, Docker, or network operation was attempted")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    for name in (
        "repopilot.providers.adapters.openai.OpenAIModelProvider",
        "repopilot.providers.adapters.gemini.GeminiModelProvider",
        "repopilot.sandbox.docker_backend.DockerCliBackend",
    ):
        monkeypatch.setattr(name + ".__init__", forbidden)
    return tmp_path


def _args(repo):
    return [
        "run",
        "--repo",
        str(repo),
        "--task",
        "Fix the synthetic target safely",
        "--path",
        "src/target.py",
        "--provider",
        "openai",
        "--model",
        "gpt-test-model",
        "--execute",
        "--json",
    ]


def test_run_command_registers_provider_model_and_budget_options():
    command = get_command(app).commands["run"]
    option_names = {option for parameter in command.params for option in parameter.opts}

    assert {
        "--provider",
        "--model",
        "--max-requests",
        "--max-wall-seconds",
    } <= option_names


def test_run_help_smoke_renders_registered_options_with_forced_color():
    result = runner.invoke(
        app,
        ["run", "--help"],
        env={"NO_COLOR": None, "FORCE_COLOR": "1"},
        color=True,
    )
    assert result.exit_code == 0
    help_text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", result.stdout)
    assert "Usage:" in help_text and "Options" in help_text
    assert "--provider" in help_text and "--model" in help_text
    assert "--max-requests" in help_text and "--max-wall-seconds" in help_text


def test_execute_requires_explicit_provider_and_exact_model(repo):
    result = runner.invoke(
        app,
        [
            "run",
            "--repo",
            str(repo),
            "--task",
            "fix",
            "--path",
            "src/target.py",
            "--execute",
            "--json",
        ],
    )
    assert result.exit_code == 2
    assert json.loads(result.stdout)["reason"] == "invalid_input"
    assert "Traceback" not in result.output and str(repo) not in result.output


def test_non_tty_json_refuses_and_writes_one_document_to_stdout(repo):
    result = runner.invoke(app, _args(repo))
    data = json.loads(result.stdout)
    assert result.exit_code == 3
    assert data["reason"] == "approval_unavailable"
    assert data["consent_status"] == "unavailable"
    assert data["provider_contacted"] is False and data["verification"] == "not_requested"
    assert result.stderr == ""
    assert "SECRET_FIXTURE_MARKER" not in result.output
    assert "test-only-key-do-not-print" not in result.output and str(repo) not in result.output


def test_missing_api_key_does_not_construct_a_provider(repo, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    class Presenter:
        def request(self, _preview):
            return ConsentDecision.APPROVED

    monkeypatch.setattr(cli_main, "RichDisclosureConsent", Presenter)
    result = runner.invoke(app, _args(repo))
    data = json.loads(result.stdout)
    assert result.exit_code == 3
    assert data["reason"] == "execution_unavailable"
    assert data["consent_status"] == "approved"
    assert data["provider_contacted"] is False


def test_symlinked_authorized_source_fails_before_consent(repo, tmp_path):
    source = repo / "src/target.py"
    source.unlink()
    outside = tmp_path / "outside.py"
    outside.write_text("outside source must not be disclosed\n")
    source.symlink_to(outside)
    result = runner.invoke(app, _args(repo))
    data = json.loads(result.stdout)
    assert result.exit_code == 3
    assert data["reason"] == "preflight_failed"
    assert data["consent_status"] == "not_requested"
    assert "outside source" not in result.output and str(tmp_path) not in result.output


def test_source_change_during_consent_invalidates_approval(repo, monkeypatch):
    class Presenter:
        def request(self, _preview):
            (repo / "src/target.py").write_text("changed while consent was open\n")
            return ConsentDecision.APPROVED

    monkeypatch.setattr(cli_main, "RichDisclosureConsent", Presenter)
    result = runner.invoke(app, _args(repo))
    data = json.loads(result.stdout)
    assert result.exit_code == 3
    assert data["reason"] == "consent_invalidated"
    assert data["consent_status"] == "invalidated"


def test_interruption_during_workspace_cleanup_invalidates_issued_grant(repo):
    run_id = UUID("12345678-1234-5678-1234-567812345678")
    authority = DisclosureGrantAuthority(monotonic_clock=lambda: 10.0)

    class InterruptOnExit:
        def __init__(self):
            self.manager = WorkspaceManager()

        def __enter__(self):
            return self.manager

        def __exit__(self, exc_type, exc, traceback):
            self.manager.close()
            raise KeyboardInterrupt

    facade = WorkflowFacade(
        workspace=InterruptOnExit,
        run_id=lambda: run_id,
        consent_presenter=lambda _preview: ConsentDecision.APPROVED,
        grant_authority=authority,
    )
    request = WorkflowRequest(
        repository=repo,
        task="Handle the local synthetic target",
        source_path="src/target.py",
        mode="execute",
        provider="openai",
        model="gpt-test-model",
    )

    with pytest.raises(KeyboardInterrupt):
        facade.prepare(request)

    assert authority.lifecycle(run_id) is GrantLifecycle.INVALIDATED


@pytest.mark.parametrize(
    ("decision", "expected_exit", "expected_reason", "expected_consent"),
    [
        (ConsentDecision.DENIED, 3, "consent_denied", "denied"),
        (ConsentDecision.APPROVED, 3, "execution_unavailable", "approved"),
    ],
)
def test_consent_decision_never_starts_provider_execution(
    repo, monkeypatch, decision, expected_exit, expected_reason, expected_consent
):
    class Presenter:
        def request(self, preview):
            typer.echo("Consent preview on stderr", err=True)
            assert preview.provider == "openai"
            assert preview.source_path == "src/target.py"
            return decision

    monkeypatch.setattr(cli_main, "RichDisclosureConsent", Presenter)
    before = (repo / "src/target.py").read_bytes()
    result = runner.invoke(app, _args(repo))
    data = json.loads(result.stdout)
    assert result.exit_code == expected_exit
    assert data["reason"] == expected_reason
    assert data["consent_status"] == expected_consent
    assert "Consent preview on stderr" in result.stderr
    assert "SECRET_FIXTURE_MARKER" not in result.output
    assert "test-only-key-do-not-print" not in result.output and str(repo) not in result.output
    assert (repo / "src/target.py").read_bytes() == before


def test_interruption_cleans_workspace_and_reports_cancelled(repo, monkeypatch):
    roots = []
    original = WorkspaceManager.prepare

    def prepare(self, source_root):
        handle = original(self, source_root)
        roots.append(handle.staging_root)
        return handle

    class Presenter:
        def request(self, _preview):
            raise KeyboardInterrupt

    monkeypatch.setattr(WorkspaceManager, "prepare", prepare)
    monkeypatch.setattr(cli_main, "RichDisclosureConsent", Presenter)
    result = runner.invoke(app, _args(repo))
    data = json.loads(result.stdout)
    assert result.exit_code == 130
    assert data == {"status": "cancelled", "reason": "interrupted"}
    assert roots and all(not root.exists() for root in roots)
    assert "Traceback" not in result.output and str(repo) not in result.output
    assert (repo / "src/target.py").read_text().startswith("SECRET_FIXTURE_MARKER")


def test_denial_cleans_workspace_without_consuming_approval(repo, monkeypatch):
    roots = []
    original = WorkspaceManager.prepare

    def prepare(self, source_root):
        handle = original(self, source_root)
        roots.append(handle.staging_root)
        return handle

    class Presenter:
        def request(self, _preview):
            return ConsentDecision.DENIED

    monkeypatch.setattr(WorkspaceManager, "prepare", prepare)
    monkeypatch.setattr(cli_main, "RichDisclosureConsent", Presenter)
    result = runner.invoke(app, _args(repo))
    assert result.exit_code == 3
    assert json.loads(result.stdout)["reason"] == "consent_denied"
    assert roots and all(not root.exists() for root in roots)
    assert (repo / "src/target.py").read_text().startswith("SECRET_FIXTURE_MARKER")


def test_consent_interrupt_is_cancelled_with_interrupt_exit_code(repo, monkeypatch):
    class Presenter:
        def request(self, _preview):
            return ConsentDecision.INTERRUPTED

    monkeypatch.setattr(cli_main, "RichDisclosureConsent", Presenter)
    result = runner.invoke(app, _args(repo))
    data = json.loads(result.stdout)
    assert result.exit_code == 130
    assert data["status"] == "cancelled"
    assert data["reason"] == "consent_interrupted"
