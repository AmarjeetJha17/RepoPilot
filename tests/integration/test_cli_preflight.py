import json
import socket

import pytest
from typer.testing import CliRunner

from repopilot.cli.main import app
from repopilot.sandbox.workspace import WorkspaceManager

runner = CliRunner()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/foo.py").write_text("private_fixture_marker")
    (tmp_path / "test_foo.py").touch()
    monkeypatch.setenv("OPENAI_API_KEY", "private_fixture_marker")

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected external operation")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    for name in (
        "repopilot.providers.adapters.openai.OpenAIModelProvider",
        "repopilot.providers.adapters.gemini.GeminiModelProvider",
        "repopilot.sandbox.docker_backend.DockerCliBackend",
    ):
        monkeypatch.setattr(name + ".__init__", forbidden)
    return tmp_path


@pytest.mark.parametrize("command", ["inspect", "run"])
def test_help(command):
    assert runner.invoke(app, [command, "--help"]).exit_code == 0


def test_inspection(repo):
    args = ["inspect", "--repo", str(repo)]
    result = runner.invoke(app, [*args, "--json"])
    data = json.loads(result.stdout)
    assert result.exit_code == 0 and data["python_files"] == ["src/foo.py", "test_foo.py"]
    assert data["test_files"] == ["test_foo.py"] and data["git_head"] is None
    rich = runner.invoke(app, args, env={"NO_COLOR": "1", "COLUMNS": "40"})
    assert "inspected" in rich.stdout and "src/foo.py" in rich.stdout
    for output in (rich.stdout, result.stdout):
        assert (
            str(repo) not in output
            and "private_fixture_marker" not in output
            and "\x1b" not in output
        )


def test_default_and_explicit(repo):
    args = [
        "run",
        "--repo",
        str(repo),
        "--task",
        "private_fixture_marker",
        "--path",
        "src/foo.py",
        "--json",
    ]
    reports = []
    for extra in ([], ["--dry-run"]):
        result = runner.invoke(app, args + extra)
        data = json.loads(result.stdout)
        assert (
            result.exit_code == 0
            and not data["verified"]
            and data["verification"] == "not_requested"
        )
        assert "private_fixture_marker" not in result.stdout
        del data["run_id"]
        reports.append(data)
    assert reports[0] == reports[1]
    assert (repo / "src/foo.py").read_text() == "private_fixture_marker"


@pytest.mark.parametrize(
    ("path", "code"),
    [("../x.py", 2), ("src/secret.py", 2), ("src/missing.py", 3), ("src/link.py", 3)],
)
def test_invalid_scope(repo, path, code):
    if "link" in path:
        (repo / path).symlink_to(repo / "test_foo.py")
    result = runner.invoke(
        app, ["run", "--repo", str(repo), "--task", "x", "--path", path, "--json"]
    )
    assert result.exit_code == code and json.loads(result.stdout)["status"] == "blocked"


def test_execute_requires_explicit_provider_and_model(repo):
    result = runner.invoke(
        app,
        ["run", "--repo", str(repo), "--task", "x", "--path", "src/x.py", "--json", "--execute"],
    )
    assert result.exit_code == 2 and json.loads(result.stdout)["reason"] == "invalid_input"


@pytest.mark.parametrize(
    ("error", "code"), [(RuntimeError("private_fixture_marker"), 1), (KeyboardInterrupt(), 130)]
)
def test_cleanup_during_inspection(repo, monkeypatch, error, code):
    roots = []

    def stop(self, handle):
        roots.append(handle.staging_root)
        raise error

    monkeypatch.setattr(WorkspaceManager, "read_access", stop)
    result = runner.invoke(app, ["inspect", "--repo", str(repo), "--json"])
    assert result.exit_code == code and roots and not roots[0].exists()
    assert "private_fixture_marker" not in result.stdout and "Traceback" not in result.stdout


def test_parser_error_is_safe(repo):
    result = runner.invoke(
        app, ["inspect", "--repo", str(repo), "--json", "private_fixture_marker"]
    )
    assert result.exit_code == 2 and json.loads(result.stdout)["reason"] == "invalid_input"
    assert "private_fixture_marker" not in result.output
