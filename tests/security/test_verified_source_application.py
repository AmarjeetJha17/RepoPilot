"""Security boundaries for the application-only verified source writer."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from typer.main import get_command

from repopilot.application.source_application import SourceApplicationStatus
from repopilot.cli.main import app
from repopilot.sandbox.docker_backend import DockerCliBackend
from repopilot.tools.readonly import create_readonly_tool_registry
from tests.integration.test_verified_source_application import _application

pytestmark = pytest.mark.security


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
    return names


def test_cli_and_model_tool_registry_do_not_expose_source_application() -> None:
    commands = get_command(app).commands
    assert not {"apply", "source-apply", "apply-source"}.intersection(commands)
    assert {"run", "inspect", "history", "show"}.issubset(commands)
    assert all("apply" not in name.casefold() for name in create_readonly_tool_registry().names)

    repo_root = Path(__file__).resolve().parents[2]
    cli_imports = _imported_modules(repo_root / "src/repopilot/cli/main.py")
    assert "repopilot.application.verified_source_application" not in cli_imports
    assert "repopilot.application.source_writer" not in cli_imports


def test_application_service_imports_no_cli_provider_persistence_or_command_runner() -> None:
    module = Path(__file__).resolve().parents[2] / (
        "src/repopilot/application/verified_source_application.py"
    )
    imports = _imported_modules(module)
    forbidden_prefixes = (
        "repopilot.cli",
        "repopilot.providers",
        "repopilot.persistence",
        "repopilot.tools",
    )
    assert not any(
        imported.startswith(forbidden) for imported in imports for forbidden in forbidden_prefixes
    )
    assert not {"subprocess", "os.system", "sqlite3", "git"}.intersection(imports)


def test_application_service_uses_only_precompleted_verification_and_never_runs_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _application(tmp_path)
    source, target, manager, handle, _, _, _, proposal, staged, result, service, *_ = values

    def reject_docker(*_args, **_kwargs):
        raise AssertionError("application service must not invoke Docker")

    monkeypatch.setattr(DockerCliBackend, "create", reject_docker)
    monkeypatch.setattr(DockerCliBackend, "execute", reject_docker)
    monkeypatch.setattr(DockerCliBackend, "cleanup", reject_docker)
    try:
        report = service.apply_verified_candidate(
            operation_id="no-docker-from-application-service",
            proposal=proposal,
            staging_result=staged,
            verification_result=result,
        )

        assert report.status is SourceApplicationStatus.APPLIED_CONFIRMED
        assert target.read_bytes() == b"VALUE = 2\n"
        assert str(source) not in report.model_dump_json()
    finally:
        manager.cleanup(handle)


@pytest.mark.parametrize(
    "relative_path",
    ["README.md", "PRD.md", "ARCHITECTURE.md", "SECURITY.md", "TESTING.md"],
)
def test_phase_592_docs_keep_application_unreleased_and_application_only(
    relative_path: str,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    document = re.sub(
        r"\s+", " ", (repo_root / relative_path).read_text(encoding="utf-8").casefold()
    )
    assert "phase 5.9.2" in document
    assert "production cli source application remains unavailable" in document
    assert "synthetic" in document
