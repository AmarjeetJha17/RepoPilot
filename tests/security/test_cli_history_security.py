from __future__ import annotations

import json
import socket
from datetime import UTC, datetime
from uuid import UUID

import pytest
from typer.testing import CliRunner

from repopilot.application.cli_workflow import WorkflowReport
from repopilot.application.run_history import RunHistoryReader
from repopilot.cli import main as cli_main
from repopilot.cli.main import app
from repopilot.persistence.run_history import project_workflow_report
from repopilot.persistence.sqlite_storage import SQLiteRunHistoryRepository, StorageConfig


def test_history_and_show_are_read_only_and_never_construct_execution_clients(
    tmp_path, monkeypatch
):
    source = tmp_path / "checkout"
    source_file = source / "src/target.py"
    source_file.parent.mkdir(parents=True)
    source_file.write_text("PRIVATE_SOURCE_SENTINEL = 'not for output'\n")
    source_before = source_file.read_bytes()
    data_dir = tmp_path / "private-data" / "repopilot"
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")

    report = WorkflowReport(
        max_requests=2,
        max_input_tokens=500,
        max_output_tokens=200,
        max_repairs=0,
        max_wall_seconds=30,
        run_id=UUID("40000000-0000-4000-8000-000000000001"),
        repository_identity=None,
        task_sha256="a" * 64,
        mode="dry_run",
        status="dry_run",
        reason="scope_preview",
        source_path="src/target.py",
        provider=None,
        model=None,
    )
    opened = SQLiteRunHistoryRepository.open_for_write(StorageConfig(data_dir, source))
    assert opened.repository is not None
    record = project_workflow_report(report, recorded_at=datetime.now(UTC))
    assert opened.repository.insert(record).record == record
    opened.repository.close()
    before = {
        item.name: (
            item.stat().st_mode,
            item.stat().st_size,
            item.stat().st_mtime_ns,
            item.read_bytes(),
        )
        for item in data_dir.iterdir()
    }
    monkeypatch.setenv("OPENAI_API_KEY", "SYNTHETIC_PROVIDER_SECRET")

    def forbidden(*_args, **_kwargs):
        pytest.fail("history/show must not contact providers, Docker, or the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    for target in (
        "repopilot.providers.adapters.openai.OpenAIModelProvider",
        "repopilot.providers.adapters.gemini.GeminiModelProvider",
        "repopilot.sandbox.docker_backend.DockerCliBackend",
    ):
        monkeypatch.setattr(target + ".__init__", forbidden)
    monkeypatch.setattr(
        cli_main,
        "_history_reader_factory",
        lambda: RunHistoryReader(storage_config_factory=lambda: StorageConfig(data_dir, source)),
    )

    history = CliRunner().invoke(app, ["history", "--json"])
    show = CliRunner().invoke(app, ["show", str(record.run_id), "--json"])

    assert history.exit_code == 0 and json.loads(history.stdout)["status"] == "listed"
    assert show.exit_code == 0 and json.loads(show.stdout)["status"] == "found"
    for output in (history.stdout, show.stdout):
        assert "SYNTHETIC_PROVIDER_SECRET" not in output
        assert "PRIVATE_SOURCE_SENTINEL" not in output
        assert str(source) not in output
    assert source_file.read_bytes() == source_before
    after = {
        item.name: (
            item.stat().st_mode,
            item.stat().st_size,
            item.stat().st_mtime_ns,
            item.read_bytes(),
        )
        for item in data_dir.iterdir()
    }
    assert after == before
    assert {item.name for item in data_dir.iterdir()} == {"repopilot.db"}
