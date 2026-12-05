import json
import socket
from uuid import UUID

import pytest
from typer.testing import CliRunner

from repopilot.application.run_recording import RunRecordingService
from repopilot.cli import main as cli_main
from repopilot.cli.main import app
from repopilot.persistence.sqlite_storage import (
    SQLiteRunHistoryRepository,
    StorageConfig,
)


def test_explicit_recording_cannot_enable_provider_or_source_writes(tmp_path, monkeypatch):
    repository = tmp_path / "checkout"
    source = repository / "src/target.py"
    source.parent.mkdir(parents=True)
    source.write_text("SECURITY_SOURCE_MARKER = 'never disclosed'\n")
    source_before = source.read_bytes()
    database_dir = tmp_path / "private-data" / "repopilot"
    monkeypatch.setenv("OPENAI_API_KEY", "SECURITY_PROVIDER_SECRET")
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")

    def forbidden(*_args, **_kwargs):
        pytest.fail("provider, Docker, or external network access was attempted")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(
        "repopilot.providers.adapters.openai.OpenAIModelProvider.__init__", forbidden
    )
    monkeypatch.setattr(
        "repopilot.providers.adapters.gemini.GeminiModelProvider.__init__", forbidden
    )
    monkeypatch.setattr("repopilot.sandbox.docker_backend.DockerCliBackend.__init__", forbidden)
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: RunRecordingService(
            storage_config_factory=lambda source_root: StorageConfig(database_dir, source_root)
        ),
    )

    result = CliRunner().invoke(
        app,
        [
            "run",
            "--repo",
            str(repository),
            "--task",
            "SECURITY_TASK_MARKER",
            "--path",
            "src/target.py",
            "--execute",
            "--provider",
            "openai",
            "--model",
            "gpt-test-model",
            "--record",
            "--json",
        ],
    )

    report = json.loads(result.stdout)
    assert result.exit_code == 3
    assert report["workflow"]["status"] == "blocked"
    assert report["workflow"]["provider_contacted"] is False
    assert report["recording"]["status"] == "recorded"
    assert "SECURITY_TASK_MARKER" not in result.stdout
    assert "SECURITY_SOURCE_MARKER" not in result.stdout
    assert "SECURITY_PROVIDER_SECRET" not in result.stdout
    assert str(repository) not in result.stdout
    assert source.read_bytes() == source_before

    opened = SQLiteRunHistoryRepository.open_read_only(StorageConfig(database_dir, repository))
    assert opened.repository is not None
    record = opened.repository.get(UUID(report["recording"]["run_id"]))
    assert record.record is not None and record.record.status == "blocked"
    assert record.record.provider == "openai" and record.record.provider_contacted is False
    with opened.repository._engine.connect() as connection:
        tables = set(
            connection.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).scalars()
        )
    assert tables == {"alembic_version", "runs"}
    opened.repository.close()
