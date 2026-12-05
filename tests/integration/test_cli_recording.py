import json
import socket
import sqlite3
from pathlib import Path
from uuid import UUID

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from repopilot.application.run_recording import (
    RecordingResult,
    RecordingStatus,
    RunRecordingService,
)
from repopilot.cli import main as cli_main
from repopilot.cli.main import app
from repopilot.persistence.sqlite_storage import (
    SQLiteRunHistoryRepository,
    StorageConfig,
    StorageOpenResult,
    StorageOpenStatus,
)
from repopilot.sandbox.workspace import WorkspaceManager

runner = CliRunner()


@pytest.fixture
def repository(tmp_path, monkeypatch):
    source_root = tmp_path / "checkout"
    source = source_root / "src/target.py"
    source.parent.mkdir(parents=True)
    source.write_text("SENSITIVE_SOURCE_MARKER = 'never in report'\n")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-provider-secret")

    def forbidden(*_args, **_kwargs):
        pytest.fail("provider, Docker, or network operation was attempted")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    for name in (
        "repopilot.providers.adapters.openai.OpenAIModelProvider",
        "repopilot.providers.adapters.gemini.GeminiModelProvider",
        "repopilot.sandbox.docker_backend.DockerCliBackend",
    ):
        monkeypatch.setattr(name + ".__init__", forbidden)
    return source_root


def _args(repository):
    return [
        "run",
        "--repo",
        str(repository),
        "--task",
        "SENSITIVE_TASK_MARKER",
        "--path",
        "src/target.py",
        "--json",
    ]


def _real_recording_service(database_dir):
    return RunRecordingService(
        storage_config_factory=lambda source: StorageConfig(
            data_dir=database_dir,
            source_repository=source,
        )
    )


def test_run_does_not_construct_recording_service_without_opt_in(repository, monkeypatch):
    implicit_path = repository.parent / "implicit-history"
    monkeypatch.setenv("REPOPILOT_RECORD", "1")
    monkeypatch.setenv("REPOPILOT_DATA_DIR", str(implicit_path))
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: pytest.fail("recording service was constructed without --record"),
    )

    result = runner.invoke(app, _args(repository))

    data = json.loads(result.stdout)
    assert result.exit_code == 0
    assert data["status"] == "dry_run"
    assert "workflow" not in data and "recording" not in data
    assert not implicit_path.exists()


def test_record_opt_in_persists_one_allowlisted_report(repository, tmp_path, monkeypatch):
    database_dir = tmp_path / "outside-repository" / "repopilot"
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: _real_recording_service(database_dir),
    )
    source_before = (repository / "src/target.py").read_bytes()

    result = runner.invoke(app, [*_args(repository), "--record"])

    data = json.loads(result.stdout)
    run_id = UUID(data["workflow"]["run_id"])
    assert result.exit_code == 0
    assert data["workflow"]["status"] == "dry_run"
    assert data["workflow"]["verified"] is False
    assert data["recording"] == {"status": "recorded", "reason": None, "run_id": str(run_id)}
    assert result.stderr == ""
    assert str(repository) not in result.stdout
    assert "SENSITIVE_TASK_MARKER" not in result.stdout
    assert "SENSITIVE_SOURCE_MARKER" not in result.stdout
    assert "test-only-provider-secret" not in result.stdout
    assert (repository / "src/target.py").read_bytes() == source_before

    opened = SQLiteRunHistoryRepository.open_read_only(StorageConfig(database_dir, repository))
    assert opened.repository is not None
    stored = opened.repository.get(run_id)
    assert stored.record is not None
    assert stored.record.run_id == run_id
    assert stored.record.source_path == "src/target.py"
    assert stored.record.input_tokens is None and stored.record.output_tokens is None
    assert stored.record.estimated_cost_usd is None
    assert opened.repository.list_recent(100).records == (stored.record,)
    opened.repository.close()


def test_explicit_recording_ignores_environment_path_and_uses_trusted_default(
    repository, tmp_path, monkeypatch
):
    test_home = tmp_path / "test-home"
    forbidden_env_path = repository / ".repopilot-data"
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: test_home))
    monkeypatch.setenv("REPOPILOT_DATA_DIR", str(forbidden_env_path))
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")

    result = runner.invoke(app, [*_args(repository), "--record"])

    data = json.loads(result.stdout)
    assert result.exit_code == 0
    assert data["recording"]["status"] == "recorded"
    assert (test_home / ".local/share/repopilot/repopilot.db").is_file()
    assert not forbidden_env_path.exists()


def test_invalid_request_with_record_does_not_initialize_storage(repository, monkeypatch):
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: pytest.fail("invalid workflow must not open storage"),
    )

    result = runner.invoke(
        app,
        [
            "run",
            "--repo",
            str(repository),
            "--task",
            "x",
            "--path",
            "../outside.py",
            "--record",
            "--json",
        ],
    )

    data = json.loads(result.stdout)
    assert result.exit_code == 2
    assert data["workflow"]["reason"] == "invalid_input"
    assert data["recording"]["status"] == "not_attempted"
    assert data["recording"]["run_id"] is None


def test_parser_error_with_record_returns_both_outcomes_without_opening_storage(
    repository, monkeypatch
):
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: pytest.fail("parser errors must not open storage"),
    )

    result = runner.invoke(
        app,
        [*_args(repository), "--record", "--unknown-option"],
    )

    data = json.loads(result.stdout)
    assert result.exit_code == 2
    assert data["workflow"]["reason"] == "invalid_input"
    assert data["recording"]["status"] == "not_attempted"


def test_blocked_final_workflow_can_be_recorded(repository, tmp_path, monkeypatch):
    database_dir = tmp_path / "outside-repository" / "repopilot"
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: _real_recording_service(database_dir),
    )

    args = [
        "run",
        "--repo",
        str(repository),
        "--task",
        "SENSITIVE_TASK_MARKER",
        "--path",
        "src/target.py",
        "--provider",
        "openai",
        "--model",
        "gpt-test-model",
        "--execute",
        "--record",
        "--json",
    ]
    result = runner.invoke(app, args)

    data = json.loads(result.stdout)
    assert result.exit_code == 3
    assert data["workflow"]["status"] == "blocked"
    assert data["workflow"]["reason"] == "approval_unavailable"
    assert data["workflow"]["provider_contacted"] is False
    assert data["recording"]["status"] == "recorded"


def test_storage_failure_keeps_workflow_result_and_uses_exit_four(repository, monkeypatch):
    class FailedRecorder:
        def record(self, report, _source):
            return RecordingResult(
                status=RecordingStatus.FAILED,
                reason="unsupported_filesystem",
                run_id=report.run_id,
            )

    monkeypatch.setattr(cli_main, "_recording_service_factory", FailedRecorder)

    result = runner.invoke(app, [*_args(repository), "--record"])

    data = json.loads(result.stdout)
    assert result.exit_code == 4
    assert data["workflow"]["status"] == "dry_run"
    assert data["workflow"]["reason"] == "scope_preview"
    assert data["recording"] == {
        "status": "failed",
        "reason": "unsupported_filesystem",
        "run_id": data["workflow"]["run_id"],
    }


def test_recording_interruption_preserves_final_workflow_and_exit_130(repository, monkeypatch):
    class InterruptedRecorder:
        def record(self, report, _source):
            return RecordingResult(
                status=RecordingStatus.FAILED,
                reason="recording_interrupted",
                run_id=report.run_id,
            )

    monkeypatch.setattr(cli_main, "_recording_service_factory", InterruptedRecorder)

    result = runner.invoke(app, [*_args(repository), "--record"])

    data = json.loads(result.stdout)
    assert result.exit_code == 130
    assert data["workflow"]["status"] == "dry_run"
    assert data["recording"]["reason"] == "recording_interrupted"


def test_invalid_storage_location_fails_without_fallback(repository, monkeypatch):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: _real_recording_service(repository / ".repopilot-data"),
    )

    result = runner.invoke(app, [*_args(repository), "--record"])

    data = json.loads(result.stdout)
    assert result.exit_code == 4
    assert data["workflow"]["status"] == "dry_run"
    assert data["recording"]["status"] == "failed"
    assert data["recording"]["reason"] == "unsafe_storage_path"
    assert not (repository / ".repopilot-data").exists()


def test_unsupported_filesystem_failure_is_reported_without_fallback(
    repository, tmp_path, monkeypatch
):
    database_dir = tmp_path / "outside-repository" / "repopilot"
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "nfs4")
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: _real_recording_service(database_dir),
    )

    result = runner.invoke(app, [*_args(repository), "--record"])

    data = json.loads(result.stdout)
    assert result.exit_code == 4
    assert data["workflow"]["status"] == "dry_run"
    assert data["recording"]["reason"] == "unsupported_filesystem"
    assert not database_dir.exists()


def test_newer_schema_failure_is_reported_without_rebuilding(repository, tmp_path, monkeypatch):
    database_dir = tmp_path / "outside-repository" / "repopilot"
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    storage_config = StorageConfig(database_dir, repository)
    initialized = SQLiteRunHistoryRepository.open_for_write(storage_config)
    assert initialized.repository is not None
    with initialized.repository._engine.begin() as connection:
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='future_revision'")
    initialized.repository.close()
    before = storage_config.database_path.read_bytes()
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: _real_recording_service(database_dir),
    )

    result = runner.invoke(app, [*_args(repository), "--record"])

    data = json.loads(result.stdout)
    assert result.exit_code == 4
    assert data["workflow"]["status"] == "dry_run"
    assert data["recording"]["reason"] == "unknown_revision"
    assert storage_config.database_path.read_bytes() == before


def test_locked_database_produces_bounded_storage_failure(repository, tmp_path, monkeypatch):
    database_dir = tmp_path / "outside-repository" / "repopilot"
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    storage_config = StorageConfig(database_dir, repository, busy_timeout_ms=25)
    initialized = SQLiteRunHistoryRepository.open_for_write(storage_config)
    assert initialized.repository is not None
    initialized.repository.close()
    blocker = sqlite3.connect(storage_config.database_path, timeout=0.025)
    blocker.execute("BEGIN EXCLUSIVE")
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: RunRecordingService(
            storage_config_factory=lambda source: StorageConfig(
                database_dir,
                source,
                busy_timeout_ms=25,
            )
        ),
    )
    try:
        result = runner.invoke(app, [*_args(repository), "--record"])
    finally:
        blocker.rollback()
        blocker.close()

    data = json.loads(result.stdout)
    assert result.exit_code == 4
    assert data["workflow"]["status"] == "dry_run"
    assert data["recording"]["reason"] == "database_locked"


def test_transaction_failure_rolls_back_record_and_keeps_workflow_success(
    repository, tmp_path, monkeypatch
):
    database_dir = tmp_path / "outside-repository" / "repopilot"
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    storage_config = StorageConfig(database_dir, repository)
    opened = SQLiteRunHistoryRepository.open_for_write(storage_config)
    assert opened.repository is not None

    def fail_after_insert(*_args, **_kwargs):
        raise RuntimeError("private SQL and task content")

    from sqlalchemy import event

    event.listen(opened.repository._engine, "after_cursor_execute", fail_after_insert)
    original_opener = SQLiteRunHistoryRepository.open_for_write

    def opener(config):
        if config.data_dir == database_dir:
            return StorageOpenResult(StorageOpenStatus.CURRENT, opened.repository)
        return original_opener(config)

    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: RunRecordingService(
            storage_config_factory=lambda source: StorageConfig(database_dir, source),
            storage_opener=opener,
        ),
    )

    result = runner.invoke(app, [*_args(repository), "--record"])
    data = json.loads(result.stdout)
    event.remove(opened.repository._engine, "after_cursor_execute", fail_after_insert)
    opened.repository.close()

    assert result.exit_code == 4
    assert data["workflow"]["status"] == "dry_run"
    assert data["recording"]["status"] == "failed"
    assert data["recording"]["reason"] == "internal_storage_failure"
    assert "private SQL" not in result.stdout
    readonly = SQLiteRunHistoryRepository.open_read_only(storage_config)
    assert readonly.status is StorageOpenStatus.CURRENT
    assert readonly.repository is not None
    assert readonly.repository.list_recent(100).records == ()
    readonly.repository.close()


def test_interrupted_preflight_is_not_recorded(repository, monkeypatch):
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: pytest.fail("interrupted preflight must not start recording"),
    )
    monkeypatch.setattr(
        WorkspaceManager,
        "prepare",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    result = runner.invoke(app, [*_args(repository), "--record"])

    data = json.loads(result.stdout)
    assert result.exit_code == 130
    assert data["workflow"]["status"] == "cancelled"
    assert data["recording"]["status"] == "not_attempted"


def test_record_option_is_registered_in_run_help():
    root_command = get_command(app)
    run = root_command.get_command(None, "run")

    assert run is not None
    assert "--record" in {option for parameter in run.params for option in parameter.opts}


def test_rich_recording_summary_does_not_change_workflow_truth(repository, tmp_path, monkeypatch):
    database_dir = tmp_path / "outside-repository" / "repopilot"
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    monkeypatch.setattr(
        cli_main,
        "_recording_service_factory",
        lambda: _real_recording_service(database_dir),
    )
    args = _args(repository)[:-1] + ["--record"]

    result = runner.invoke(app, args, env={"NO_COLOR": "1", "COLUMNS": "40"})

    assert result.exit_code == 0
    assert 'status: "dry_run"' in result.stdout
    assert "Recording: recorded" in result.stdout
    assert str(repository) not in result.stdout
    assert "SENSITIVE_TASK_MARKER" not in result.stdout
