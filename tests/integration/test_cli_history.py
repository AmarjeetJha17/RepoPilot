from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from repopilot.application.cli_workflow import WorkflowReport
from repopilot.application.run_history import RunHistoryReader
from repopilot.cli import main as cli_main
from repopilot.cli.main import app
from repopilot.persistence.run_history import RunRecord, project_workflow_report
from repopilot.persistence.sqlite_storage import (
    SQLiteRunHistoryRepository,
    StorageConfig,
)

runner = CliRunner()


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    (root / "src").mkdir(parents=True)
    (root / "src/target.py").write_text("SAFE_SOURCE_MARKER = True\n")
    return root


def _record(run_id: UUID, second: int, *, status: str = "dry_run"):
    report = WorkflowReport(
        max_requests=2,
        max_input_tokens=500,
        max_output_tokens=200,
        max_repairs=0,
        max_wall_seconds=30,
        run_id=run_id,
        repository_identity="sha256:" + "a" * 64,
        task_sha256="b" * 64,
        mode="dry_run",
        status=status,
        reason="scope_preview" if status == "dry_run" else "blocked",
        source_path="src/target.py",
        provider="openai",
        model="gpt-test-model",
    )
    return project_workflow_report(
        report,
        recorded_at=datetime(2026, 12, 4, 12, 0, tzinfo=UTC) + timedelta(seconds=second),
    )


def _create_database(source: Path, data_dir: Path, records=()):
    opened = SQLiteRunHistoryRepository.open_for_write(StorageConfig(data_dir, source))
    assert opened.repository is not None, opened.status
    for record in records:
        assert opened.repository.insert(record).record == record
    opened.repository.close()


def _updated_record(record: RunRecord, **updates: object) -> RunRecord:
    values = record.model_dump(mode="python")
    values.update(updates)
    return RunRecord.model_validate(values)


def _reader(data_dir: Path, source: Path):
    return RunHistoryReader(
        storage_config_factory=lambda: StorageConfig(data_dir, source),
    )


def _snapshot(directory: Path):
    return {
        item.name: (
            item.stat().st_mode,
            item.stat().st_size,
            item.stat().st_mtime_ns,
            item.read_bytes(),
        )
        for item in directory.iterdir()
        if item.is_file()
    }


def test_history_and_show_help_are_registered():
    root_command = get_command(app)
    history = root_command.get_command(None, "history")
    show = root_command.get_command(None, "show")

    assert history is not None
    assert {option for parameter in history.params for option in parameter.opts} >= {
        "--limit",
        "--json",
    }
    assert show is not None
    assert any(parameter.name == "run_id" and parameter.required for parameter in show.params)
    assert "--json" in {option for parameter in show.params for option in parameter.opts}


def test_history_cancellation_returns_130_without_storage_details(monkeypatch):
    class InterruptedReader:
        def history(self, _limit):
            raise KeyboardInterrupt

    monkeypatch.setattr(cli_main, "_history_reader_factory", InterruptedReader)

    result = runner.invoke(app, ["history", "--json"])

    assert result.exit_code == 130
    payload = json.loads(result.stdout)
    assert payload["status"] == "cancelled"
    assert "exception" not in result.stdout


def test_history_json_is_newest_first_and_does_not_modify_database(source, tmp_path, monkeypatch):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    lower = _record(UUID("10000000-0000-4000-8000-000000000001"), 1)
    same_time_low = _record(UUID("20000000-0000-4000-8000-000000000001"), 2, status="blocked")
    same_time_high = _updated_record(
        _record(UUID("30000000-0000-4000-8000-000000000001"), 2),
        status="staged",
        reason="staged",
        staging="staged",
        verification="incomplete",
    )
    verified = _updated_record(
        _record(UUID("40000000-0000-4000-8000-000000000001"), 3),
        mode="execute",
        status="staged",
        reason="verification_passed",
        staging="staged",
        verification="passed",
        verified=True,
        provider_contacted=True,
        provider_request_count=1,
        usage_status="known",
        input_tokens=10,
        output_tokens=5,
        source_unchanged=True,
        final_candidate_sha256="c" * 64,
        container_cleanup="removed",
    )
    failed = _updated_record(
        _record(UUID("50000000-0000-4000-8000-000000000001"), 1),
        mode="execute",
        status="provider_failed",
        reason="provider_failure",
        provider_contacted=True,
        provider_request_count=1,
        usage_status="unknown",
    )
    _create_database(
        source,
        data_dir,
        (lower, same_time_low, same_time_high, verified, failed),
    )
    before = _snapshot(data_dir)
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    result = runner.invoke(app, ["history", "--limit", "10", "--json"])

    payload = json.loads(result.stdout)
    assert result.exit_code == 0
    assert payload["status"] == "listed"
    assert [row["run_id"] for row in payload["records"]] == [
        str(verified.run_id),
        str(same_time_high.run_id),
        str(same_time_low.run_id),
        str(failed.run_id),
        str(lower.run_id),
    ]
    assert payload["records"][0]["provider"] == "openai"
    assert payload["records"][0]["provider_contacted"] is True
    assert payload["records"][2]["provider_contacted"] is False
    assert payload["records"][2]["input_tokens"] is None
    assert payload["records"][0]["estimated_cost_usd"] is None
    assert {row["status"] for row in payload["records"]} == {
        "dry_run",
        "blocked",
        "provider_failed",
        "staged",
    }
    assert payload["records"][0]["verification"] == "passed"
    assert payload["records"][0]["verified"] is True
    assert str(source) not in result.stdout
    assert "SAFE_SOURCE_MARKER" not in result.stdout
    assert _snapshot(data_dir) == before
    assert {path.name for path in data_dir.iterdir()} == {"repopilot.db"}


def test_history_default_limit_and_maximum_limit_are_bounded(source, tmp_path, monkeypatch):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    records = tuple(_record(UUID(int=index + 100), index) for index in range(105))
    _create_database(source, data_dir, records)
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    default = runner.invoke(app, ["history", "--json"])
    maximum = runner.invoke(app, ["history", "--limit", "100", "--json"])

    assert json.loads(default.stdout)["requested_limit"] == 10
    assert len(json.loads(default.stdout)["records"]) == 10
    assert json.loads(maximum.stdout)["requested_limit"] == 100
    assert len(json.loads(maximum.stdout)["records"]) == 100


def test_show_json_returns_exact_record_without_reconstructing_grant(source, tmp_path, monkeypatch):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    record = _record(uuid4(), 1)
    _create_database(source, data_dir, (record,))
    before = _snapshot(data_dir)
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    result = runner.invoke(app, ["show", str(record.run_id), "--json"])

    payload = json.loads(result.stdout)
    assert result.exit_code == 0
    assert payload["status"] == "found"
    assert payload["record"]["run_id"] == str(record.run_id)
    assert set(payload["record"]) == set(RunRecord.model_fields)
    assert payload["record"]["verification"] == "not_requested"
    assert payload["record"]["verified"] is False
    assert payload["record"]["source_unchanged"] is None
    assert "grant" not in result.stdout.casefold()
    assert str(source) not in result.stdout
    assert _snapshot(data_dir) == before


def test_missing_database_is_successful_empty_history_and_creates_nothing(
    source, tmp_path, monkeypatch
):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    result = runner.invoke(app, ["history", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "operation": "history",
        "status": "database_missing",
        "run_id": None,
        "record": None,
        "records": [],
        "requested_limit": 10,
    }
    assert not data_dir.exists()


def test_default_history_ignores_environment_storage_override(source, tmp_path, monkeypatch):
    home = tmp_path / "isolated-home"
    forbidden = source / ".repopilot-data"
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
    monkeypatch.setenv("REPOPILOT_DATA_DIR", str(forbidden))
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")

    result = runner.invoke(app, ["history", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["status"] == "database_missing"
    assert not (home / ".local/share/repopilot").exists()
    assert not forbidden.exists()


def test_empty_existing_database_is_distinct_from_missing_database(source, tmp_path, monkeypatch):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    _create_database(source, data_dir)
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    result = runner.invoke(app, ["history", "--json"])

    payload = json.loads(result.stdout)
    assert result.exit_code == 0
    assert payload["status"] == "listed"
    assert payload["records"] == []


def test_invalid_limits_and_uuid_do_not_open_sqlite(source, tmp_path, monkeypatch):
    config_dir = tmp_path / "private" / "repopilot"
    monkeypatch.setattr(
        cli_main,
        "_history_reader_factory",
        lambda: RunHistoryReader(
            storage_config_factory=lambda: StorageConfig(config_dir, source),
            storage_opener=lambda _config: pytest.fail("invalid input must not open SQLite"),
        ),
    )

    low = runner.invoke(app, ["history", "--limit", "0", "--json"])
    high = runner.invoke(app, ["history", "--limit", "101", "--json"])
    invalid_id = runner.invoke(app, ["show", "not-a-uuid", "--json"])
    invalid_limit_type = runner.invoke(app, ["history", "--limit", "secret-value", "--json"])

    assert low.exit_code == 2 and json.loads(low.stdout)["status"] == "invalid_limit"
    assert high.exit_code == 2 and json.loads(high.stdout)["status"] == "invalid_limit"
    assert invalid_id.exit_code == 2 and json.loads(invalid_id.stdout)["status"] == "invalid_uuid"
    assert invalid_limit_type.exit_code == 2
    assert json.loads(invalid_limit_type.stdout)["status"] == "invalid_limit"
    assert not config_dir.exists()


def test_show_unknown_uuid_returns_stable_not_found(source, tmp_path, monkeypatch):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    _create_database(source, data_dir)
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    result = runner.invoke(app, ["show", str(UUID(int=99)), "--json"])

    assert result.exit_code == 5
    assert json.loads(result.stdout)["status"] == "not_found"


def test_show_without_database_is_not_found_and_does_not_initialize_storage(
    source, tmp_path, monkeypatch
):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    result = runner.invoke(app, ["show", str(UUID(int=100)), "--json"])

    assert result.exit_code == 5
    assert json.loads(result.stdout)["status"] == "database_missing"
    assert not data_dir.exists()


def test_corrupt_database_fails_closed_without_mutation(source, tmp_path, monkeypatch):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    data_dir.mkdir(mode=0o700, parents=True)
    database = data_dir / "repopilot.db"
    database.write_bytes(b"not a sqlite database")
    database.chmod(0o600)
    before = _snapshot(data_dir)
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    result = runner.invoke(app, ["history", "--json"])

    assert result.exit_code == 4
    assert json.loads(result.stdout)["status"] == "corrupt_database"
    assert _snapshot(data_dir) == before


@pytest.mark.parametrize(
    ("setup", "expected"),
    [
        ("locked_sidecar", "database_locked"),
        ("unsupported_filesystem", "unsupported_filesystem"),
        ("unsafe_permissions", "unsafe_storage"),
        ("database_read_only", "unsafe_storage"),
        ("database_symlink", "unsafe_storage"),
        ("parent_symlink", "unsafe_storage"),
        ("unsupported_schema", "unsupported_schema"),
    ],
)
def test_storage_failures_are_distinct_and_reads_do_not_repair(
    source, tmp_path, monkeypatch, setup, expected
):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    if setup in {
        "locked_sidecar",
        "unsafe_permissions",
        "database_read_only",
        "database_symlink",
        "unsupported_schema",
    }:
        record = _record(UUID(int=200), 1)
        _create_database(source, data_dir, (record,))
    if setup == "locked_sidecar":
        sidecar = data_dir / "repopilot.db-journal"
        sidecar.write_bytes(b"stale journal")
        sidecar.chmod(0o600)
    elif setup == "unsafe_permissions":
        data_dir.chmod(0o755)
    elif setup == "database_read_only":
        (data_dir / "repopilot.db").chmod(0o400)
    elif setup == "database_symlink":
        original = data_dir / "original.db"
        (data_dir / "repopilot.db").rename(original)
        (data_dir / "repopilot.db").symlink_to(original)
    elif setup == "parent_symlink":
        actual_parent = tmp_path / "actual"
        actual_parent.mkdir(mode=0o700)
        data_dir.parent.symlink_to(actual_parent, target_is_directory=True)
    elif setup == "unsupported_schema":
        with sqlite3.connect(data_dir / "repopilot.db") as connection:
            connection.execute("CREATE TABLE unexpected(value TEXT)")
    elif setup == "unsupported_filesystem":
        monkeypatch.setattr(
            "repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "nfs4"
        )
    before = _snapshot(data_dir) if data_dir.exists() else None
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    result = runner.invoke(app, ["history", "--json"])

    assert result.exit_code == 4
    assert json.loads(result.stdout)["status"] == expected
    if before is not None:
        assert _snapshot(data_dir) == before
    if setup == "unsupported_filesystem":
        assert not data_dir.exists()


def test_read_only_history_never_runs_migrations(source, tmp_path, monkeypatch):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    _create_database(source, data_dir)
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))
    monkeypatch.setattr(
        "repopilot.persistence.sqlite_storage.SQLiteRunHistoryRepository.open_for_write",
        lambda *_args, **_kwargs: pytest.fail("history must never use write mode"),
    )
    monkeypatch.setattr(
        "repopilot.persistence.sqlite_storage.command.upgrade",
        lambda *_args, **_kwargs: pytest.fail("read-only history must not run migrations"),
    )

    result = runner.invoke(app, ["history", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["records"] == []


def test_malformed_database_row_is_reported_without_rendering_stored_control_text(
    source, tmp_path, monkeypatch
):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    record = _record(UUID(int=987), 1)
    _create_database(source, data_dir, (record,))
    injected = "gpt-[red]" + chr(27) + "[31mPRIVATE_ROW_MARKER"
    with sqlite3.connect(data_dir / "repopilot.db") as connection:
        connection.execute("PRAGMA ignore_check_constraints = ON")
        connection.execute(
            "UPDATE runs SET model = ? WHERE run_id = ?",
            (injected, str(record.run_id)),
        )
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    result = runner.invoke(app, ["history", "--json"])
    show_result = runner.invoke(app, ["show", str(record.run_id), "--json"])

    assert result.exit_code == 4
    assert json.loads(result.stdout)["status"] == "corrupt_database"
    assert "PRIVATE_ROW_MARKER" not in result.stdout
    assert chr(27) not in result.stdout
    assert show_result.exit_code == 4
    assert json.loads(show_result.stdout)["status"] == "corrupt_database"
    assert "PRIVATE_ROW_MARKER" not in show_result.stdout
    assert chr(27) not in show_result.stdout


def test_rich_output_is_no_color_safe_and_does_not_render_markup(source, tmp_path, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")
    data_dir = tmp_path / "private" / "repopilot"
    record = _record(uuid4(), 1)
    _create_database(source, data_dir, (record,))
    monkeypatch.setattr(cli_main, "_history_reader_factory", lambda: _reader(data_dir, source))

    result = runner.invoke(app, ["history"], terminal_width=24)

    assert result.exit_code == 0
    assert "dry_run" in result.stdout
    assert "openai" in result.stdout
    assert "selected" in result.stdout
    assert "unknown" in result.stdout
    assert "\x1b" not in result.stdout
