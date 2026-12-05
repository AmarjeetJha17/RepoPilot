import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier
from time import monotonic
from uuid import UUID

import pytest
from sqlalchemy import event

import repopilot.persistence.sqlite_storage as sqlite_storage
from repopilot.application.cli_workflow import WorkflowReport
from repopilot.persistence.run_history import RunRecord, project_workflow_report
from repopilot.persistence.sqlite_storage import (
    SQLiteRunHistoryRepository,
    StorageConfig,
    StorageOpenStatus,
)


def _record(run_id: str, recorded_at: datetime):
    report = WorkflowReport(
        max_requests=2,
        max_input_tokens=500,
        max_output_tokens=200,
        max_repairs=0,
        max_wall_seconds=30,
        run_id=UUID(run_id),
        repository_identity="sha256:" + "a" * 64,
        task_sha256="b" * 64,
        mode="dry_run",
        status="dry_run",
        reason="scope_preview",
        source_path="src/target.py",
        provider=None,
        model=None,
    )
    return project_workflow_report(report, recorded_at=recorded_at)


def _config(tmp_path: Path) -> StorageConfig:
    repository_root = tmp_path / "source"
    repository_root.mkdir(exist_ok=True)
    return StorageConfig(
        data_dir=tmp_path / "private-data" / "repopilot",
        source_repository=repository_root,
    )


@pytest.fixture(autouse=True)
def allow_test_filesystem(monkeypatch):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")


def test_initialization_migrates_fresh_database_and_reopens_current_schema(tmp_path):
    config = _config(tmp_path)

    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.status is StorageOpenStatus.INITIALIZED
    assert opened.repository is not None
    opened.repository.close()

    reopened = SQLiteRunHistoryRepository.open_for_write(config)
    assert reopened.status is StorageOpenStatus.CURRENT
    assert reopened.repository is not None
    reopened.repository.close()

    assert config.data_dir.stat().st_mode & 0o777 == 0o700
    assert config.database_path.stat().st_mode & 0o777 == 0o600


def test_insert_get_and_newest_first_list_are_persisted(tmp_path):
    config = _config(tmp_path)
    source_before = tuple(config.source_repository.iterdir())
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    repository = opened.repository
    older = _record("10000000-0000-4000-8000-000000000001", datetime(2026, 1, 1, tzinfo=UTC))
    newer = _record("20000000-0000-4000-8000-000000000001", datetime(2026, 1, 2, tzinfo=UTC))

    assert repository.insert(older).status.value == "record_inserted"
    assert repository.insert(newer).status.value == "record_inserted"
    assert repository.get(older.run_id).record == older
    assert tuple(item.run_id for item in repository.list_recent(1).records) == (newer.run_id,)
    assert tuple(item.run_id for item in repository.list_recent(2).records) == (
        newer.run_id,
        older.run_id,
    )
    with repository._engine.connect() as connection:
        tables = set(
            connection.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).scalars()
        )
        columns = {
            item["name"]
            for item in connection.exec_driver_sql("PRAGMA table_info(runs)").mappings()
        }
    assert tables == {"alembic_version", "runs"}
    assert columns == set(RunRecord.model_fields)
    assert "task_sha256" not in columns
    assert "task_text" not in columns
    assert "source_content" not in columns
    assert "diff" not in columns
    repository.close()
    assert tuple(config.source_repository.iterdir()) == source_before


def test_duplicate_uuid_is_rejected_without_replacing_original_record(tmp_path):
    opened = SQLiteRunHistoryRepository.open_for_write(_config(tmp_path))
    assert opened.repository is not None
    repository = opened.repository
    run_id = "30000000-0000-4000-8000-000000000001"
    original = _record(run_id, datetime(2026, 1, 1, tzinfo=UTC))
    replacement = _record(run_id, datetime(2026, 1, 2, tzinfo=UTC))

    assert repository.insert(original).status.value == "record_inserted"
    assert repository.insert(replacement).status.value == "duplicate_run_id"
    assert repository.get(original.run_id).record == original
    repository.close()


def test_get_rejects_non_uuid_argument_without_sql_access(tmp_path):
    opened = SQLiteRunHistoryRepository.open_for_write(_config(tmp_path))
    assert opened.repository is not None

    result = opened.repository.get("not-a-uuid")

    assert result.status.value == "invalid_record"
    opened.repository.close()


def test_failed_insert_transaction_leaves_no_partial_row(tmp_path):
    opened = SQLiteRunHistoryRepository.open_for_write(_config(tmp_path))
    assert opened.repository is not None
    repository = opened.repository
    record = _record("40000000-0000-4000-8000-000000000001", datetime.now(UTC))

    def fail_after_insert(*_args, **_kwargs):
        raise RuntimeError("injected transaction failure")

    event.listen(repository._engine, "after_cursor_execute", fail_after_insert)
    result = repository.insert(record)
    event.remove(repository._engine, "after_cursor_execute", fail_after_insert)

    assert result.status.value == "internal_storage_failure"
    assert repository.get(record.run_id).status.value == "not_found"
    repository.close()


def test_read_only_open_does_not_create_database_or_sidecars(tmp_path):
    config = _config(tmp_path)
    created = SQLiteRunHistoryRepository.open_for_write(config)
    assert created.repository is not None
    created.repository.close()
    before = {
        item.name: (item.stat().st_mode, item.stat().st_size, item.stat().st_mtime_ns)
        for item in config.data_dir.iterdir()
    }

    opened = SQLiteRunHistoryRepository.open_read_only(config)
    assert opened.status is StorageOpenStatus.CURRENT
    assert opened.repository is not None
    assert (
        opened.repository.insert(
            _record("50000000-0000-4000-8000-000000000001", datetime.now(UTC))
        ).status.value
        == "read_only"
    )
    opened.repository.close()

    after = {
        item.name: (item.stat().st_mode, item.stat().st_size, item.stat().st_mtime_ns)
        for item in config.data_dir.iterdir()
    }
    assert after == before
    assert not (config.data_dir / "repopilot.db-wal").exists()
    assert not (config.data_dir / "repopilot.db-shm").exists()


def test_read_only_missing_database_does_not_create_directory(tmp_path):
    config = _config(tmp_path)
    data_parent = config.data_dir.parent

    opened = SQLiteRunHistoryRepository.open_read_only(config)

    assert opened.status is StorageOpenStatus.DATABASE_MISSING
    assert opened.repository is None
    assert not data_parent.exists()


def test_read_only_rejects_missing_migration_metadata_without_mutation(tmp_path):
    config = _config(tmp_path)
    config.data_dir.mkdir(mode=0o700, parents=True)
    config.database_path.write_bytes(b"")
    config.database_path.chmod(0o600)
    before = config.database_path.stat().st_mtime_ns

    opened = SQLiteRunHistoryRepository.open_read_only(config)

    assert opened.status is StorageOpenStatus.MISSING_MIGRATION_METADATA
    assert config.database_path.stat().st_mtime_ns == before


def test_read_only_rejects_wal_database_without_sidecar_or_file_mutation(tmp_path):
    config = _config(tmp_path)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    with opened.repository._engine.connect() as connection:
        connection.exec_driver_sql("PRAGMA journal_mode=WAL")
    opened.repository.close()
    before = {
        item.name: (item.read_bytes(), item.stat().st_mode, item.stat().st_mtime_ns)
        for item in config.data_dir.iterdir()
        if item.is_file()
    }

    result = SQLiteRunHistoryRepository.open_read_only(config)

    after = {
        item.name: (item.read_bytes(), item.stat().st_mode, item.stat().st_mtime_ns)
        for item in config.data_dir.iterdir()
        if item.is_file()
    }
    assert result.status is StorageOpenStatus.UNSUPPORTED_SCHEMA
    assert result.repository is None
    assert after == before


@pytest.mark.parametrize("contents", [b"not a sqlite database", b"SQLite format 3\x00truncated"])
def test_corrupt_or_truncated_database_is_not_recreated(tmp_path, contents):
    config = _config(tmp_path)
    config.data_dir.mkdir(mode=0o700, parents=True)
    config.database_path.write_bytes(contents)
    config.database_path.chmod(0o600)
    before = config.database_path.read_bytes()

    opened = SQLiteRunHistoryRepository.open_for_write(config)

    assert opened.status is StorageOpenStatus.CORRUPT_DATABASE
    assert config.database_path.read_bytes() == before


def test_future_alembic_revision_is_rejected_without_migration(tmp_path):
    config = _config(tmp_path)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    repository = opened.repository
    with repository._engine.begin() as connection:
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='future_rev'")
    repository.close()
    before = config.database_path.read_bytes()

    reopened = SQLiteRunHistoryRepository.open_for_write(config)

    assert reopened.status is StorageOpenStatus.UNKNOWN_REVISION
    assert config.database_path.read_bytes() == before


def test_failed_initial_migration_removes_only_resources_created_by_attempt(tmp_path, monkeypatch):
    config = _config(tmp_path)

    def interrupt(config, _revision):
        connection = config.attributes["connection"]
        connection.exec_driver_sql("CREATE TABLE interrupted_migration(value INTEGER)")
        raise RuntimeError("injected migration interruption")

    with monkeypatch.context() as patch:
        patch.setattr("repopilot.persistence.sqlite_storage.command.upgrade", interrupt)
        first = SQLiteRunHistoryRepository.open_for_write(config)
    assert first.status.value == "migration_failed"
    assert not config.database_path.exists()
    assert not config.data_dir.exists()
    assert not config.data_dir.parent.exists()

    second = SQLiteRunHistoryRepository.open_for_write(config)

    assert second.status is StorageOpenStatus.INITIALIZED
    assert second.repository is not None
    second.repository.close()


def test_uncertain_engine_disposal_preserves_new_database_and_reports_unavailable(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    original_engine_for_fd = sqlite_storage._engine_for_fd
    database_descriptors = []

    def fail_dispose():
        raise OSError("synthetic dispose failure")

    def fail_migration(_engine):
        raise RuntimeError("synthetic migration failure")

    def engine_with_uncertain_dispose(database_fd, busy_timeout_ms, *, read_only):
        engine = original_engine_for_fd(database_fd, busy_timeout_ms, read_only=read_only)
        database_descriptors.append(database_fd)
        monkeypatch.setattr(engine, "dispose", fail_dispose)
        return engine

    monkeypatch.setattr(sqlite_storage, "_engine_for_fd", engine_with_uncertain_dispose)
    monkeypatch.setattr(sqlite_storage, "_run_initial_migration", fail_migration)

    result = SQLiteRunHistoryRepository.open_for_write(config)

    assert result.status is StorageOpenStatus.STORAGE_UNAVAILABLE
    assert config.database_path.is_file()
    assert config.database_path.read_bytes() == b""
    assert config.data_dir.exists()
    assert database_descriptors
    with pytest.raises(OSError):
        os.fstat(database_descriptors[0])


def test_modified_schema_is_rejected_without_repair(tmp_path):
    config = _config(tmp_path)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    with opened.repository._engine.begin() as connection:
        connection.exec_driver_sql("ALTER TABLE runs ADD COLUMN unexpected TEXT")
    opened.repository.close()
    before = config.database_path.read_bytes()

    result = SQLiteRunHistoryRepository.open_for_write(config)

    assert result.status is StorageOpenStatus.UNSUPPORTED_SCHEMA
    assert config.database_path.read_bytes() == before


def test_concurrent_writers_commit_distinct_records(tmp_path):
    opened = SQLiteRunHistoryRepository.open_for_write(_config(tmp_path))
    assert opened.repository is not None
    repository = opened.repository
    records = tuple(
        _record(f"70000000-0000-4000-8000-{number:012x}", datetime.now(UTC))
        for number in range(1, 9)
    )

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = tuple(executor.map(repository.insert, records))

    assert all(result.status.value == "record_inserted" for result in results)
    assert repository.list_recent(8).records == tuple(
        sorted(records, key=lambda item: (item.recorded_at, item.run_id.hex), reverse=True)
    )
    repository.close()


def test_concurrent_independent_sessions_reject_duplicate_uuid_without_replacement(tmp_path):
    config = _config(tmp_path)
    first_open = SQLiteRunHistoryRepository.open_for_write(config)
    second_open = SQLiteRunHistoryRepository.open_for_write(config)
    assert first_open.repository is not None and second_open.repository is not None
    first_repository = first_open.repository
    second_repository = second_open.repository
    barrier = Barrier(2)
    original = _record("72000000-0000-4000-8000-000000000001", datetime(2026, 1, 1, tzinfo=UTC))
    duplicate = _record("72000000-0000-4000-8000-000000000001", datetime(2026, 1, 2, tzinfo=UTC))

    def insert(repository, record):
        barrier.wait(timeout=2)
        return repository.insert(record)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(
            future.result(timeout=3)
            for future in (
                executor.submit(insert, first_repository, original),
                executor.submit(insert, second_repository, duplicate),
            )
        )

    assert sorted(result.status.value for result in results) == [
        "duplicate_run_id",
        "record_inserted",
    ]
    stored = first_repository.get(original.run_id)
    inserted_record = next(result.record for result in results if result.record is not None)
    assert stored.record == inserted_record
    first_repository.close()
    second_repository.close()


def test_distinct_records_insert_through_independent_sessions(tmp_path):
    config = _config(tmp_path)
    first_open = SQLiteRunHistoryRepository.open_for_write(config)
    second_open = SQLiteRunHistoryRepository.open_for_write(config)
    assert first_open.repository is not None and second_open.repository is not None
    first_repository = first_open.repository
    second_repository = second_open.repository
    records = (
        _record("73000000-0000-4000-8000-000000000001", datetime(2026, 1, 1, tzinfo=UTC)),
        _record("73000000-0000-4000-8000-000000000002", datetime(2026, 1, 2, tzinfo=UTC)),
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_repository.insert, records[0])
        second = executor.submit(second_repository.insert, records[1])
        results = (first.result(timeout=3), second.result(timeout=3))

    assert all(result.status.value == "record_inserted" for result in results)
    assert {record.run_id for record in first_repository.list_recent(2).records} == {
        record.run_id for record in records
    }
    first_repository.close()
    second_repository.close()


def test_insert_error_rolls_back_transaction_and_reports_safe_disk_failure(tmp_path):
    repository = SQLiteRunHistoryRepository.open_for_write(_config(tmp_path)).repository
    assert repository is not None
    record = _record("74000000-0000-4000-8000-000000000001", datetime.now(UTC))

    def fail_insert(_connection, _cursor, statement, _parameters, _context, _many):
        if statement.lstrip().upper().startswith("INSERT INTO RUNS"):
            raise sqlite3.OperationalError("database or disk is full")

    event.listen(repository._engine, "before_cursor_execute", fail_insert)
    try:
        result = repository.insert(record)
    finally:
        event.remove(repository._engine, "before_cursor_execute", fail_insert)

    assert result.status.value == "storage_unavailable"
    assert repository.get(record.run_id).status.value == "not_found"
    repository.close()


def test_interrupted_insert_rolls_back_without_leaving_a_partial_record(tmp_path):
    repository = SQLiteRunHistoryRepository.open_for_write(_config(tmp_path)).repository
    assert repository is not None
    record = _record("75000000-0000-4000-8000-000000000001", datetime.now(UTC))

    def interrupt_insert(_connection, _cursor, statement, _parameters, _context, _many):
        if statement.lstrip().upper().startswith("INSERT INTO RUNS"):
            raise RuntimeError("injected interruption")

    event.listen(repository._engine, "before_cursor_execute", interrupt_insert)
    try:
        result = repository.insert(record)
    finally:
        event.remove(repository._engine, "before_cursor_execute", interrupt_insert)

    assert result.status.value == "internal_storage_failure"
    assert repository.get(record.run_id).status.value == "not_found"
    repository.close()


def test_concurrent_reader_and_writer_use_consistent_sqlite_access(tmp_path):
    opened = SQLiteRunHistoryRepository.open_for_write(_config(tmp_path))
    assert opened.repository is not None
    repository = opened.repository
    first = _record("71000000-0000-4000-8000-000000000001", datetime.now(UTC))
    second = _record("71000000-0000-4000-8000-000000000002", datetime.now(UTC))
    assert repository.insert(first).status.value == "record_inserted"
    barrier = Barrier(2)

    def read():
        barrier.wait(timeout=1)
        return repository.list_recent(2)

    def write():
        barrier.wait(timeout=1)
        return repository.insert(second)

    with ThreadPoolExecutor(max_workers=2) as executor:
        read_future = executor.submit(read)
        write_future = executor.submit(write)
        read_result = read_future.result(timeout=2)
        write_result = write_future.result(timeout=2)

    assert read_result.status.value == "records_listed"
    assert {record.run_id for record in read_result.records} in (
        {first.run_id},
        {first.run_id, second.run_id},
    )
    assert write_result.status.value == "record_inserted"
    assert len(repository.list_recent(2).records) == 2
    repository.close()


def test_busy_writer_wait_is_bounded_and_classified(tmp_path):
    config = replace(_config(tmp_path), busy_timeout_ms=25)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    blocker = sqlite3.connect(config.database_path, timeout=0.025)
    blocker.execute("BEGIN EXCLUSIVE")
    started = monotonic()
    try:
        result = opened.repository.insert(
            _record("80000000-0000-4000-8000-000000000001", datetime.now(UTC))
        )
        elapsed = monotonic() - started
    finally:
        blocker.rollback()
        blocker.close()

    assert result.status.value == "database_locked"
    assert 0.015 <= elapsed < 0.5
    opened.repository.close()


def test_read_with_an_exclusive_writer_lock_returns_locked_not_empty(tmp_path):
    config = replace(_config(tmp_path), busy_timeout_ms=25)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    blocker = sqlite3.connect(config.database_path, timeout=0.025)
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        result = opened.repository.list_recent(10)
    finally:
        blocker.rollback()
        blocker.close()

    assert result.status.value == "database_locked"
    opened.repository.close()


def test_unknown_schema_rows_are_returned_as_invalid_record(tmp_path):
    config = _config(tmp_path)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    repository = opened.repository
    record = _record("60000000-0000-4000-8000-000000000001", datetime.now(UTC))
    repository.insert(record)
    with repository._engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA ignore_check_constraints=ON")
        connection.exec_driver_sql(
            "UPDATE runs SET status='not_a_workflow_status' WHERE run_id=?",
            (str(record.run_id),),
        )

    result = repository.get(record.run_id)

    assert result.status.value == "invalid_record"
    repository.close()


def test_non_boolean_integer_is_not_coerced_into_valid_history(tmp_path):
    config = _config(tmp_path)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    repository = opened.repository
    record = _record("61000000-0000-4000-8000-000000000001", datetime.now(UTC))
    assert repository.insert(record).status.value == "record_inserted"
    with repository._engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA ignore_check_constraints=ON")
        connection.exec_driver_sql(
            "UPDATE runs SET source_unchanged=2 WHERE run_id=?", (str(record.run_id),)
        )

    result = repository.get(record.run_id)

    assert result.status.value == "invalid_record"
    repository.close()
