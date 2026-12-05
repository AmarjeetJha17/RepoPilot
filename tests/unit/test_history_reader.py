from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest

from repopilot.application.cli_workflow import WorkflowReport
from repopilot.application.run_history import HistoryReadStatus, RunHistoryReader
from repopilot.persistence.run_history import project_workflow_report
from repopilot.persistence.sqlite_storage import (
    RunHistoryResult,
    RunHistoryStatus,
    StorageConfig,
    StorageOpenResult,
    StorageOpenStatus,
)

RUN_ID = UUID("40b4cb24-ae17-4ca9-8d8c-46647c72b85f")


def _record(run_id: UUID = RUN_ID):
    report = WorkflowReport(
        max_requests=2,
        max_input_tokens=500,
        max_output_tokens=200,
        max_repairs=0,
        max_wall_seconds=30,
        run_id=run_id,
        repository_identity=None,
        task_sha256="a" * 64,
        mode="dry_run",
        status="dry_run",
        reason="scope_preview",
        source_path="src/target.py",
        provider=None,
        model=None,
    )
    return project_workflow_report(report, recorded_at=datetime(2026, 12, 4, tzinfo=UTC))


class _Repository:
    def __init__(self, result: RunHistoryResult):
        self.result = result
        self.closed = False

    def list_recent(self, limit: int) -> RunHistoryResult:
        return self.result

    def get(self, run_id: UUID) -> RunHistoryResult:
        return self.result

    def close(self) -> None:
        self.closed = True


def _reader(tmp_path: Path, opened: StorageOpenResult, repository: _Repository | None = None):
    source = tmp_path / "source"
    source.mkdir()
    config = StorageConfig(tmp_path / "data" / "repopilot", source)
    return RunHistoryReader(
        storage_config_factory=lambda: config,
        storage_opener=lambda _config: opened,
    ), repository


def test_history_lists_approved_records_and_closes_read_only_repository(tmp_path):
    record = _record()
    repository = _Repository(
        RunHistoryResult(
            status=RunHistoryStatus.RECORDS_LISTED,
            records=(record,),
            requested_limit=10,
        )
    )
    opened = StorageOpenResult(StorageOpenStatus.CURRENT, repository)  # type: ignore[arg-type]
    reader, _ = _reader(tmp_path, opened, repository)

    result = reader.history()

    assert result.status is HistoryReadStatus.LISTED
    assert result.records == (record,)
    assert result.requested_limit == 10
    assert repository.closed


def test_invalid_history_limit_is_rejected_before_opening_storage(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = StorageConfig(tmp_path / "data" / "repopilot", source)
    reader = RunHistoryReader(
        storage_config_factory=lambda: config,
        storage_opener=lambda _config: pytest.fail("storage must not open for an invalid limit"),
    )

    assert reader.history(0).status is HistoryReadStatus.INVALID_LIMIT
    assert reader.history(101).status is HistoryReadStatus.INVALID_LIMIT
    assert reader.history(True).status is HistoryReadStatus.INVALID_LIMIT


def test_default_storage_guard_uses_enclosing_repository_not_nested_cwd(tmp_path, monkeypatch):
    repository = tmp_path / "repository"
    nested = repository / "src"
    nested.mkdir(parents=True)
    (repository / ".git").mkdir()
    monkeypatch.setattr(Path, "cwd", classmethod(lambda _cls: nested))
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: repository))

    result = RunHistoryReader().history()

    assert result.status is HistoryReadStatus.UNSAFE_STORAGE
    assert not (repository / ".local/share/repopilot").exists()


def test_invalid_uuid_is_rejected_before_opening_storage(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = StorageConfig(tmp_path / "data" / "repopilot", source)
    reader = RunHistoryReader(
        storage_config_factory=lambda: config,
        storage_opener=lambda _config: pytest.fail("storage must not open for an invalid UUID"),
    )

    result = reader.show("../not-a-run")

    assert result.status is HistoryReadStatus.INVALID_UUID
    assert reader.show(str(RUN_ID).upper()).status is HistoryReadStatus.INVALID_UUID


def test_missing_database_is_a_distinct_empty_history_result(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = StorageConfig(tmp_path / "data" / "repopilot", source)
    reader = RunHistoryReader(
        storage_config_factory=lambda: config,
        storage_opener=lambda _config: StorageOpenResult(StorageOpenStatus.DATABASE_MISSING),
    )

    result = reader.history()

    assert result.status is HistoryReadStatus.DATABASE_MISSING
    assert result.records == ()


def test_existing_empty_database_result_is_listed_with_zero_rows(tmp_path):
    repository = _Repository(
        RunHistoryResult(
            status=RunHistoryStatus.RECORDS_LISTED,
            records=(),
            requested_limit=10,
        )
    )
    opened = StorageOpenResult(StorageOpenStatus.CURRENT, repository)  # type: ignore[arg-type]
    reader, _ = _reader(tmp_path, opened, repository)

    result = reader.history()

    assert result.status is HistoryReadStatus.LISTED
    assert result.records == ()
    assert result.requested_limit == 10


@pytest.mark.parametrize(
    ("open_status", "expected"),
    [
        (StorageOpenStatus.UNSAFE_STORAGE_PATH, HistoryReadStatus.UNSAFE_STORAGE),
        (StorageOpenStatus.UNSUPPORTED_FILESYSTEM, HistoryReadStatus.UNSUPPORTED_FILESYSTEM),
        (StorageOpenStatus.UNSUPPORTED_SCHEMA, HistoryReadStatus.UNSUPPORTED_SCHEMA),
        (StorageOpenStatus.UNKNOWN_REVISION, HistoryReadStatus.UNKNOWN_REVISION),
        (
            StorageOpenStatus.MISSING_MIGRATION_METADATA,
            HistoryReadStatus.MISSING_MIGRATION_METADATA,
        ),
        (StorageOpenStatus.MIGRATION_FAILED, HistoryReadStatus.MIGRATION_FAILED),
        (StorageOpenStatus.CORRUPT_DATABASE, HistoryReadStatus.CORRUPT_DATABASE),
        (StorageOpenStatus.DATABASE_LOCKED, HistoryReadStatus.DATABASE_LOCKED),
        (StorageOpenStatus.STORAGE_UNAVAILABLE, HistoryReadStatus.STORAGE_UNAVAILABLE),
    ],
)
def test_open_failures_remain_distinct_and_safe(tmp_path, open_status, expected):
    source = tmp_path / "source"
    source.mkdir()
    config = StorageConfig(tmp_path / "data" / "repopilot", source)
    reader = RunHistoryReader(
        storage_config_factory=lambda: config,
        storage_opener=lambda _config: StorageOpenResult(open_status),
    )

    result = reader.history()

    assert result.status is expected
    assert str(tmp_path) not in result.model_dump_json()


def test_show_returns_one_bound_record_and_preserves_unknown_values(tmp_path):
    record = _record()
    repository = _Repository(
        RunHistoryResult(
            status=RunHistoryStatus.RECORD_FOUND,
            run_id=RUN_ID,
            record=record,
        )
    )
    opened = StorageOpenResult(StorageOpenStatus.CURRENT, repository)  # type: ignore[arg-type]
    reader, _ = _reader(tmp_path, opened, repository)

    result = reader.show(str(RUN_ID))

    assert result.status is HistoryReadStatus.FOUND
    assert result.run_id == RUN_ID
    assert result.record == record
    assert result.record.input_tokens is None
    assert result.record.estimated_cost_usd is None
    assert repository.closed


def test_show_distinguishes_an_unknown_run_id(tmp_path):
    repository = _Repository(RunHistoryResult(status=RunHistoryStatus.NOT_FOUND, run_id=RUN_ID))
    opened = StorageOpenResult(StorageOpenStatus.CURRENT, repository)  # type: ignore[arg-type]
    reader, _ = _reader(tmp_path, opened, repository)

    result = reader.show(str(RUN_ID))

    assert result.status is HistoryReadStatus.NOT_FOUND
    assert result.run_id == RUN_ID
    assert repository.closed


def test_show_rejects_mismatched_not_found_repository_response_as_corrupt(tmp_path):
    other_id = UUID("50b4cb24-ae17-4ca9-8d8c-46647c72b85f")
    repository = _Repository(RunHistoryResult(status=RunHistoryStatus.NOT_FOUND, run_id=other_id))
    opened = StorageOpenResult(StorageOpenStatus.CURRENT, repository)  # type: ignore[arg-type]
    reader, _ = _reader(tmp_path, opened, repository)

    result = reader.show(str(RUN_ID))

    assert result.status is HistoryReadStatus.CORRUPT_DATABASE


def test_repository_query_exception_is_redacted_and_repository_is_closed(tmp_path):
    class FailingRepository(_Repository):
        def list_recent(self, _limit: int) -> RunHistoryResult:
            raise RuntimeError("/private/path/provider-secret")

    listed = RunHistoryResult(
        status=RunHistoryStatus.RECORDS_LISTED,
        requested_limit=10,
    )
    repository = FailingRepository(listed)
    opened = StorageOpenResult(StorageOpenStatus.CURRENT, repository)  # type: ignore[arg-type]
    reader, _ = _reader(tmp_path, opened, repository)

    result = reader.history()

    assert result.status is HistoryReadStatus.INTERNAL_STORAGE_FAILURE
    assert "/private/path" not in result.model_dump_json()
    assert "provider-secret" not in result.model_dump_json()
    assert repository.closed


def test_repository_close_failure_does_not_report_a_successful_read(tmp_path):
    class FailingCloseRepository(_Repository):
        def close(self) -> None:
            raise OSError("/private/path")

    repository = FailingCloseRepository(
        RunHistoryResult(
            status=RunHistoryStatus.RECORDS_LISTED,
            requested_limit=10,
        )
    )
    opened = StorageOpenResult(StorageOpenStatus.CURRENT, repository)  # type: ignore[arg-type]
    reader, _ = _reader(tmp_path, opened, repository)

    result = reader.history()

    assert result.status is HistoryReadStatus.INTERNAL_STORAGE_FAILURE
    assert "/private/path" not in result.model_dump_json()


def test_interrupted_repository_read_attempts_close_and_propagates_cancellation(tmp_path):
    class InterruptedRepository(_Repository):
        def list_recent(self, _limit: int) -> RunHistoryResult:
            raise KeyboardInterrupt

    repository = InterruptedRepository(
        RunHistoryResult(status=RunHistoryStatus.RECORDS_LISTED, requested_limit=10)
    )
    opened = StorageOpenResult(StorageOpenStatus.CURRENT, repository)  # type: ignore[arg-type]
    reader, _ = _reader(tmp_path, opened, repository)

    with pytest.raises(KeyboardInterrupt):
        reader.history()
    assert repository.closed


def test_database_missing_for_show_keeps_the_requested_uuid(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = StorageConfig(tmp_path / "data" / "repopilot", source)
    reader = RunHistoryReader(
        storage_config_factory=lambda: config,
        storage_opener=lambda _config: StorageOpenResult(StorageOpenStatus.DATABASE_MISSING),
    )

    result = reader.show(str(RUN_ID))

    assert result.status is HistoryReadStatus.DATABASE_MISSING
    assert result.run_id == RUN_ID


@pytest.mark.parametrize(
    ("repository_status", "expected"),
    [
        (RunHistoryStatus.NO_DATABASE, HistoryReadStatus.DATABASE_MISSING),
        (RunHistoryStatus.DATABASE_LOCKED, HistoryReadStatus.DATABASE_LOCKED),
        (RunHistoryStatus.CORRUPT_DATABASE, HistoryReadStatus.CORRUPT_DATABASE),
        (RunHistoryStatus.STORAGE_UNAVAILABLE, HistoryReadStatus.STORAGE_UNAVAILABLE),
    ],
)
def test_repository_query_failures_remain_distinct(tmp_path, repository_status, expected):
    repository = _Repository(RunHistoryResult(status=repository_status))
    opened = StorageOpenResult(StorageOpenStatus.CURRENT, repository)  # type: ignore[arg-type]
    reader, _ = _reader(tmp_path, opened, repository)

    result = reader.history()

    assert result.status is expected
    assert repository.closed
