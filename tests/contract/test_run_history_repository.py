from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import pytest
from pydantic import ValidationError

from repopilot.application.cli_workflow import WorkflowReport
from repopilot.persistence.run_history import (
    MAX_HISTORY_LIST_LIMIT,
    RunHistoryRepository,
    RunHistoryResult,
    RunHistoryStatus,
    RunRecord,
    project_workflow_report,
)

RUN_ID = UUID("40b4cb24-ae17-4ca9-8d8c-46647c72b85f")


def _record(run_id: UUID, second: int) -> RunRecord:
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
        source_path="src/task.py",
        provider=None,
        model=None,
    )
    return project_workflow_report(
        report,
        recorded_at=datetime(2026, 12, 4, 12, 0, second, tzinfo=UTC),
    )


class _ContractRepository:
    """Injected contract fixture; it deliberately has no filesystem or database side effects."""

    def __init__(self) -> None:
        self._records: dict[UUID, RunRecord] = {}

    def insert(self, record: RunRecord) -> RunHistoryResult:
        if record.run_id in self._records:
            return RunHistoryResult(status=RunHistoryStatus.DUPLICATE_RUN_ID, run_id=record.run_id)
        self._records[record.run_id] = record
        return RunHistoryResult(
            status=RunHistoryStatus.RECORD_INSERTED, run_id=record.run_id, record=record
        )

    def get(self, run_id: UUID) -> RunHistoryResult:
        record = self._records.get(run_id)
        if record is None:
            return RunHistoryResult(status=RunHistoryStatus.NOT_FOUND, run_id=run_id)
        return RunHistoryResult(status=RunHistoryStatus.RECORD_FOUND, run_id=run_id, record=record)

    def list_recent(self, limit: int) -> RunHistoryResult:
        if not 1 <= limit <= MAX_HISTORY_LIST_LIMIT:
            return RunHistoryResult(status=RunHistoryStatus.INVALID_RECORD)
        records = tuple(
            sorted(
                self._records.values(),
                key=lambda record: (record.recorded_at, record.run_id.hex),
                reverse=True,
            )[:limit]
        )
        return RunHistoryResult(
            status=RunHistoryStatus.RECORDS_LISTED,
            records=records,
            requested_limit=limit,
        )

    def close(self) -> None:
        return None


def test_repository_contract_distinguishes_not_found_without_creating_storage():
    repository: RunHistoryRepository = _ContractRepository()

    missing = repository.get(RUN_ID)

    assert missing.status is RunHistoryStatus.NOT_FOUND
    assert missing.run_id == RUN_ID


def test_repository_contract_preserves_first_record_for_duplicate_uuid():
    repository: RunHistoryRepository = _ContractRepository()
    original = _record(RUN_ID, 0)
    replacement = _record(RUN_ID, 1)

    assert repository.insert(original).status is RunHistoryStatus.RECORD_INSERTED
    assert repository.insert(replacement).status is RunHistoryStatus.DUPLICATE_RUN_ID
    assert repository.get(RUN_ID).record == original


def test_repository_contract_lists_newest_first_with_stable_tie_break_and_limit():
    repository: RunHistoryRepository = _ContractRepository()
    older_id = UUID("30b4cb24-ae17-4ca9-8d8c-46647c72b85f")
    newer_id = UUID("50b4cb24-ae17-4ca9-8d8c-46647c72b85f")
    repository.insert(_record(older_id, 0))
    repository.insert(_record(newer_id, 1))

    result = repository.list_recent(1)

    assert result.status is RunHistoryStatus.RECORDS_LISTED
    assert tuple(item.run_id for item in result.records) == (newer_id,)
    assert result.requested_limit == 1


def test_repository_contract_breaks_equal_timestamps_by_descending_run_uuid():
    repository: RunHistoryRepository = _ContractRepository()
    lower = UUID("30b4cb24-ae17-4ca9-8d8c-46647c72b85f")
    higher = UUID("50b4cb24-ae17-4ca9-8d8c-46647c72b85f")
    repository.insert(_record(lower, 0))
    repository.insert(_record(higher, 0))

    result = repository.list_recent(2)

    assert tuple(record.run_id for record in result.records) == (higher, lower)


@pytest.mark.parametrize(
    "status",
    [
        RunHistoryStatus.NO_DATABASE,
        RunHistoryStatus.UNSAFE_STORAGE_PATH,
        RunHistoryStatus.UNSUPPORTED_SCHEMA,
        RunHistoryStatus.STORAGE_UNAVAILABLE,
        RunHistoryStatus.DATABASE_CORRUPT_OR_LOCKED,
        RunHistoryStatus.DATABASE_LOCKED,
        RunHistoryStatus.CORRUPT_DATABASE,
        RunHistoryStatus.INTERNAL_STORAGE_FAILURE,
        RunHistoryStatus.INVALID_RECORD,
    ],
)
def test_storage_failures_have_stable_codes_and_no_backend_details(status):
    result = RunHistoryResult(status=status)

    assert result.status is status
    assert "exception" not in result.model_dump_json()
    assert "sqlite" not in result.model_dump_json().casefold()


def test_storage_result_rejects_error_text_and_mismatched_record_identity():
    with pytest.raises(ValidationError):
        RunHistoryResult(status=RunHistoryStatus.STORAGE_UNAVAILABLE, message="/tmp/db locked")

    record = _record(RUN_ID, 0)
    with pytest.raises(ValidationError):
        RunHistoryResult(
            status=RunHistoryStatus.RECORD_INSERTED,
            run_id=UUID("70b4cb24-ae17-4ca9-8d8c-46647c72b85f"),
            record=record,
        )
