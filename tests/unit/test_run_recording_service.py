from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest

from repopilot.application.cli_workflow import WorkflowReport
from repopilot.application.run_recording import (
    RecordingResult,
    RecordingStatus,
    RunRecordingService,
    WorkflowRecordingOutcome,
    WorkflowRunFailure,
)
from repopilot.persistence.run_history import RunHistoryResult, RunHistoryStatus, RunRecord
from repopilot.persistence.sqlite_storage import StorageConfig, StorageOpenResult, StorageOpenStatus

RUN_ID = UUID("40000000-0000-4000-8000-000000000001")


def _report(**changes: object) -> WorkflowReport:
    values: dict[str, object] = {
        "max_requests": 4,
        "max_input_tokens": 12000,
        "max_output_tokens": 4000,
        "max_repairs": 0,
        "max_wall_seconds": 180,
        "run_id": RUN_ID,
        "repository_identity": "sha256:" + "a" * 64,
        "task_sha256": "b" * 64,
        "mode": "dry_run",
        "status": "dry_run",
        "reason": "scope_preview",
        "source_path": "src/target.py",
        "provider": None,
        "model": None,
    }
    values.update(changes)
    return WorkflowReport(**values)


class _Repository:
    def __init__(self, status: RunHistoryStatus = RunHistoryStatus.RECORD_INSERTED) -> None:
        self.status = status
        self.inserted: list[RunRecord] = []
        self.closed = False

    def insert(self, record: RunRecord) -> RunHistoryResult:
        self.inserted.append(record)
        if self.status is RunHistoryStatus.RECORD_INSERTED:
            return RunHistoryResult(
                status=self.status,
                run_id=record.run_id,
                record=record,
            )
        if self.status is RunHistoryStatus.DUPLICATE_RUN_ID:
            return RunHistoryResult(status=self.status, run_id=record.run_id)
        return RunHistoryResult(status=self.status)

    def close(self) -> None:
        self.closed = True


def _service(repository, *, opener_calls: list[object] | None = None):
    def opener(config):
        if opener_calls is not None:
            opener_calls.append(config)
        return StorageOpenResult(StorageOpenStatus.CURRENT, repository)

    return RunRecordingService(
        storage_config_factory=lambda source: StorageConfig(
            data_dir=Path("/tmp/repopilot-test-data"), source_repository=source
        ),
        storage_opener=opener,
        clock=lambda: datetime(2026, 12, 4, tzinfo=UTC),
    )


def test_record_projects_only_allowlisted_fields_and_closes_storage(tmp_path):
    repository = _Repository()
    calls: list[object] = []
    result = _service(repository, opener_calls=calls).record(_report(), tmp_path)

    assert result.status is RecordingStatus.RECORDED
    assert result.run_id == RUN_ID
    assert len(calls) == 1
    assert len(repository.inserted) == 1
    record = repository.inserted[0]
    assert record.run_id == RUN_ID
    assert record.repository_identity == "sha256:" + "a" * 64
    assert record.source_path == "src/target.py"
    assert record.input_tokens is None and record.output_tokens is None
    assert record.estimated_cost_usd is None
    assert "task_sha256" not in record.model_dump()
    assert repository.closed


def test_record_rejects_non_report_without_opening_storage(tmp_path):
    calls: list[object] = []
    result = _service(_Repository(), opener_calls=calls).record(object(), tmp_path)

    assert result.status is RecordingStatus.FAILED
    assert result.reason == "invalid_report"
    assert result.run_id is None
    assert calls == []


def test_outcome_envelope_binds_recording_to_workflow_uuid():
    report = _report()
    envelope = WorkflowRecordingOutcome(
        workflow=report,
        recording=RecordingResult(status=RecordingStatus.RECORDED, run_id=RUN_ID),
    )

    assert envelope.workflow.run_id == envelope.recording.run_id


def test_unavailable_workflow_cannot_claim_that_recording_was_attempted():
    with pytest.raises(ValueError, match="failed_workflow_must_not_be_recorded"):
        WorkflowRecordingOutcome(
            workflow=WorkflowRunFailure(status="blocked", reason="invalid_input"),
            recording=RecordingResult(status=RecordingStatus.RECORDED, run_id=RUN_ID),
        )


def test_envelope_rejects_recording_uuid_different_from_workflow_uuid():
    other_run_id = UUID("40000000-0000-4000-8000-000000000002")
    with pytest.raises(ValueError, match="recording_run_id_mismatch"):
        WorkflowRecordingOutcome(
            workflow=_report(),
            recording=RecordingResult(
                status=RecordingStatus.RECORDED,
                run_id=other_run_id,
            ),
        )


def test_duplicate_run_id_is_reported_without_replacement(tmp_path):
    repository = _Repository(RunHistoryStatus.DUPLICATE_RUN_ID)

    result = _service(repository).record(_report(), tmp_path)

    assert result.status is RecordingStatus.FAILED
    assert result.reason == "duplicate_run_id"
    assert result.run_id == RUN_ID
    assert len(repository.inserted) == 1
    assert repository.closed


def test_valid_blocked_final_report_can_be_recorded(tmp_path):
    repository = _Repository()
    blocked = _report(status="blocked", reason="approval_unavailable")

    result = _service(repository).record(blocked, tmp_path)

    assert result.status is RecordingStatus.RECORDED
    assert repository.inserted[0].status == "blocked"


@pytest.mark.parametrize(
    ("open_status", "expected_reason"),
    [
        (StorageOpenStatus.UNSUPPORTED_FILESYSTEM, "unsupported_filesystem"),
        (StorageOpenStatus.MIGRATION_FAILED, "migration_failed"),
    ],
)
def test_storage_open_failure_has_stable_reason_and_does_not_insert(
    tmp_path, open_status, expected_reason
):
    repository = _Repository()
    service = RunRecordingService(
        storage_config_factory=lambda source: StorageConfig(
            data_dir=Path("/tmp/repopilot-test-data"), source_repository=source
        ),
        storage_opener=lambda _config: StorageOpenResult(open_status),
        clock=lambda: datetime(2026, 12, 4, tzinfo=UTC),
    )

    result = service.record(_report(), tmp_path)

    assert result.status is RecordingStatus.FAILED
    assert result.reason == expected_reason
    assert result.run_id == RUN_ID
    assert repository.inserted == []


def test_insert_failure_does_not_expose_exception_text_and_closes_storage(tmp_path):
    class RaisingRepository(_Repository):
        def insert(self, _record):
            raise RuntimeError("private task and absolute /home/user/path")

    repository = RaisingRepository()

    result = _service(repository).record(_report(), tmp_path)

    assert result.status is RecordingStatus.FAILED
    assert result.reason == "internal_storage_failure"
    assert result.run_id == RUN_ID
    assert "private task" not in result.model_dump_json()
    assert "/home/user" not in result.model_dump_json()
    assert repository.closed


def test_repository_close_failure_reports_recording_failure_without_changing_run_id(tmp_path):
    class CloseFailureRepository(_Repository):
        def close(self) -> None:
            raise OSError("private storage path")

    result = _service(CloseFailureRepository()).record(_report(), tmp_path)

    assert result.status is RecordingStatus.FAILED
    assert result.reason == "storage_close_failure"
    assert result.run_id == RUN_ID


def test_interruption_during_insert_is_reported_and_storage_close_is_attempted(tmp_path):
    class InterruptedRepository(_Repository):
        def insert(self, _record):
            raise KeyboardInterrupt

    repository = InterruptedRepository()

    result = _service(repository).record(_report(), tmp_path)

    assert result.status is RecordingStatus.FAILED
    assert result.reason == "recording_interrupted"
    assert result.run_id == RUN_ID
    assert repository.closed


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (RunHistoryStatus.INVALID_RECORD, "invalid_record"),
        (RunHistoryStatus.STORAGE_UNAVAILABLE, "storage_unavailable"),
        (RunHistoryStatus.INTERNAL_STORAGE_FAILURE, "internal_storage_failure"),
    ],
)
def test_repository_errors_map_to_safe_recording_reasons(tmp_path, status, reason):
    repository = _Repository(status)

    result = _service(repository).record(_report(), tmp_path)

    assert result.status is RecordingStatus.FAILED
    assert result.reason == reason
    assert result.run_id == RUN_ID
