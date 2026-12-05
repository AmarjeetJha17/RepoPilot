"""Explicit application service for persisting finalized workflow metadata."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, model_validator

from repopilot.application.cli_workflow import WorkflowReport
from repopilot.persistence.run_history import RunHistoryStatus, project_workflow_report
from repopilot.persistence.sqlite_storage import (
    SQLiteRunHistoryRepository,
    StorageConfig,
    StorageOpenResult,
)

RecordingReason = Literal[
    "invalid_report",
    "unsafe_storage_path",
    "unsupported_filesystem",
    "unsupported_schema",
    "unknown_revision",
    "missing_migration_metadata",
    "migration_failed",
    "corrupt_database",
    "database_locked",
    "storage_unavailable",
    "internal_storage_failure",
    "duplicate_run_id",
    "invalid_record",
    "read_only",
    "database_missing",
    "storage_close_failure",
    "recording_interrupted",
    "workflow_report_unavailable",
]

StorageConfigFactory = Callable[[Path], StorageConfig]
StorageOpener = Callable[[StorageConfig], StorageOpenResult]


class RecordingStatus(StrEnum):
    RECORDED = "recorded"
    FAILED = "failed"
    NOT_ATTEMPTED = "not_attempted"


class WorkflowRunFailure(BaseModel):
    """Safe CLI failure used when workflow preparation did not produce a final report."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)

    status: Literal["blocked", "failed", "cancelled"]
    reason: Literal[
        "invalid_input",
        "preflight_failed",
        "internal_error",
        "interrupted",
        "consent_invalidated",
    ]


class RecordingResult(BaseModel):
    """Bounded outcome for the optional local record write."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)

    status: RecordingStatus
    reason: RecordingReason | None = None
    run_id: UUID | None = None

    @model_validator(mode="after")
    def result_shape_is_consistent(self) -> RecordingResult:
        if self.status is RecordingStatus.RECORDED:
            if self.reason is not None or self.run_id is None:
                raise ValueError("recorded_result_requires_run_id")
        elif self.status is RecordingStatus.NOT_ATTEMPTED:
            if self.reason != "workflow_report_unavailable" or self.run_id is not None:
                raise ValueError("not_attempted_result_requires_unavailable_workflow")
        elif self.reason is None:
            raise ValueError("failed_result_requires_reason")
        return self

    @classmethod
    def not_attempted(cls) -> RecordingResult:
        return cls(
            status=RecordingStatus.NOT_ATTEMPTED,
            reason="workflow_report_unavailable",
        )


class WorkflowRecordingOutcome(BaseModel):
    """Typed output envelope keeping workflow truth separate from local persistence."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)

    workflow: WorkflowReport | WorkflowRunFailure
    recording: RecordingResult

    @model_validator(mode="after")
    def outcomes_are_bound(self) -> Self:
        if isinstance(self.workflow, WorkflowReport):
            if self.recording.status is RecordingStatus.NOT_ATTEMPTED:
                raise ValueError("final_workflow_requires_recording_outcome")
            if self.recording.run_id != self.workflow.run_id:
                raise ValueError("recording_run_id_mismatch")
        elif self.recording.status is not RecordingStatus.NOT_ATTEMPTED:
            raise ValueError("failed_workflow_must_not_be_recorded")
        return self


class RunRecordingService:
    """Project and insert a finalized report only when a trusted caller invokes this service."""

    def __init__(
        self,
        *,
        storage_config_factory: StorageConfigFactory | None = None,
        storage_opener: StorageOpener | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._storage_config_factory = storage_config_factory or StorageConfig.default_for
        self._storage_opener = storage_opener or SQLiteRunHistoryRepository.open_for_write
        self._clock = clock or (lambda: datetime.now(UTC))

    def record(self, report: WorkflowReport, source_repository: Path) -> RecordingResult:
        """Persist only the existing allowlist projection of a validated final report."""
        if type(report) is not WorkflowReport:
            return RecordingResult(status=RecordingStatus.FAILED, reason="invalid_report")
        try:
            record = project_workflow_report(report, recorded_at=self._clock())
        except (TypeError, ValueError):
            return RecordingResult(
                status=RecordingStatus.FAILED,
                reason="invalid_report",
                run_id=report.run_id,
            )
        except Exception:
            return RecordingResult(
                status=RecordingStatus.FAILED,
                reason="internal_storage_failure",
                run_id=report.run_id,
            )

        try:
            canonical_source = source_repository.resolve(strict=True)
            config = self._storage_config_factory(canonical_source)
        except (OSError, RuntimeError, TypeError, ValueError):
            return RecordingResult(
                status=RecordingStatus.FAILED,
                reason="unsafe_storage_path",
                run_id=record.run_id,
            )
        except Exception:
            return RecordingResult(
                status=RecordingStatus.FAILED,
                reason="internal_storage_failure",
                run_id=record.run_id,
            )

        repository = None
        was_interrupted = False
        result = RecordingResult(
            status=RecordingStatus.FAILED,
            reason="internal_storage_failure",
            run_id=record.run_id,
        )
        try:
            opened = self._storage_opener(config)
            if opened.repository is None:
                result = RecordingResult(
                    status=RecordingStatus.FAILED,
                    reason=_opening_failure_reason(opened.status.value),
                    run_id=record.run_id,
                )
            else:
                repository = opened.repository
                inserted = repository.insert(record)
                if (
                    inserted.status is RunHistoryStatus.RECORD_INSERTED
                    and inserted.run_id == record.run_id
                    and inserted.record == record
                ):
                    result = RecordingResult(
                        status=RecordingStatus.RECORDED,
                        run_id=record.run_id,
                    )
                else:
                    result = RecordingResult(
                        status=RecordingStatus.FAILED,
                        reason=_insert_failure_reason(inserted.status),
                        run_id=record.run_id,
                    )
        except KeyboardInterrupt:
            was_interrupted = True
            result = RecordingResult(
                status=RecordingStatus.FAILED,
                reason="recording_interrupted",
                run_id=record.run_id,
            )
        except Exception:
            result = RecordingResult(
                status=RecordingStatus.FAILED,
                reason="internal_storage_failure",
                run_id=record.run_id,
            )
        finally:
            if repository is not None:
                try:
                    repository.close()
                except Exception:
                    if result.status is RecordingStatus.RECORDED and not was_interrupted:
                        result = RecordingResult(
                            status=RecordingStatus.FAILED,
                            reason="storage_close_failure",
                            run_id=record.run_id,
                        )
        return result


def _opening_failure_reason(status: str) -> RecordingReason:
    if status in {
        "unsafe_storage_path",
        "unsupported_filesystem",
        "unsupported_schema",
        "unknown_revision",
        "missing_migration_metadata",
        "migration_failed",
        "corrupt_database",
        "database_locked",
        "storage_unavailable",
        "database_missing",
    }:
        return status  # type: ignore[return-value]
    return "internal_storage_failure"


def _insert_failure_reason(status: RunHistoryStatus) -> RecordingReason:
    if status is RunHistoryStatus.DUPLICATE_RUN_ID:
        return "duplicate_run_id"
    if status is RunHistoryStatus.INVALID_RECORD:
        return "invalid_record"
    if status is RunHistoryStatus.UNSAFE_STORAGE_PATH:
        return "unsafe_storage_path"
    if status is RunHistoryStatus.UNSUPPORTED_SCHEMA:
        return "unsupported_schema"
    if status is RunHistoryStatus.STORAGE_UNAVAILABLE:
        return "storage_unavailable"
    if status in {RunHistoryStatus.DATABASE_CORRUPT_OR_LOCKED, RunHistoryStatus.DATABASE_LOCKED}:
        return "database_locked"
    if status is RunHistoryStatus.CORRUPT_DATABASE:
        return "corrupt_database"
    if status is RunHistoryStatus.READ_ONLY:
        return "read_only"
    return "internal_storage_failure"
