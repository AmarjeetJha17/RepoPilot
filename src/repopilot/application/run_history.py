"""Read-only application service for previously recorded workflow reports."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from enum import StrEnum
from pathlib import Path
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from repopilot.persistence.run_history import (
    MAX_HISTORY_LIST_LIMIT,
    RunHistoryRepository,
    RunHistoryResult,
    RunHistoryStatus,
    RunRecord,
)
from repopilot.persistence.sqlite_storage import (
    SQLiteRunHistoryRepository,
    StorageConfig,
    StorageOpenResult,
    StorageOpenStatus,
)


class HistoryReadStatus(StrEnum):
    LISTED = "listed"
    DATABASE_MISSING = "database_missing"
    FOUND = "found"
    NOT_FOUND = "not_found"
    INVALID_LIMIT = "invalid_limit"
    INVALID_UUID = "invalid_uuid"
    INVALID_INPUT = "invalid_input"
    CANCELLED = "cancelled"
    UNSAFE_STORAGE = "unsafe_storage"
    UNSUPPORTED_FILESYSTEM = "unsupported_filesystem"
    UNSUPPORTED_SCHEMA = "unsupported_schema"
    UNKNOWN_REVISION = "unknown_revision"
    MISSING_MIGRATION_METADATA = "missing_migration_metadata"
    MIGRATION_FAILED = "migration_failed"
    CORRUPT_DATABASE = "corrupt_database"
    DATABASE_LOCKED = "database_locked"
    STORAGE_UNAVAILABLE = "storage_unavailable"
    INTERNAL_STORAGE_FAILURE = "internal_storage_failure"


class HistoryOperation(StrEnum):
    HISTORY = "history"
    SHOW = "show"


class HistoryReadResult(BaseModel):
    """Bounded result containing only validated RunRecord projection fields."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)

    operation: HistoryOperation
    status: HistoryReadStatus
    run_id: UUID | None = None
    record: RunRecord | None = None
    records: tuple[RunRecord, ...] = Field(default=(), max_length=MAX_HISTORY_LIST_LIMIT)
    requested_limit: int | None = Field(default=None, ge=1, le=MAX_HISTORY_LIST_LIMIT)

    @model_validator(mode="after")
    def result_shape_is_consistent(self) -> Self:
        if self.status is HistoryReadStatus.LISTED:
            if (
                self.operation is not HistoryOperation.HISTORY
                or self.run_id is not None
                or self.record is not None
                or self.requested_limit is None
                or len(self.records) > self.requested_limit
            ):
                raise ValueError("invalid_list_result")
            ordered = tuple(
                sorted(
                    self.records, key=lambda item: (item.recorded_at, item.run_id.hex), reverse=True
                )
            )
            if ordered != self.records:
                raise ValueError("history_result_must_be_ordered")
        elif self.status is HistoryReadStatus.FOUND:
            if (
                self.operation is not HistoryOperation.SHOW
                or self.run_id is None
                or self.record is None
                or self.record.run_id != self.run_id
                or self.records
                or self.requested_limit is not None
            ):
                raise ValueError("invalid_found_result")
        elif self.status is HistoryReadStatus.NOT_FOUND:
            if (
                self.operation is not HistoryOperation.SHOW
                or self.run_id is None
                or self.record is not None
                or self.records
                or self.requested_limit is not None
            ):
                raise ValueError("invalid_not_found_result")
        elif self.status is HistoryReadStatus.INVALID_UUID:
            if (
                self.operation is not HistoryOperation.SHOW
                or self.run_id is not None
                or self.record is not None
                or self.records
                or self.requested_limit is not None
            ):
                raise ValueError("invalid_uuid_result_shape")
        elif self.status is HistoryReadStatus.INVALID_INPUT:
            if (
                self.run_id is not None
                or self.record is not None
                or self.records
                or self.requested_limit is not None
            ):
                raise ValueError("invalid_input_result_shape")
        elif self.status is HistoryReadStatus.INVALID_LIMIT:
            if (
                self.operation is not HistoryOperation.HISTORY
                or self.run_id is not None
                or self.record is not None
                or self.records
                or self.requested_limit is not None
            ):
                raise ValueError("invalid_limit_result_shape")
        elif self.status is HistoryReadStatus.DATABASE_MISSING:
            if self.record is not None or self.records:
                raise ValueError("missing_database_cannot_include_records")
            if self.operation is HistoryOperation.HISTORY:
                if self.run_id is not None or self.requested_limit is None:
                    raise ValueError("missing_history_requires_limit")
            elif self.run_id is None or self.requested_limit is not None:
                raise ValueError("missing_show_requires_run_id")
        elif self.record is not None or self.records:
            raise ValueError("failure_result_cannot_include_records")
        return self


StorageConfigFactory = Callable[[], StorageConfig]
StorageOpener = Callable[[StorageConfig], StorageOpenResult]


class RunHistoryReader:
    """Read existing history using only the verified repository read-only opener."""

    def __init__(
        self,
        *,
        storage_config_factory: StorageConfigFactory | None = None,
        storage_opener: StorageOpener | None = None,
    ) -> None:
        self._storage_config_factory = storage_config_factory or self._default_storage_config
        self._storage_opener = storage_opener or SQLiteRunHistoryRepository.open_read_only

    @staticmethod
    def _default_storage_config() -> StorageConfig:
        working_directory = Path.cwd().resolve(strict=True)
        for candidate in (working_directory, *working_directory.parents):
            try:
                (candidate / ".git").lstat()
            except FileNotFoundError:
                continue
            except OSError:
                return StorageConfig.default_for(working_directory)
            return StorageConfig.default_for(candidate)
        return StorageConfig.default_for(working_directory)

    def history(self, limit: int = 10) -> HistoryReadResult:
        if type(limit) is not int or not 1 <= limit <= MAX_HISTORY_LIST_LIMIT:
            return HistoryReadResult(
                operation=HistoryOperation.HISTORY,
                status=HistoryReadStatus.INVALID_LIMIT,
            )
        opened = self._open(HistoryOperation.HISTORY, requested_limit=limit)
        if isinstance(opened, HistoryReadResult):
            return opened
        repository = opened
        try:
            result = repository.list_recent(limit)
            mapped = self._map_list_result(result, limit)
        except KeyboardInterrupt:
            self._close_after_interrupt(repository)
            raise
        except Exception:
            mapped = HistoryReadResult(
                operation=HistoryOperation.HISTORY,
                status=HistoryReadStatus.INTERNAL_STORAGE_FAILURE,
                requested_limit=limit,
            )
        if not self._close_succeeded(repository):
            return HistoryReadResult(
                operation=HistoryOperation.HISTORY,
                status=HistoryReadStatus.INTERNAL_STORAGE_FAILURE,
                requested_limit=limit,
            )
        return mapped

    def show(self, run_id: str) -> HistoryReadResult:
        parsed_id = _parse_canonical_uuid(run_id)
        if parsed_id is None:
            return HistoryReadResult(
                operation=HistoryOperation.SHOW,
                status=HistoryReadStatus.INVALID_UUID,
            )
        opened = self._open(HistoryOperation.SHOW, run_id=parsed_id)
        if isinstance(opened, HistoryReadResult):
            return opened
        repository = opened
        try:
            result = repository.get(parsed_id)
            mapped = self._map_show_result(result, parsed_id)
        except KeyboardInterrupt:
            self._close_after_interrupt(repository)
            raise
        except Exception:
            mapped = HistoryReadResult(
                operation=HistoryOperation.SHOW,
                status=HistoryReadStatus.INTERNAL_STORAGE_FAILURE,
                run_id=parsed_id,
            )
        if not self._close_succeeded(repository):
            return HistoryReadResult(
                operation=HistoryOperation.SHOW,
                status=HistoryReadStatus.INTERNAL_STORAGE_FAILURE,
                run_id=parsed_id,
            )
        return mapped

    def _open(
        self,
        operation: HistoryOperation,
        *,
        requested_limit: int | None = None,
        run_id: UUID | None = None,
    ) -> RunHistoryRepository | HistoryReadResult:
        try:
            config = self._storage_config_factory()
        except KeyboardInterrupt:
            raise
        except (OSError, ValueError):
            return HistoryReadResult(
                operation=operation,
                status=HistoryReadStatus.UNSAFE_STORAGE,
                run_id=run_id,
                requested_limit=requested_limit,
            )
        except Exception:
            return HistoryReadResult(
                operation=operation,
                status=HistoryReadStatus.INTERNAL_STORAGE_FAILURE,
                run_id=run_id,
                requested_limit=requested_limit,
            )
        try:
            opened = self._storage_opener(config)
        except KeyboardInterrupt:
            raise
        except OSError:
            return HistoryReadResult(
                operation=operation,
                status=HistoryReadStatus.STORAGE_UNAVAILABLE,
                run_id=run_id,
                requested_limit=requested_limit,
            )
        except Exception:
            return HistoryReadResult(
                operation=operation,
                status=HistoryReadStatus.INTERNAL_STORAGE_FAILURE,
                run_id=run_id,
                requested_limit=requested_limit,
            )
        if opened.repository is not None:
            return opened.repository
        status = _open_status(opened.status)
        return HistoryReadResult(
            operation=operation,
            status=status,
            run_id=run_id,
            requested_limit=requested_limit,
        )

    @staticmethod
    def _close_succeeded(repository: RunHistoryRepository) -> bool:
        try:
            repository.close()
        except Exception:
            return False
        return True

    @staticmethod
    def _close_after_interrupt(repository: RunHistoryRepository) -> None:
        with suppress(Exception):
            repository.close()

    @staticmethod
    def _map_list_result(result: RunHistoryResult, limit: int) -> HistoryReadResult:
        if result.status is RunHistoryStatus.RECORDS_LISTED and result.requested_limit == limit:
            return HistoryReadResult(
                operation=HistoryOperation.HISTORY,
                status=HistoryReadStatus.LISTED,
                records=result.records,
                requested_limit=limit,
            )
        return HistoryReadResult(
            operation=HistoryOperation.HISTORY,
            status=_repository_status(result.status),
            requested_limit=limit,
        )

    @staticmethod
    def _map_show_result(result: RunHistoryResult, run_id: UUID) -> HistoryReadResult:
        if result.status is RunHistoryStatus.RECORD_FOUND:
            if (
                result.run_id == run_id
                and result.record is not None
                and result.record.run_id == run_id
            ):
                return HistoryReadResult(
                    operation=HistoryOperation.SHOW,
                    status=HistoryReadStatus.FOUND,
                    run_id=run_id,
                    record=result.record,
                )
            return HistoryReadResult(
                operation=HistoryOperation.SHOW,
                status=HistoryReadStatus.CORRUPT_DATABASE,
                run_id=run_id,
            )
        if result.status is RunHistoryStatus.NOT_FOUND:
            if result.run_id == run_id:
                return HistoryReadResult(
                    operation=HistoryOperation.SHOW,
                    status=HistoryReadStatus.NOT_FOUND,
                    run_id=run_id,
                )
            return HistoryReadResult(
                operation=HistoryOperation.SHOW,
                status=HistoryReadStatus.CORRUPT_DATABASE,
                run_id=run_id,
            )
        return HistoryReadResult(
            operation=HistoryOperation.SHOW,
            status=_repository_status(result.status),
            run_id=run_id,
        )


def _parse_canonical_uuid(value: object) -> UUID | None:
    if not isinstance(value, str) or len(value) != 36:
        return None
    try:
        parsed = UUID(value)
    except (ValueError, AttributeError):
        return None
    return parsed if str(parsed) == value else None


def _open_status(status: StorageOpenStatus) -> HistoryReadStatus:
    mapping = {
        StorageOpenStatus.DATABASE_MISSING: HistoryReadStatus.DATABASE_MISSING,
        StorageOpenStatus.UNSAFE_STORAGE_PATH: HistoryReadStatus.UNSAFE_STORAGE,
        StorageOpenStatus.UNSUPPORTED_FILESYSTEM: HistoryReadStatus.UNSUPPORTED_FILESYSTEM,
        StorageOpenStatus.UNSUPPORTED_SCHEMA: HistoryReadStatus.UNSUPPORTED_SCHEMA,
        StorageOpenStatus.UNKNOWN_REVISION: HistoryReadStatus.UNKNOWN_REVISION,
        StorageOpenStatus.MISSING_MIGRATION_METADATA: HistoryReadStatus.MISSING_MIGRATION_METADATA,
        StorageOpenStatus.MIGRATION_FAILED: HistoryReadStatus.MIGRATION_FAILED,
        StorageOpenStatus.CORRUPT_DATABASE: HistoryReadStatus.CORRUPT_DATABASE,
        StorageOpenStatus.DATABASE_LOCKED: HistoryReadStatus.DATABASE_LOCKED,
        StorageOpenStatus.STORAGE_UNAVAILABLE: HistoryReadStatus.STORAGE_UNAVAILABLE,
    }
    return mapping.get(status, HistoryReadStatus.INTERNAL_STORAGE_FAILURE)


def _repository_status(status: RunHistoryStatus) -> HistoryReadStatus:
    mapping = {
        RunHistoryStatus.NO_DATABASE: HistoryReadStatus.DATABASE_MISSING,
        RunHistoryStatus.NOT_FOUND: HistoryReadStatus.NOT_FOUND,
        RunHistoryStatus.UNSAFE_STORAGE_PATH: HistoryReadStatus.UNSAFE_STORAGE,
        RunHistoryStatus.UNSUPPORTED_SCHEMA: HistoryReadStatus.UNSUPPORTED_SCHEMA,
        RunHistoryStatus.DATABASE_LOCKED: HistoryReadStatus.DATABASE_LOCKED,
        RunHistoryStatus.CORRUPT_DATABASE: HistoryReadStatus.CORRUPT_DATABASE,
        RunHistoryStatus.DATABASE_CORRUPT_OR_LOCKED: HistoryReadStatus.CORRUPT_DATABASE,
        RunHistoryStatus.STORAGE_UNAVAILABLE: HistoryReadStatus.STORAGE_UNAVAILABLE,
        RunHistoryStatus.INTERNAL_STORAGE_FAILURE: HistoryReadStatus.INTERNAL_STORAGE_FAILURE,
        RunHistoryStatus.INVALID_RECORD: HistoryReadStatus.CORRUPT_DATABASE,
    }
    return mapping.get(status, HistoryReadStatus.INTERNAL_STORAGE_FAILURE)
