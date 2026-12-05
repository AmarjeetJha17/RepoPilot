"""Explicit Linux-only SQLite storage with descriptor-bound opens and Alembic migrations."""

from __future__ import annotations

import errno
import os
import re
import sqlite3
import stat
import sys
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import UUID

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import CheckConstraint, Integer, cast, create_engine, inspect, select, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.pool import NullPool

from repopilot.persistence.run_history import (
    MAX_HISTORY_LIST_LIMIT,
    RunHistoryResult,
    RunHistoryStatus,
    RunRecord,
)
from repopilot.persistence.schema import runs

_DATABASE_NAME = "repopilot.db"
_SUPPORTED_LOCAL_FILESYSTEMS = frozenset({"ext4", "xfs", "btrfs", "f2fs"})
_MAX_BUSY_TIMEOUT_MS = 1000
_DEFAULT_BUSY_TIMEOUT_MS = 250
_DATA_MODE = 0o700
_FILE_MODE = 0o600
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
_FILE_BASE_FLAGS = os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_CreatedDirectory = tuple[int, str, tuple[int, int]]
_BOOLEAN_COLUMNS = frozenset(
    {"provider_contacted", "verified", "source_unchanged", "repair_enabled"}
)


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Trusted local storage selection; environment variables are not consulted."""

    data_dir: Path
    source_repository: Path
    busy_timeout_ms: int = _DEFAULT_BUSY_TIMEOUT_MS

    def __post_init__(self) -> None:
        if not isinstance(self.data_dir, Path) or not isinstance(self.source_repository, Path):
            raise ValueError("unsafe_storage_path")
        for path in (self.data_dir, self.source_repository):
            if not path.is_absolute() or ".." in path.parts or "\x00" in str(path):
                raise ValueError("unsafe_storage_path")
        if (
            isinstance(self.busy_timeout_ms, bool)
            or not isinstance(self.busy_timeout_ms, int)
            or not 1 <= self.busy_timeout_ms <= _MAX_BUSY_TIMEOUT_MS
        ):
            raise ValueError("invalid_busy_timeout")
        try:
            source = self.source_repository.resolve(strict=True)
        except OSError as error:
            raise ValueError("unsafe_storage_path") from error
        data = Path(os.path.normpath(str(self.data_dir)))
        if data == Path("/") or not source.is_dir():
            raise ValueError("unsafe_storage_path")
        if data == source or data.is_relative_to(source):
            raise ValueError("storage_inside_source_repository")
        object.__setattr__(self, "data_dir", data)
        object.__setattr__(self, "source_repository", source)

    @classmethod
    def default_for(cls, source_repository: Path) -> StorageConfig:
        """Use the private Linux user-data directory for an explicitly supplied repository."""
        return cls(
            data_dir=Path.home() / ".local" / "share" / "repopilot",
            source_repository=source_repository,
        )

    @property
    def database_name(self) -> str:
        return _DATABASE_NAME

    @property
    def database_path(self) -> Path:
        return self.data_dir / self.database_name


class StorageOpenStatus(StrEnum):
    INITIALIZED = "initialized"
    CURRENT = "current"
    DATABASE_MISSING = "database_missing"
    UNSAFE_STORAGE_PATH = "unsafe_storage_path"
    UNSUPPORTED_FILESYSTEM = "unsupported_filesystem"
    UNSUPPORTED_SCHEMA = "unsupported_schema"
    UNKNOWN_REVISION = "unknown_revision"
    MISSING_MIGRATION_METADATA = "missing_migration_metadata"
    MIGRATION_FAILED = "migration_failed"
    CORRUPT_DATABASE = "corrupt_database"
    DATABASE_LOCKED = "database_locked"
    STORAGE_UNAVAILABLE = "storage_unavailable"
    INTERNAL_STORAGE_FAILURE = "internal_storage_failure"


@dataclass(frozen=True, slots=True)
class StorageOpenResult:
    """Opening outcome with no raw path or backend exception in its representation."""

    status: StorageOpenStatus
    repository: SQLiteRunHistoryRepository | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        has_repository = self.repository is not None
        if has_repository != (
            self.status in {StorageOpenStatus.INITIALIZED, StorageOpenStatus.CURRENT}
        ):
            raise ValueError("invalid_storage_open_result")


class _StorageFailure(Exception):
    def __init__(self, status: StorageOpenStatus) -> None:
        self.status = status
        super().__init__(status.value)


class SQLiteRunHistoryRepository:
    """SQLite implementation; the only class that opens the local database."""

    def __init__(
        self,
        config: StorageConfig,
        *,
        directory_fd: int,
        database_fd: int,
        engine: Engine,
        read_only: bool,
    ) -> None:
        self._config = config
        self._directory_fd = directory_fd
        self._database_fd = database_fd
        self._engine = engine
        self._read_only = read_only
        self._closed = False
        self._directory_identity = _identity(os.fstat(directory_fd))
        self._database_identity = _identity(os.fstat(database_fd))

    @classmethod
    def open_for_write(cls, config: StorageConfig) -> StorageOpenResult:
        """Explicitly create or validate the database and run trusted forward migrations."""
        return cls._open(config, read_only=False)

    @classmethod
    def open_read_only(cls, config: StorageConfig) -> StorageOpenResult:
        """Open an existing current schema without creating or migrating any file."""
        return cls._open(config, read_only=True)

    @classmethod
    def _open(cls, config: StorageConfig, *, read_only: bool) -> StorageOpenResult:
        if not sys.platform.startswith("linux") or os.name != "posix":
            return StorageOpenResult(StorageOpenStatus.UNSUPPORTED_FILESYSTEM)

        directory_fd: int | None = None
        database_fd: int | None = None
        engine: Engine | None = None
        created_database = False
        created_directories: list[_CreatedDirectory] = []
        status: StorageOpenStatus | None = None
        completed_successfully = False
        try:
            filesystem = _filesystem_type(config.data_dir)
            if filesystem not in _SUPPORTED_LOCAL_FILESYSTEMS:
                raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_FILESYSTEM)
            directory_fd = _open_data_directory(
                config,
                create=not read_only,
                created_directories=None if read_only else created_directories,
            )
            database_fd, created_database = _open_database_file(directory_fd, read_only=read_only)
            # Recheck after opening the database: a same-user process can change directory
            # permissions between the descriptor walk and the file open.
            _validate_data_directory(os.fstat(directory_fd))
            _validate_database_file(database_fd, allow_empty=created_database)
            if not created_database:
                _validate_absent_sidecars(directory_fd)
                if _journal_mode_from_header(database_fd) != "delete":
                    raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
            if created_database:
                os.fsync(database_fd)
                os.fsync(directory_fd)
            engine = _engine_for_fd(database_fd, config.busy_timeout_ms, read_only=read_only)
            if created_database:
                _run_initial_migration(engine)
                _check_database_revision(engine)
            else:
                _check_database_revision(engine)
            _validate_schema(engine)
            if not read_only and created_database:
                os.fsync(database_fd)
                os.fsync(directory_fd)
            repository = cls(
                config,
                directory_fd=directory_fd,
                database_fd=database_fd,
                engine=engine,
                read_only=read_only,
            )
            if not repository._binding_is_intact():
                raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH)
            directory_fd = database_fd = None
            engine = None
            completed_successfully = True
            return StorageOpenResult(
                StorageOpenStatus.INITIALIZED if created_database else StorageOpenStatus.CURRENT,
                repository,
            )
        except _StorageFailure as error:
            status = error.status
        except (OSError, DBAPIError, sqlite3.Error) as error:
            status = _classify_storage_exception(error)
        except Exception:
            status = StorageOpenStatus.INTERNAL_STORAGE_FAILURE
        finally:
            engine_disposed = True
            if engine is not None:
                try:
                    engine.dispose()
                except BaseException:
                    engine_disposed = False
            if not completed_successfully:
                cleanup_succeeded = engine_disposed
                if created_database and directory_fd is not None and database_fd is not None:
                    if not engine_disposed:
                        cleanup_succeeded = False
                    else:
                        cleanup_succeeded = (
                            _remove_created_database(directory_fd, database_fd)
                            and cleanup_succeeded
                        )
                cleanup_succeeded = (
                    _remove_created_directories(created_directories) and cleanup_succeeded
                )
                if not cleanup_succeeded and status is not None:
                    status = StorageOpenStatus.STORAGE_UNAVAILABLE
            else:
                _close_created_directory_handles(created_directories)
            try:
                if database_fd is not None:
                    os.close(database_fd)
            finally:
                if directory_fd is not None:
                    os.close(directory_fd)
        assert status is not None
        return StorageOpenResult(status)

    def close(self) -> None:
        if self._closed:
            return
        failure: BaseException | None = None
        try:
            self._engine.dispose()
        except BaseException as error:
            failure = error
        for descriptor in (self._database_fd, self._directory_fd):
            try:
                os.close(descriptor)
            except BaseException as error:
                if failure is None:
                    failure = error
        self._closed = True
        if failure is not None:
            raise failure

    def __enter__(self) -> SQLiteRunHistoryRepository:
        if self._closed:
            raise RuntimeError("storage_closed")
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def insert(self, record: RunRecord) -> RunHistoryResult:
        if self._read_only:
            return RunHistoryResult(status=RunHistoryStatus.READ_ONLY)
        if not self._binding_is_intact():
            return RunHistoryResult(status=RunHistoryStatus.UNSAFE_STORAGE_PATH)
        if type(record) is not RunRecord:
            return RunHistoryResult(status=RunHistoryStatus.INVALID_RECORD)
        try:
            validated = RunRecord.model_validate(record.model_dump(mode="python"))
            values = _record_values(validated)
            with self._engine.begin() as connection:
                connection.execute(runs.insert().values(**values))
            if not self._binding_is_intact():
                return RunHistoryResult(status=RunHistoryStatus.UNSAFE_STORAGE_PATH)
            return RunHistoryResult(
                status=RunHistoryStatus.RECORD_INSERTED,
                run_id=validated.run_id,
                record=validated,
            )
        except IntegrityError:
            if self._run_id_exists(record.run_id):
                return RunHistoryResult(
                    status=RunHistoryStatus.DUPLICATE_RUN_ID,
                    run_id=record.run_id,
                )
            return RunHistoryResult(status=RunHistoryStatus.INVALID_RECORD)
        except (ValueError, TypeError):
            return RunHistoryResult(status=RunHistoryStatus.INVALID_RECORD)
        except (OSError, DBAPIError, sqlite3.Error) as error:
            return RunHistoryResult(status=_repository_failure_status(error))
        except Exception:
            return RunHistoryResult(status=RunHistoryStatus.INTERNAL_STORAGE_FAILURE)

    def get(self, run_id: UUID) -> RunHistoryResult:
        if type(run_id) is not UUID:
            return RunHistoryResult(status=RunHistoryStatus.INVALID_RECORD)
        if not self._binding_is_intact():
            return RunHistoryResult(status=RunHistoryStatus.UNSAFE_STORAGE_PATH, run_id=run_id)
        try:
            with self._engine.connect() as connection:
                row = (
                    connection.execute(
                        select(*_record_columns()).where(runs.c.run_id == str(run_id))
                    )
                    .mappings()
                    .first()
                )
            if row is None:
                return RunHistoryResult(status=RunHistoryStatus.NOT_FOUND, run_id=run_id)
            record = _record_from_row(row)
            return RunHistoryResult(
                status=RunHistoryStatus.RECORD_FOUND,
                run_id=run_id,
                record=record,
            )
        except (ValueError, TypeError):
            return RunHistoryResult(status=RunHistoryStatus.INVALID_RECORD, run_id=run_id)
        except (OSError, DBAPIError, sqlite3.Error) as error:
            return RunHistoryResult(status=_repository_failure_status(error), run_id=run_id)
        except Exception:
            return RunHistoryResult(
                status=RunHistoryStatus.INTERNAL_STORAGE_FAILURE,
                run_id=run_id,
            )

    def list_recent(self, limit: int) -> RunHistoryResult:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= MAX_HISTORY_LIST_LIMIT
        ):
            return RunHistoryResult(status=RunHistoryStatus.INVALID_RECORD)
        if not self._binding_is_intact():
            return RunHistoryResult(status=RunHistoryStatus.UNSAFE_STORAGE_PATH)
        try:
            statement = (
                select(*_record_columns())
                .order_by(runs.c.recorded_at.desc(), runs.c.run_id.desc())
                .limit(limit)
            )
            with self._engine.connect() as connection:
                rows = connection.execute(statement).mappings().all()
            records = tuple(_record_from_row(row) for row in rows)
            return RunHistoryResult(
                status=RunHistoryStatus.RECORDS_LISTED,
                records=records,
                requested_limit=limit,
            )
        except (ValueError, TypeError):
            return RunHistoryResult(status=RunHistoryStatus.INVALID_RECORD)
        except (OSError, DBAPIError, sqlite3.Error) as error:
            return RunHistoryResult(status=_repository_failure_status(error))
        except Exception:
            return RunHistoryResult(status=RunHistoryStatus.INTERNAL_STORAGE_FAILURE)

    def _run_id_exists(self, run_id: UUID) -> bool:
        if not self._binding_is_intact():
            return False
        try:
            with self._engine.connect() as connection:
                return (
                    connection.execute(
                        select(runs.c.run_id).where(runs.c.run_id == str(run_id))
                    ).first()
                    is not None
                )
        except Exception:
            return False

    def _binding_is_intact(self) -> bool:
        if self._closed:
            return False
        try:
            directory_stat = os.fstat(self._directory_fd)
            database_stat = os.fstat(self._database_fd)
            if (
                _identity(directory_stat) != self._directory_identity
                or _identity(database_stat) != self._database_identity
            ):
                return False
            path_directory_fd = _open_data_directory(self._config, create=False)
            try:
                if _identity(os.fstat(path_directory_fd)) != self._directory_identity:
                    return False
            finally:
                os.close(path_directory_fd)
            named_database = os.stat(
                self._config.database_name,
                dir_fd=self._directory_fd,
                follow_symlinks=False,
            )
            _validate_data_directory(directory_stat)
            return (
                stat.S_ISREG(named_database.st_mode)
                and named_database.st_nlink == 1
                and _identity(named_database) == self._database_identity
                and named_database.st_uid == os.geteuid()
                and stat.S_IMODE(named_database.st_mode) == _FILE_MODE
            )
        except (OSError, _StorageFailure):
            return False


def _identity(metadata: os.stat_result) -> tuple[int, int]:
    return metadata.st_dev, metadata.st_ino


def _remove_created_database(directory_fd: int, database_fd: int) -> bool:
    """Remove only the database inode created by this open attempt."""
    try:
        named = os.stat(_DATABASE_NAME, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    opened = os.fstat(database_fd)
    if (
        not stat.S_ISREG(named.st_mode)
        or named.st_nlink != 1
        or _identity(named) != _identity(opened)
    ):
        return False
    try:
        os.unlink(_DATABASE_NAME, dir_fd=directory_fd)
        os.fsync(directory_fd)
    except OSError:
        return False
    return True


def _remove_created_directories(created: list[_CreatedDirectory]) -> bool:
    succeeded = True
    while created:
        parent_fd, name, identity = created.pop()
        try:
            try:
                named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(named.st_mode) or _identity(named) != identity:
                succeeded = False
                continue
            os.rmdir(name, dir_fd=parent_fd)
            os.fsync(parent_fd)
        except OSError:
            succeeded = False
        finally:
            os.close(parent_fd)
    return succeeded


def _close_created_directory_handles(created: list[_CreatedDirectory]) -> None:
    while created:
        parent_fd, _, _ = created.pop()
        os.close(parent_fd)


def _open_data_directory(
    config: StorageConfig,
    *,
    create: bool,
    created_directories: list[_CreatedDirectory] | None = None,
) -> int:
    current_fd = os.open("/", _DIRECTORY_FLAGS)
    parts = config.data_dir.parts[1:]
    next_fd: int | None = None
    try:
        for index, component in enumerate(parts):
            is_target = index == len(parts) - 1
            created = False
            try:
                next_fd = os.open(component, _DIRECTORY_FLAGS, dir_fd=current_fd)
            except FileNotFoundError:
                if not create:
                    raise _StorageFailure(StorageOpenStatus.DATABASE_MISSING) from None
                try:
                    os.mkdir(component, mode=_DATA_MODE, dir_fd=current_fd)
                    created = True
                    if created_directories is not None:
                        metadata = os.stat(component, dir_fd=current_fd, follow_symlinks=False)
                        created_directories.append(
                            (os.dup(current_fd), component, _identity(metadata))
                        )
                    os.fsync(current_fd)
                except FileExistsError:
                    pass
                next_fd = os.open(component, _DIRECTORY_FLAGS, dir_fd=current_fd)
            except OSError as error:
                if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH) from error
                raise
            metadata = os.fstat(next_fd)
            if not stat.S_ISDIR(metadata.st_mode):
                raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH)
            if created:
                os.fchmod(next_fd, _DATA_MODE)
                os.fsync(next_fd)
            if is_target:
                _validate_data_directory(metadata)
            else:
                _validate_parent_directory(metadata)
            os.close(current_fd)
            current_fd = next_fd
            next_fd = None
        return current_fd
    except BaseException:
        if next_fd is not None:
            os.close(next_fd)
        os.close(current_fd)
        raise


def _validate_parent_directory(metadata: os.stat_result) -> None:
    if metadata.st_uid not in {0, os.geteuid()}:
        raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH)
    mode = stat.S_IMODE(metadata.st_mode)
    writable_by_others = bool(mode & 0o022)
    safe_sticky_root = metadata.st_uid == 0 and bool(mode & stat.S_ISVTX)
    if writable_by_others and not safe_sticky_root:
        raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH)


def _validate_data_directory(metadata: os.stat_result) -> None:
    if (
        metadata.st_uid != os.geteuid()
        or stat.S_IMODE(metadata.st_mode) != _DATA_MODE
        or metadata.st_nlink < 2
    ):
        raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH)


def _open_database_file(directory_fd: int, *, read_only: bool) -> tuple[int, bool]:
    if read_only:
        read_descriptor: int | None = None
        try:
            read_descriptor = os.open(
                _DATABASE_NAME, os.O_RDONLY | _FILE_BASE_FLAGS, dir_fd=directory_fd
            )
        except FileNotFoundError as error:
            raise _StorageFailure(StorageOpenStatus.DATABASE_MISSING) from error
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH) from error
            raise
        try:
            _validate_database_file(read_descriptor, allow_empty=False)
        except BaseException:
            os.close(read_descriptor)
            raise
        return read_descriptor, False

    descriptor: int | None = None
    created = False
    try:
        try:
            descriptor = os.open(
                _DATABASE_NAME,
                os.O_RDWR | os.O_CREAT | os.O_EXCL | _FILE_BASE_FLAGS,
                _FILE_MODE,
                dir_fd=directory_fd,
            )
            created = True
            os.fchmod(descriptor, _FILE_MODE)
        except FileExistsError:
            descriptor = os.open(
                _DATABASE_NAME,
                os.O_RDWR | _FILE_BASE_FLAGS,
                dir_fd=directory_fd,
            )
        _validate_database_file(descriptor, allow_empty=created)
        return descriptor, created
    except OSError as error:
        if error.errno in {errno.ELOOP, errno.ENOTDIR}:
            if created and descriptor is not None:
                _remove_created_database(directory_fd, descriptor)
            if descriptor is not None:
                os.close(descriptor)
            raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH) from error
        if created and descriptor is not None:
            _remove_created_database(directory_fd, descriptor)
        if descriptor is not None:
            os.close(descriptor)
        raise
    except BaseException:
        if created and descriptor is not None:
            _remove_created_database(directory_fd, descriptor)
        if descriptor is not None:
            os.close(descriptor)
        raise


def _validate_database_file(descriptor: int, *, allow_empty: bool) -> None:
    metadata = os.fstat(descriptor)
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.geteuid()
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) != _FILE_MODE
    ):
        raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH)
    if allow_empty and metadata.st_size == 0:
        return
    if metadata.st_size == 0:
        raise _StorageFailure(StorageOpenStatus.MISSING_MIGRATION_METADATA)
    header = os.pread(descriptor, 100, 0)
    if len(header) < 100 or not header.startswith(b"SQLite format 3\x00"):
        raise _StorageFailure(StorageOpenStatus.CORRUPT_DATABASE)


def _engine_for_fd(database_fd: int, busy_timeout_ms: int, *, read_only: bool) -> Engine:
    mode = "ro" if read_only else "rw"
    uri = f"file:/proc/self/fd/{database_fd}?mode={mode}"
    timeout_seconds = busy_timeout_ms / 1000

    def creator() -> sqlite3.Connection:
        connection = sqlite3.connect(
            uri,
            uri=True,
            timeout=timeout_seconds,
            check_same_thread=False,
            isolation_level="DEFERRED",
        )
        connection.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys=ON")
        if read_only:
            connection.execute("PRAGMA query_only=ON")
        else:
            connection.execute("PRAGMA synchronous=FULL")
        return connection

    return create_engine("sqlite+pysqlite://", creator=creator, poolclass=NullPool)


def _validate_absent_sidecars(directory_fd: int) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        try:
            metadata = os.stat(
                f"{_DATABASE_NAME}{suffix}", dir_fd=directory_fd, follow_symlinks=False
            )
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
            raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH)
        if metadata.st_uid != os.geteuid() or stat.S_IMODE(metadata.st_mode) != _FILE_MODE:
            raise _StorageFailure(StorageOpenStatus.UNSAFE_STORAGE_PATH)
        raise _StorageFailure(StorageOpenStatus.DATABASE_LOCKED)


def _journal_mode_from_header(database_fd: int) -> str:
    """Inspect SQLite's read/write format bytes without opening SQLite or creating sidecars."""
    header = os.pread(database_fd, 100, 0)
    if len(header) < 100 or not header.startswith(b"SQLite format 3\x00"):
        raise _StorageFailure(StorageOpenStatus.CORRUPT_DATABASE)
    if header[18] == 1 and header[19] == 1:
        return "delete"
    if header[18] == 2 and header[19] == 2:
        return "wal"
    return "unsupported"


def _run_initial_migration(engine: Engine) -> None:
    config = _alembic_config()
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
    except Exception as error:
        status = _classify_storage_exception(error)
        if status is StorageOpenStatus.INTERNAL_STORAGE_FAILURE:
            status = StorageOpenStatus.MIGRATION_FAILED
        raise _StorageFailure(status) from None


def _alembic_config() -> Config:
    config = Config()
    config.set_main_option("script_location", "repopilot.persistence:migrations")
    config.attributes["connection"] = None
    return config


def _check_database_revision(engine: Engine) -> None:
    try:
        with engine.connect() as connection:
            quick_check = connection.exec_driver_sql("PRAGMA quick_check").scalar_one()
            journal_mode = connection.exec_driver_sql("PRAGMA journal_mode").scalar_one()
            if quick_check != "ok":
                raise _StorageFailure(StorageOpenStatus.CORRUPT_DATABASE)
            if str(journal_mode).casefold() != "delete":
                raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
            inspector = inspect(connection)
            tables = set(inspector.get_table_names())
            if "alembic_version" not in tables:
                raise _StorageFailure(StorageOpenStatus.MISSING_MIGRATION_METADATA)
            revisions = (
                connection.execute(text("SELECT version_num FROM alembic_version")).scalars().all()
            )
            if len(revisions) != 1:
                raise _StorageFailure(StorageOpenStatus.MISSING_MIGRATION_METADATA)
            version = revisions[0]
    except _StorageFailure:
        raise
    except Exception as error:
        raise _StorageFailure(_classify_storage_exception(error)) from None

    config = _alembic_config()
    try:
        script = ScriptDirectory.from_config(config)
        revision_ids = {revision.revision for revision in script.walk_revisions()}
        head = script.get_current_head()
    except Exception:
        raise _StorageFailure(StorageOpenStatus.INTERNAL_STORAGE_FAILURE) from None
    if version not in revision_ids:
        raise _StorageFailure(StorageOpenStatus.UNKNOWN_REVISION)
    if version != head:
        # No older schema is currently supported. Future migrations can add explicit forward paths.
        raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)


def _validate_schema(engine: Engine) -> None:
    try:
        with engine.connect() as connection:
            inspector = inspect(connection)
            if set(inspector.get_table_names()) != {"alembic_version", "runs"}:
                raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
            if inspector.get_view_names() or _has_triggers(connection):
                raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
            _validate_columns(inspector)
            _validate_indexes(inspector)
            _validate_constraints(inspector)
            migration_columns = inspector.get_columns("alembic_version")
            if (
                len(migration_columns) != 1
                or migration_columns[0]["name"] != "version_num"
                or str(migration_columns[0]["type"]).upper() != "VARCHAR(32)"
                or inspector.get_pk_constraint("alembic_version").get("constrained_columns")
                != ["version_num"]
            ):
                raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
    except _StorageFailure:
        raise
    except Exception as error:
        raise _StorageFailure(_classify_storage_exception(error)) from None


def _validate_columns(inspector: Any) -> None:
    expected = {column.name: column for column in runs.columns}
    actual_columns = inspector.get_columns("runs")
    if len(actual_columns) != len(expected) or {column["name"] for column in actual_columns} != set(
        expected
    ):
        raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
    for actual in actual_columns:
        expected_column = expected[actual["name"]]
        if (
            actual["type"]._type_affinity is not expected_column.type._type_affinity
            or getattr(actual["type"], "length", None)
            != getattr(expected_column.type, "length", None)
            or actual["nullable"] != expected_column.nullable
        ):
            raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
    primary_key = inspector.get_pk_constraint("runs")
    if primary_key.get("constrained_columns") != ["run_id"] or primary_key.get("name") != "pk_runs":
        raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)


def _validate_indexes(inspector: Any) -> None:
    actual = {index["name"]: index for index in inspector.get_indexes("runs")}
    expected_names = {"ix_runs_recorded_at_run_id", "ix_runs_status"}
    if set(actual) != expected_names:
        raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
    if actual["ix_runs_status"].get("column_names") != ["status"]:
        raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
    time_index = actual["ix_runs_recorded_at_run_id"]
    if time_index.get("column_names") != ["recorded_at", "run_id"]:
        raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
    sorting = time_index.get("column_sorting", {})
    if sorting and any(sorting.get(column) != ("desc",) for column in ("recorded_at", "run_id")):
        raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)


def _validate_constraints(inspector: Any) -> None:
    expected_names = {
        constraint.name
        for constraint in runs.constraints
        if constraint.__class__.__name__ == "CheckConstraint"
    }
    actual = inspector.get_check_constraints("runs")
    if {item["name"] for item in actual} != expected_names:
        raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)
    expected_sql = {
        constraint.name: _normalize_sql(str(constraint.sqltext))
        for constraint in runs.constraints
        if isinstance(constraint, CheckConstraint)
    }
    actual_sql = {item["name"]: _normalize_sql(item["sqltext"]) for item in actual}
    if actual_sql != expected_sql:
        raise _StorageFailure(StorageOpenStatus.UNSUPPORTED_SCHEMA)


def _normalize_sql(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold().replace('"', "")


def _has_triggers(connection: Connection) -> bool:
    return (
        connection.execute(
            text("SELECT 1 FROM sqlite_master WHERE type = :object_type LIMIT 1"),
            {"object_type": "trigger"},
        ).first()
        is not None
    )


def _record_values(record: RunRecord) -> dict[str, object]:
    values = record.model_dump(mode="python")
    values["run_id"] = str(record.run_id)
    values["recorded_at"] = record.recorded_at.isoformat(timespec="microseconds")
    return values


def _record_columns() -> tuple[Any, ...]:
    """Select booleans as raw integers so malformed values are not coerced by SQLAlchemy."""
    return tuple(
        cast(column, Integer).label(column.name) if column.name in _BOOLEAN_COLUMNS else column
        for column in runs.columns
    )


def _record_from_row(row: Any) -> RunRecord:
    values = dict(row)
    values["run_id"] = UUID(values["run_id"])
    values["recorded_at"] = datetime.fromisoformat(values["recorded_at"])
    for name in ("provider_contacted", "verified", "repair_enabled"):
        if type(values[name]) is not int or values[name] not in (0, 1):
            raise ValueError("invalid_stored_boolean")
        values[name] = bool(values[name])
    if values["source_unchanged"] is not None:
        if type(values["source_unchanged"]) is not int or values["source_unchanged"] not in (
            0,
            1,
        ):
            raise ValueError("invalid_stored_boolean")
        values["source_unchanged"] = bool(values["source_unchanged"])
    return RunRecord.model_validate(values)


def _filesystem_type(target: Path) -> str:
    """Return the nearest Linux mount's filesystem type, without following target links."""
    mountinfo = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    resolved = Path(os.path.abspath(target))
    candidates: list[tuple[int, str]] = []
    for line in mountinfo.splitlines():
        try:
            left, right = line.split(" - ", maxsplit=1)
            fields = left.split()
            filesystem = right.split()[0]
            mount_point = Path(
                re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), fields[4])
            )
        except (IndexError, ValueError):
            continue
        try:
            resolved.relative_to(mount_point)
        except ValueError:
            continue
        candidates.append((len(mount_point.parts), filesystem))
    return max(candidates, default=(0, "unknown"))[1]


def _classify_storage_exception(error: BaseException) -> StorageOpenStatus:
    if isinstance(error, _StorageFailure):
        return error.status
    if isinstance(error, OSError) and error.errno in {
        errno.ELOOP,
        errno.ENOTDIR,
        errno.EACCES,
        errno.EPERM,
    }:
        return StorageOpenStatus.UNSAFE_STORAGE_PATH
    message = str(getattr(error, "orig", error)).casefold()
    if any(token in message for token in ("database is locked", "database is busy", "locked")):
        return StorageOpenStatus.DATABASE_LOCKED
    if any(token in message for token in ("malformed", "not a database", "corrupt", "disk image")):
        return StorageOpenStatus.CORRUPT_DATABASE
    if any(
        token in message
        for token in ("disk is full", "readonly", "read-only", "disk i/o", "unable to open")
    ):
        return StorageOpenStatus.STORAGE_UNAVAILABLE
    if isinstance(error, (sqlite3.DatabaseError, DBAPIError)):
        return StorageOpenStatus.CORRUPT_DATABASE
    if isinstance(error, OSError):
        return StorageOpenStatus.STORAGE_UNAVAILABLE
    return StorageOpenStatus.INTERNAL_STORAGE_FAILURE


def _repository_failure_status(error: BaseException) -> RunHistoryStatus:
    mapped = _classify_storage_exception(error)
    if mapped is StorageOpenStatus.DATABASE_LOCKED:
        return RunHistoryStatus.DATABASE_LOCKED
    if mapped is StorageOpenStatus.UNSAFE_STORAGE_PATH:
        return RunHistoryStatus.UNSAFE_STORAGE_PATH
    if mapped is StorageOpenStatus.CORRUPT_DATABASE:
        return RunHistoryStatus.CORRUPT_DATABASE
    if mapped is StorageOpenStatus.STORAGE_UNAVAILABLE:
        return RunHistoryStatus.STORAGE_UNAVAILABLE
    return RunHistoryStatus.INTERNAL_STORAGE_FAILURE
