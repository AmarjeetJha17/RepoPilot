"""Trusted low-level replacement of one bound source file on supported Linux filesystems.

This module deliberately does not create consent or verification evidence. The writer is composed
with the approval service only by the application-only VerifiedSourceApplicationService; it is not
wired to a CLI, provider, or model tool.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import secrets
import stat
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from repopilot.application.source_application import (
    ApplicationDurabilityState,
    ApplicationMutationState,
    SourceApplicationStatus,
    SourceIntegrityState,
)
from repopilot.application.source_identity import (
    SourceDirectoryIdentity,
    SourceIdentitySnapshot,
    _repository_digest,
)
from repopilot.sandbox.workspace import (
    _CLOEXEC,
    _DIRECTORY,
    _NOFOLLOW,
    WorkspaceCleanupState,
    WorkspaceError,
    WorkspaceHandle,
    WorkspaceManager,
    _mount_points_under,
    _read_mount_points,
    workspace_identity_for_handle,
)

_INTENT_SEAL = object()
_HEX_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_SAFE_REASON = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SAFE_MODES = frozenset({0o600, 0o640, 0o644})
_ACTIVE_INTERRUPTION: ContextVar[list[bool] | None] = ContextVar(
    "source_writer_interruption", default=None
)


def _mark_interrupted() -> None:
    state = _ACTIVE_INTERRUPTION.get()
    if state is not None:
        state[0] = True


def _was_interrupted() -> bool:
    state = _ACTIVE_INTERRUPTION.get()
    return state is not None and state[0]


class SourceWriterFailure(StrEnum):
    """Bounded, non-sensitive source writer failure categories."""

    INVALID_INTENT = "source_write_intent_invalid"
    INVALID_PATH = "source_write_path_invalid"
    INVALID_REPLACEMENT = "source_write_replacement_invalid"
    LIMIT_EXCEEDED = "source_write_limit_exceeded"
    SOURCE_CHANGED = "source_write_source_changed"
    WORKSPACE_MISMATCH = "source_write_workspace_mismatch"
    UNSUPPORTED_PLATFORM = "source_write_platform_unsupported"
    UNSUPPORTED_FILESYSTEM = "source_write_filesystem_unsupported"
    UNSUPPORTED_METADATA = "source_write_metadata_unsupported"
    UNSUPPORTED_FILE_TYPE = "source_write_file_type_unsupported"
    UNSAFE_PERMISSIONS = "source_write_permissions_unsafe"
    OWNERSHIP_MISMATCH = "source_write_owner_mismatch"
    SYMLINK_REJECTED = "source_write_symlink_rejected"
    HARDLINK_REJECTED = "source_write_hardlink_rejected"
    MOUNT_CROSSING = "source_write_mount_crossing"
    IO_FAILURE = "source_write_io_failure"
    CANCELLED = "source_write_cancelled"
    MUTATION_OUTCOME_UNKNOWN = "source_write_mutation_outcome_unknown"
    READBACK_MISMATCH = "source_write_readback_mismatch"
    DURABILITY_UNCERTAIN = "source_write_durability_uncertain"
    CLEANUP_FAILED = "source_write_cleanup_failed"


@dataclass(frozen=True, slots=True)
class SourceWriterLimits:
    """Trusted per-file input and output bounds; the manager supplies the hard ceiling."""

    max_original_bytes: int
    max_replacement_bytes: int

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or value <= 0
            for value in (self.max_original_bytes, self.max_replacement_bytes)
        ):
            raise ValueError("trusted_source_writer_limits_invalid")


@dataclass(frozen=True, slots=True, init=False)
class SourceWriteIntent:
    """Sealed one-call request created by trusted application code, never a provider or CLI."""

    snapshot: SourceIdentitySnapshot
    relative_path: str
    expected_original_sha256: str
    replacement_sha256: str
    replacement_bytes: bytes
    repository_identity: str
    workspace_identity: str

    def __init__(
        self,
        snapshot: SourceIdentitySnapshot,
        relative_path: str,
        expected_original_sha256: str,
        replacement_sha256: str,
        replacement_bytes: bytes,
        repository_identity: str,
        workspace_identity: str,
        *,
        _seal: object,
    ) -> None:
        if _seal is not _INTENT_SEAL:
            raise ValueError(SourceWriterFailure.INVALID_INTENT.value)
        object.__setattr__(self, "snapshot", snapshot)
        object.__setattr__(self, "relative_path", relative_path)
        object.__setattr__(self, "expected_original_sha256", expected_original_sha256)
        object.__setattr__(self, "replacement_sha256", replacement_sha256)
        object.__setattr__(self, "replacement_bytes", bytes(replacement_bytes))
        object.__setattr__(self, "repository_identity", repository_identity)
        object.__setattr__(self, "workspace_identity", workspace_identity)


def _trusted_source_write_intent(
    snapshot: SourceIdentitySnapshot,
    relative_path: str,
    expected_original_sha256: str,
    replacement_sha256: str,
    replacement_bytes: bytes,
) -> SourceWriteIntent:
    """Internal factory for trusted application orchestration and synthetic tests."""
    if not isinstance(snapshot, SourceIdentitySnapshot):
        raise ValueError(SourceWriterFailure.INVALID_INTENT.value)
    return SourceWriteIntent(
        snapshot,
        relative_path,
        expected_original_sha256,
        replacement_sha256,
        replacement_bytes,
        snapshot.repository_identity,
        snapshot.workspace_identity,
        _seal=_INTENT_SEAL,
    )


@dataclass(frozen=True, slots=True)
class SourceWriteResult:
    """Redacted physical replacement facts without approval or verification claims."""

    status: SourceApplicationStatus
    mutation: ApplicationMutationState
    source_integrity: SourceIntegrityState
    durability: ApplicationDurabilityState
    source_path: str | None = None
    source_sha256: str | None = None
    replacement_sha256: str | None = None
    observed_source_sha256: str | None = None
    replacement_operation_attempted: bool = False
    replacement_operation_observed: bool | None = None
    readback_confirmed: bool | None = None
    file_fsync_completed: bool | None = None
    directory_fsync_completed: bool | None = None
    temporary_cleanup_succeeded: bool | None = None
    owned_descriptors_closed: bool | None = None
    cancelled: bool = False
    reason_code: str | None = None

    def __post_init__(self) -> None:
        if self.source_path is not None and not _valid_source_path(self.source_path):
            raise ValueError(SourceWriterFailure.INVALID_PATH.value)
        for digest in (self.source_sha256, self.replacement_sha256, self.observed_source_sha256):
            if digest is not None and _HEX_SHA256.fullmatch(digest) is None:
                raise ValueError(SourceWriterFailure.INVALID_INTENT.value)
        if self.reason_code is not None and _SAFE_REASON.fullmatch(self.reason_code) is None:
            raise ValueError(SourceWriterFailure.INVALID_INTENT.value)
        if type(self.replacement_operation_attempted) is not bool:
            raise ValueError("source_write_operation_attempt_fact_must_be_boolean")
        if self.replacement_operation_observed is True and not self.replacement_operation_attempted:
            raise ValueError("source_write_observation_requires_operation_attempt")
        if self.status in {SourceApplicationStatus.NOT_ATTEMPTED, SourceApplicationStatus.REJECTED}:
            if (
                self.mutation is not ApplicationMutationState.NOT_ATTEMPTED
                or self.durability is not ApplicationDurabilityState.NOT_APPLICABLE
                or self.replacement_operation_observed is True
                or self.readback_confirmed is True
                or self.source_integrity is SourceIntegrityState.MATCHES_REPLACEMENT
            ):
                raise ValueError("source_write_pre_mutation_status_conflict")
        elif self.status is SourceApplicationStatus.MUTATION_ATTEMPTED_UNKNOWN:
            if (
                self.mutation
                not in {ApplicationMutationState.ATTEMPTED, ApplicationMutationState.UNKNOWN}
                or self.source_integrity is not SourceIntegrityState.UNKNOWN
                or self.durability
                not in {ApplicationDurabilityState.UNKNOWN, ApplicationDurabilityState.UNCERTAIN}
                or self.readback_confirmed is True
            ):
                raise ValueError("source_write_unknown_status_conflict")
        elif self.status is SourceApplicationStatus.APPLIED_CONFIRMED:
            if (
                self.mutation is not ApplicationMutationState.APPLIED
                or self.source_integrity is not SourceIntegrityState.MATCHES_REPLACEMENT
                or self.observed_source_sha256 != self.replacement_sha256
                or self.durability is not ApplicationDurabilityState.SYNCED
                or self.replacement_operation_observed is not True
                or self.readback_confirmed is not True
                or self.file_fsync_completed is not True
                or self.directory_fsync_completed is not True
                or self.temporary_cleanup_succeeded is not True
                or self.owned_descriptors_closed is not True
            ):
                raise ValueError("source_write_confirmed_status_incomplete")
        elif self.status is SourceApplicationStatus.APPLIED_DURABILITY_UNCERTAIN:
            if (
                self.mutation is not ApplicationMutationState.APPLIED
                or self.source_integrity is not SourceIntegrityState.MATCHES_REPLACEMENT
                or self.observed_source_sha256 != self.replacement_sha256
                or self.replacement_operation_observed is not True
                or self.readback_confirmed is not True
                or self.durability
                not in {ApplicationDurabilityState.UNCERTAIN, ApplicationDurabilityState.UNKNOWN}
                or (
                    self.file_fsync_completed is True
                    and self.directory_fsync_completed is True
                    and self.temporary_cleanup_succeeded is True
                    and self.owned_descriptors_closed is True
                )
            ):
                raise ValueError("source_write_uncertain_status_conflict")
        elif self.status is SourceApplicationStatus.POST_WRITE_INTEGRITY_FAILED and (
            self.mutation is not ApplicationMutationState.APPLIED
            or self.source_integrity is not SourceIntegrityState.MISMATCH
            or self.replacement_operation_observed is not True
            or self.readback_confirmed is not False
        ):
            raise ValueError("source_write_integrity_status_conflict")


class SourceWriterOperations(Protocol):
    """Injectable filesystem boundary; default implementation delegates to Linux os calls."""

    def open(
        self, path: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int: ...
    def stat(self, path: str, *, dir_fd: int, follow_symlinks: bool) -> os.stat_result: ...
    def fstat(self, descriptor: int) -> os.stat_result: ...
    def read(self, descriptor: int, size: int) -> bytes: ...
    def write(self, descriptor: int, content: bytes) -> int: ...
    def fsync(self, descriptor: int) -> None: ...
    def fchmod(self, descriptor: int, mode: int) -> None: ...
    def rename(self, source: str, target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None: ...
    def unlink(self, path: str, *, dir_fd: int) -> None: ...
    def listxattr(self, descriptor: int) -> list[str]: ...
    def close(self, descriptor: int) -> None: ...
    def filesystem_type(self, descriptor: int) -> str: ...
    def effective_uid(self) -> int: ...
    def effective_gid(self) -> int: ...


class SourceWriterError(ValueError):
    """Internal safe failure used to map a filesystem rejection to a stable result."""

    def __init__(
        self,
        reason: SourceWriterFailure,
        *,
        descriptors_closed: bool | None = None,
        cleanup_succeeded: bool | None = None,
        cancelled: bool = False,
    ) -> None:
        self.reason = reason
        self.descriptors_closed = descriptors_closed
        self.cleanup_succeeded = cleanup_succeeded
        self.cancelled = cancelled
        super().__init__(reason.value)


@dataclass(slots=True)
class _PinnedSourceTarget:
    """Open descriptors and identities held while a writer operation is in progress."""

    operations: SourceWriterOperations
    root_path: Path
    relative_path: str
    path_descriptors: list[int]
    parent_descriptors: list[int]
    target_descriptor: int
    root_stat: os.stat_result
    parent_stats: tuple[os.stat_result, ...]
    target_stat: os.stat_result
    target_content: bytes

    def close(self) -> bool:
        """Close all descriptors, continuing after an individual close error."""
        success = True
        descriptors = [
            self.target_descriptor,
            *reversed(self.parent_descriptors),
            *reversed(self.path_descriptors),
        ]
        seen: set[int] = set()
        for descriptor in descriptors:
            if descriptor < 0 or descriptor in seen:
                continue
            seen.add(descriptor)
            try:
                self.operations.close(descriptor)
            except KeyboardInterrupt:
                success = False
                _mark_interrupted()
            except Exception:
                success = False
        self.target_descriptor = -1
        self.parent_descriptors.clear()
        self.path_descriptors.clear()
        return success

    def __enter__(self) -> _PinnedSourceTarget:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class _TemporaryFileRecord:
    """Identity of an exclusive sibling temporary file still open by the writer."""

    name: str
    descriptor: int
    device: int
    inode: int
    owner: int
    group: int
    mode: int
    file_fsync_completed: bool


def _write_temporary(
    parent_fd: int,
    intent: SourceWriteIntent,
    target_metadata: os.stat_result,
    operations: SourceWriterOperations | None = None,
    *,
    is_cancelled: object | None = None,
) -> _TemporaryFileRecord:
    """Create, validate, write, and sync a private same-directory temporary file."""
    ops = operations or _SystemSourceWriterOperations()
    if _cancelled(is_cancelled):
        raise SourceWriterError(SourceWriterFailure.CANCELLED)
    name = f".repopilot-{secrets.token_hex(16)}.tmp"
    descriptor = -1
    record: _TemporaryFileRecord | None = None
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW | _CLOEXEC
        descriptor = ops.open(name, flags, 0o600, dir_fd=parent_fd)
        info = ops.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_dev != target_metadata.st_dev
            or info.st_nlink != 1
            or info.st_uid != ops.effective_uid()
            or info.st_gid != target_metadata.st_gid
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_size != 0
        ):
            raise SourceWriterError(SourceWriterFailure.UNSAFE_PERMISSIONS)
        _reject_xattrs(ops, descriptor)
        record = _TemporaryFileRecord(
            name=name,
            descriptor=descriptor,
            device=info.st_dev,
            inode=info.st_ino,
            owner=info.st_uid,
            group=info.st_gid,
            mode=stat.S_IMODE(info.st_mode),
            file_fsync_completed=False,
        )
        view = memoryview(intent.replacement_bytes)
        offset = 0
        while offset < len(view):
            if _cancelled(is_cancelled):
                raise SourceWriterError(SourceWriterFailure.CANCELLED)
            try:
                count = ops.write(descriptor, bytes(view[offset:]))
            except InterruptedError:
                continue
            if type(count) is not int or count <= 0 or count > len(view) - offset:
                raise SourceWriterError(SourceWriterFailure.IO_FAILURE)
            offset += count
        if (
            offset != len(intent.replacement_bytes)
            or _sha256(intent.replacement_bytes) != intent.replacement_sha256
        ):
            raise SourceWriterError(SourceWriterFailure.INVALID_REPLACEMENT)
        after = ops.fstat(descriptor)
        if (
            after.st_dev != record.device
            or after.st_ino != record.inode
            or after.st_uid != record.owner
            or after.st_gid != record.group
            or stat.S_IMODE(after.st_mode) != 0o600
            or after.st_size != len(intent.replacement_bytes)
        ):
            raise SourceWriterError(SourceWriterFailure.UNSAFE_PERMISSIONS)
        ops.fsync(descriptor)
        return _TemporaryFileRecord(
            name=record.name,
            descriptor=record.descriptor,
            device=record.device,
            inode=record.inode,
            owner=record.owner,
            group=record.group,
            mode=record.mode,
            file_fsync_completed=True,
        )
    except SourceWriterError as error:
        cleanup_ok = (
            True
            if descriptor < 0
            else _cleanup_temporary(
                parent_fd,
                record or _temporary_identity(name, descriptor, ops),
                ops,
            )
        )
        close_ok = _close_one(ops, descriptor)
        if not cleanup_ok or not close_ok:
            raise SourceWriterError(
                SourceWriterFailure.CLEANUP_FAILED,
                descriptors_closed=close_ok,
                cleanup_succeeded=cleanup_ok,
            ) from None
        error.descriptors_closed = close_ok
        error.cleanup_succeeded = cleanup_ok
        raise error
    except KeyboardInterrupt:
        cleanup_ok = (
            True
            if descriptor < 0
            else _cleanup_temporary(
                parent_fd,
                record or _temporary_identity(name, descriptor, ops),
                ops,
            )
        )
        close_ok = _close_one(ops, descriptor)
        raise SourceWriterError(
            SourceWriterFailure.CANCELLED
            if cleanup_ok and close_ok
            else SourceWriterFailure.CLEANUP_FAILED,
            descriptors_closed=close_ok,
            cleanup_succeeded=cleanup_ok,
            cancelled=True,
        ) from None
    except OSError:
        cleanup_ok = (
            True
            if descriptor < 0
            else _cleanup_temporary(
                parent_fd,
                record or _temporary_identity(name, descriptor, ops),
                ops,
            )
        )
        close_ok = _close_one(ops, descriptor)
        if not cleanup_ok or not close_ok:
            raise SourceWriterError(
                SourceWriterFailure.CLEANUP_FAILED,
                descriptors_closed=close_ok,
                cleanup_succeeded=cleanup_ok,
            ) from None
        raise SourceWriterError(SourceWriterFailure.IO_FAILURE) from None


def _temporary_identity(
    name: str, descriptor: int, operations: SourceWriterOperations
) -> _TemporaryFileRecord:
    try:
        info = operations.fstat(descriptor)
    except OSError:
        return _TemporaryFileRecord(name, descriptor, -1, -1, -1, -1, 0o600, False)
    return _TemporaryFileRecord(
        name,
        descriptor,
        info.st_dev,
        info.st_ino,
        info.st_uid,
        info.st_gid,
        stat.S_IMODE(info.st_mode),
        False,
    )


def _cleanup_temporary(
    parent_fd: int,
    record: _TemporaryFileRecord,
    operations: SourceWriterOperations | None = None,
) -> bool:
    """Unlink only the exact still-named inode created by this writer."""
    ops = operations or _SystemSourceWriterOperations()
    try:
        named = ops.stat(record.name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        # The temporary name is absent, so no owned temporary entry remains.
        return True
    except KeyboardInterrupt:
        _mark_interrupted()
        return False
    except OSError:
        return False
    except Exception:
        return False
    if (
        not stat.S_ISREG(named.st_mode)
        or named.st_dev != record.device
        or named.st_ino != record.inode
        or named.st_uid != record.owner
        or named.st_nlink != 1
    ):
        return False
    try:
        ops.unlink(record.name, dir_fd=parent_fd)
        try:
            ops.stat(record.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return True
        return False
    except KeyboardInterrupt:
        _mark_interrupted()
        return False
    except OSError:
        return False
    except Exception:
        return False


def _cancelled(callback: object | None) -> bool:
    if callback is None:
        return False
    if not callable(callback):
        return True
    try:
        return bool(callback())
    except Exception:
        return True


def _close_one(operations: SourceWriterOperations, descriptor: int) -> bool:
    if descriptor < 0:
        return True
    try:
        operations.close(descriptor)
        return True
    except KeyboardInterrupt:
        _mark_interrupted()
        return False
    except OSError:
        return False
    except Exception:
        return False


class _SystemSourceWriterOperations:
    """Production syscall adapter used only by the isolated trusted writer."""

    open = staticmethod(os.open)
    stat = staticmethod(os.stat)
    fstat = staticmethod(os.fstat)
    read = staticmethod(os.read)
    write = staticmethod(os.write)
    fsync = staticmethod(os.fsync)
    fchmod = staticmethod(os.fchmod)
    rename = staticmethod(os.rename)
    unlink = staticmethod(os.unlink)
    listxattr = staticmethod(os.listxattr)
    close = staticmethod(os.close)

    @staticmethod
    def filesystem_type(descriptor: int) -> str:
        try:
            descriptor_path = os.readlink(f"/proc/self/fd/{descriptor}")
            if not descriptor_path.startswith("/") or descriptor_path.endswith(" (deleted)"):
                return ""
            lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
        except OSError:
            return ""
        matching: list[tuple[int, str]] = []
        for line in lines:
            fields = line.split()
            if "-" not in fields:
                continue
            separator = fields.index("-")
            if separator < 6 or len(fields) <= separator + 1:
                continue
            mount_point = _decode_mount_field(fields[4])
            if descriptor_path == mount_point or descriptor_path.startswith(
                mount_point.rstrip("/") + "/"
            ):
                matching.append((len(mount_point), fields[separator + 1]))
        return max(matching)[1] if matching else ""

    @staticmethod
    def effective_uid() -> int:
        return os.geteuid()

    @staticmethod
    def effective_gid() -> int:
        return os.getegid()


class SourceFileWriter:
    """Manager-bound writer API; source mutation is not wired to product entry points."""

    def __init__(
        self,
        manager: WorkspaceManager,
        handle: WorkspaceHandle,
        limits: SourceWriterLimits,
        *,
        operations: SourceWriterOperations | None = None,
    ) -> None:
        if not isinstance(manager, WorkspaceManager) or not isinstance(handle, WorkspaceHandle):
            raise ValueError(SourceWriterFailure.WORKSPACE_MISMATCH.value)
        if not isinstance(limits, SourceWriterLimits):
            raise ValueError(SourceWriterFailure.LIMIT_EXCEEDED.value)
        if (
            limits.max_original_bytes > manager._limits.max_file_bytes
            or limits.max_replacement_bytes > manager._limits.max_file_bytes
        ):
            raise ValueError("trusted_source_writer_limit_exceeds_workspace")
        self._manager = manager
        self._handle = handle
        self._limits = limits
        self._operations = operations or _SystemSourceWriterOperations()

    def is_bound_to(self, manager: WorkspaceManager, handle: WorkspaceHandle) -> bool:
        """Return whether this writer is bound to the exact manager-owned handle objects."""
        return self._manager is manager and self._handle is handle

    def replace(
        self,
        intent: SourceWriteIntent,
        *,
        is_cancelled: object | None = None,
    ) -> SourceWriteResult:
        """Replace one bound source file and scope interruption facts to this call."""
        token = _ACTIVE_INTERRUPTION.set([False])
        try:
            return self._replace(intent, is_cancelled=is_cancelled)
        finally:
            _ACTIVE_INTERRUPTION.reset(token)

    def _replace(
        self,
        intent: SourceWriteIntent,
        *,
        is_cancelled: object | None = None,
    ) -> SourceWriteResult:
        """Atomically replace exactly the intent-bound source file and report observed facts."""
        failure = self._validate_intent(intent)
        if failure is not None:
            return self._rejected(intent, failure)
        try:
            pinned = self._pin_and_validate(intent)
        except SourceWriterError as error:
            return self._rejected(
                intent,
                error.reason,
                owned_descriptors_closed=error.descriptors_closed,
                cancelled=error.cancelled or error.reason is SourceWriterFailure.CANCELLED,
            )
        except KeyboardInterrupt:
            return self._rejected(intent, SourceWriterFailure.CANCELLED, cancelled=True)
        temporary: _TemporaryFileRecord | None = None
        readback_descriptor = -1
        mutation_attempted = False
        replacement_observed = False
        readback_confirmed = False
        final_file_sync = False
        directory_sync = False
        temporary_cleanup = False
        cancelled = False
        observed_digest: str | None = None
        reason: SourceWriterFailure | None = None
        try:
            if _cancelled(is_cancelled):
                raise SourceWriterError(SourceWriterFailure.CANCELLED)
            temporary = _write_temporary(
                pinned.parent_descriptors[-1],
                intent,
                pinned.target_stat,
                self._operations,
                is_cancelled=is_cancelled,
            )
            _final_revalidate(intent, pinned, self._operations, self._limits.max_original_bytes)
            _verify_temporary_name(
                self._operations,
                temporary,
                pinned.parent_descriptors[-1],
                len(intent.replacement_bytes),
            )
            if _cancelled(is_cancelled):
                raise SourceWriterError(SourceWriterFailure.CANCELLED)

            target_name = intent.relative_path.split("/")[-1]
            parent_fd = pinned.parent_descriptors[-1]
            mutation_attempted = True
            rename_error = False
            try:
                self._operations.rename(
                    temporary.name,
                    target_name,
                    src_dir_fd=parent_fd,
                    dst_dir_fd=parent_fd,
                )
            except KeyboardInterrupt:
                rename_error = True
                cancelled = True
            except OSError:
                rename_error = True
            replacement_observed = _named_inode_matches(
                self._operations,
                target_name,
                parent_fd,
                temporary.device,
                temporary.inode,
            )
            if not replacement_observed:
                original_still_named = _named_inode_matches(
                    self._operations,
                    target_name,
                    parent_fd,
                    pinned.target_stat.st_dev,
                    pinned.target_stat.st_ino,
                )
                temporary_still_named = _named_inode_matches(
                    self._operations,
                    temporary.name,
                    parent_fd,
                    temporary.device,
                    temporary.inode,
                )
                if original_still_named and temporary_still_named and rename_error:
                    reason = (
                        SourceWriterFailure.CANCELLED
                        if cancelled
                        else SourceWriterFailure.IO_FAILURE
                    )
                else:
                    reason = SourceWriterFailure.MUTATION_OUTCOME_UNKNOWN
                temporary_cleanup = _cleanup_temporary(parent_fd, temporary, self._operations)
                closed = _close_one(self._operations, temporary.descriptor) and pinned.close()
                if reason is SourceWriterFailure.MUTATION_OUTCOME_UNKNOWN:
                    return self._unknown_result(
                        intent,
                        cancelled=cancelled or _cancelled(is_cancelled),
                        cleanup=temporary_cleanup,
                        descriptors_closed=closed,
                    )
                return self._rejected(
                    intent,
                    reason,
                    source_integrity=SourceIntegrityState.UNKNOWN,
                    owned_descriptors_closed=closed,
                    temporary_cleanup_succeeded=temporary_cleanup,
                    cancelled=cancelled,
                    replacement_operation_attempted=True,
                )

            # The rename is observed. Never describe later errors as no mutation.
            cancelled = cancelled or _cancelled(is_cancelled)
            try:
                self._operations.fchmod(
                    temporary.descriptor, stat.S_IMODE(pinned.target_stat.st_mode)
                )
                cancelled = cancelled or _cancelled(is_cancelled)
                self._operations.fsync(temporary.descriptor)
                final_file_sync = True
            except OSError:
                final_file_sync = False
            except KeyboardInterrupt:
                final_file_sync = False
                cancelled = True
            cancelled = cancelled or _cancelled(is_cancelled)
            try:
                self._operations.fsync(parent_fd)
                directory_sync = True
            except OSError:
                directory_sync = False
            except KeyboardInterrupt:
                directory_sync = False
                cancelled = True
            cancelled = cancelled or _cancelled(is_cancelled)
            temporary_cleanup = not _name_exists(self._operations, temporary.name, parent_fd)

            (
                readback_descriptor,
                readback_bytes,
                readback_metadata_ok,
                readback_interrupted,
            ) = _read_installed_target(
                self._operations,
                parent_fd,
                target_name,
                temporary,
                pinned.target_stat,
                self._limits.max_replacement_bytes,
            )
            cancelled = cancelled or readback_interrupted
            parent_mapping_ok = _parent_mapping_matches(self._operations, pinned)
            readback_metadata_ok = readback_metadata_ok and parent_mapping_ok
            if readback_bytes is not None:
                observed_digest = _sha256(readback_bytes)
            readback_confirmed = bool(
                readback_metadata_ok
                and readback_bytes is not None
                and observed_digest == intent.replacement_sha256
                and readback_bytes == intent.replacement_bytes
            )
            cancelled = cancelled or _cancelled(is_cancelled)
        except SourceWriterError as error:
            reason = error.reason
            cancelled = error.cancelled or error.reason is SourceWriterFailure.CANCELLED
            if not mutation_attempted:
                if temporary is not None:
                    temporary_cleanup = _cleanup_temporary(
                        pinned.parent_descriptors[-1], temporary, self._operations
                    )
                else:
                    temporary_cleanup = (
                        True if error.cleanup_succeeded is None else error.cleanup_succeeded
                    )
                close_ok = (
                    _close_one(self._operations, temporary.descriptor)
                    if temporary is not None
                    else error.descriptors_closed is not False
                )
                close_ok = pinned.close() and close_ok
                return self._rejected(
                    intent,
                    error.reason
                    if temporary_cleanup or temporary is None
                    else SourceWriterFailure.CLEANUP_FAILED,
                    source_integrity=SourceIntegrityState.UNKNOWN,
                    owned_descriptors_closed=close_ok,
                    temporary_cleanup_succeeded=temporary_cleanup,
                    cancelled=cancelled,
                )
        except KeyboardInterrupt:
            if mutation_attempted:
                if temporary is not None:
                    replacement_observed = _named_inode_matches(
                        self._operations,
                        intent.relative_path.split("/")[-1],
                        pinned.parent_descriptors[-1],
                        temporary.device,
                        temporary.inode,
                    )
                if replacement_observed and temporary is not None:
                    parent_fd = pinned.parent_descriptors[-1]
                    temporary_cleanup = not _name_exists(
                        self._operations, temporary.name, parent_fd
                    )
                    (
                        readback_descriptor,
                        readback_bytes,
                        readback_metadata_ok,
                        _,
                    ) = _read_installed_target(
                        self._operations,
                        parent_fd,
                        intent.relative_path.split("/")[-1],
                        temporary,
                        pinned.target_stat,
                        self._limits.max_replacement_bytes,
                    )
                    parent_mapping_ok = _parent_mapping_matches(self._operations, pinned)
                    readback_metadata_ok = readback_metadata_ok and parent_mapping_ok
                    observed_digest = (
                        _sha256(readback_bytes) if readback_bytes is not None else None
                    )
                    readback_confirmed = bool(
                        readback_metadata_ok
                        and readback_bytes == intent.replacement_bytes
                        and observed_digest == intent.replacement_sha256
                    )
                    readback_closed = (
                        True
                        if readback_descriptor < 0
                        else _close_one(self._operations, readback_descriptor)
                    )
                    temp_closed = _close_one(self._operations, temporary.descriptor)
                    close_ok = pinned.close() and temp_closed and readback_closed
                    if readback_confirmed:
                        fully_complete = (
                            final_file_sync and directory_sync and temporary_cleanup and close_ok
                        )
                        return self._applied_result(
                            intent,
                            status=(
                                SourceApplicationStatus.APPLIED_CONFIRMED
                                if fully_complete
                                else SourceApplicationStatus.APPLIED_DURABILITY_UNCERTAIN
                            ),
                            source_integrity=SourceIntegrityState.MATCHES_REPLACEMENT,
                            durability=(
                                ApplicationDurabilityState.SYNCED
                                if fully_complete
                                else ApplicationDurabilityState.UNCERTAIN
                            ),
                            observed_digest=observed_digest,
                            replacement_observed=True,
                            readback=True,
                            file_sync=final_file_sync,
                            directory_sync=directory_sync,
                            cleanup=temporary_cleanup,
                            descriptors_closed=close_ok,
                            cancelled=True,
                            reason=(None if fully_complete else SourceWriterFailure.CANCELLED),
                        )
                    if (
                        not parent_mapping_ok
                        or readback_bytes is None
                        or observed_digest == intent.replacement_sha256
                    ):
                        return self._unknown_result(
                            intent,
                            cancelled=True,
                            cleanup=temporary_cleanup,
                            descriptors_closed=close_ok,
                            replacement_observed=True,
                        )
                    return self._applied_result(
                        intent,
                        status=SourceApplicationStatus.POST_WRITE_INTEGRITY_FAILED,
                        source_integrity=SourceIntegrityState.MISMATCH,
                        durability=ApplicationDurabilityState.UNCERTAIN,
                        observed_digest=observed_digest,
                        replacement_observed=True,
                        readback=False,
                        file_sync=final_file_sync,
                        directory_sync=directory_sync,
                        cleanup=temporary_cleanup,
                        descriptors_closed=close_ok,
                        cancelled=True,
                        reason=SourceWriterFailure.READBACK_MISMATCH,
                    )
                temporary_cleanup = True
                if temporary is not None:
                    temporary_cleanup = _cleanup_temporary(
                        pinned.parent_descriptors[-1], temporary, self._operations
                    )
                    temp_closed = _close_one(self._operations, temporary.descriptor)
                else:
                    temp_closed = True
                readback_closed = (
                    True
                    if readback_descriptor < 0
                    else _close_one(self._operations, readback_descriptor)
                )
                close_ok = pinned.close() and temp_closed and readback_closed
                return self._unknown_result(
                    intent,
                    cancelled=True,
                    cleanup=temporary_cleanup,
                    descriptors_closed=close_ok,
                )
            if temporary is not None:
                temporary_cleanup = _cleanup_temporary(
                    pinned.parent_descriptors[-1], temporary, self._operations
                )
                temp_closed = _close_one(self._operations, temporary.descriptor)
            else:
                temporary_cleanup = True
                temp_closed = True
            closed = pinned.close() and temp_closed
            return self._rejected(
                intent,
                SourceWriterFailure.CANCELLED,
                source_integrity=SourceIntegrityState.UNKNOWN,
                owned_descriptors_closed=closed,
                temporary_cleanup_succeeded=temporary_cleanup,
                cancelled=True,
            )
        except OSError:
            reason = SourceWriterFailure.IO_FAILURE
            if not mutation_attempted:
                if temporary is not None:
                    temporary_cleanup = _cleanup_temporary(
                        pinned.parent_descriptors[-1], temporary, self._operations
                    )
                else:
                    temporary_cleanup = True
                close_ok = (
                    _close_one(self._operations, temporary.descriptor)
                    if temporary is not None
                    else True
                )
                close_ok = pinned.close() and close_ok
                return self._rejected(
                    intent,
                    reason
                    if temporary_cleanup or temporary is None
                    else SourceWriterFailure.CLEANUP_FAILED,
                    source_integrity=SourceIntegrityState.UNKNOWN,
                    owned_descriptors_closed=close_ok,
                    temporary_cleanup_succeeded=temporary_cleanup,
                )
        except Exception:
            cleanup_ok = True
            if temporary is not None:
                try:
                    cleanup_ok = _cleanup_temporary(
                        pinned.parent_descriptors[-1], temporary, self._operations
                    )
                except Exception:
                    cleanup_ok = False
            temp_closed = True
            if temporary is not None:
                try:
                    temp_closed = _close_one(self._operations, temporary.descriptor)
                except Exception:
                    temp_closed = False
            readback_closed = True
            if readback_descriptor >= 0:
                try:
                    readback_closed = _close_one(self._operations, readback_descriptor)
                except Exception:
                    readback_closed = False
            try:
                path_closed = pinned.close()
            except Exception:
                path_closed = False
            descriptors_closed = temp_closed and readback_closed and path_closed
            if mutation_attempted:
                return self._unknown_result(
                    intent,
                    cancelled=_cancelled(is_cancelled),
                    cleanup=cleanup_ok,
                    descriptors_closed=descriptors_closed,
                    replacement_observed=None,
                )
            return self._rejected(
                intent,
                SourceWriterFailure.CLEANUP_FAILED
                if not cleanup_ok or not descriptors_closed
                else SourceWriterFailure.IO_FAILURE,
                owned_descriptors_closed=descriptors_closed,
                temporary_cleanup_succeeded=cleanup_ok,
                cancelled=_cancelled(is_cancelled),
            )

        if temporary is None:
            # Defensive: mutation cannot be reached without a temp record.
            return self._rejected(intent, SourceWriterFailure.IO_FAILURE)
        if readback_descriptor >= 0:
            readback_closed = _close_one(self._operations, readback_descriptor)
        else:
            readback_closed = True
        temp_closed = _close_one(self._operations, temporary.descriptor)
        descriptors_closed = pinned.close() and temp_closed and readback_closed

        if not replacement_observed:
            return self._unknown_result(
                intent,
                cancelled=cancelled or _was_interrupted(),
                cleanup=temporary_cleanup,
                descriptors_closed=descriptors_closed,
            )
        if not readback_confirmed:
            if (
                not parent_mapping_ok
                or readback_bytes is None
                or observed_digest == intent.replacement_sha256
            ):
                return self._unknown_result(
                    intent,
                    cancelled=cancelled or _was_interrupted(),
                    cleanup=temporary_cleanup,
                    descriptors_closed=descriptors_closed,
                    replacement_observed=True,
                )
            return self._applied_result(
                intent,
                status=SourceApplicationStatus.POST_WRITE_INTEGRITY_FAILED,
                source_integrity=SourceIntegrityState.MISMATCH,
                durability=ApplicationDurabilityState.UNCERTAIN,
                observed_digest=observed_digest,
                replacement_observed=True,
                readback=False,
                file_sync=final_file_sync,
                directory_sync=directory_sync,
                cleanup=temporary_cleanup,
                descriptors_closed=descriptors_closed,
                cancelled=cancelled or _was_interrupted(),
                reason=SourceWriterFailure.READBACK_MISMATCH,
            )
        fully_complete = (
            final_file_sync and directory_sync and temporary_cleanup and descriptors_closed
        )
        return self._applied_result(
            intent,
            status=(
                SourceApplicationStatus.APPLIED_CONFIRMED
                if fully_complete
                else SourceApplicationStatus.APPLIED_DURABILITY_UNCERTAIN
            ),
            source_integrity=SourceIntegrityState.MATCHES_REPLACEMENT,
            durability=(
                ApplicationDurabilityState.SYNCED
                if fully_complete
                else ApplicationDurabilityState.UNCERTAIN
            ),
            observed_digest=observed_digest,
            replacement_observed=True,
            readback=True,
            file_sync=final_file_sync,
            directory_sync=directory_sync,
            cleanup=temporary_cleanup,
            descriptors_closed=descriptors_closed,
            cancelled=cancelled or _was_interrupted(),
            reason=(None if fully_complete else reason or SourceWriterFailure.DURABILITY_UNCERTAIN),
        )

    def _pin_and_validate(self, intent: SourceWriteIntent) -> _PinnedSourceTarget:
        """Open and retain root, parent, and target descriptors after exact snapshot checks."""
        if not sys.platform.startswith("linux") or not (_NOFOLLOW and _DIRECTORY and _CLOEXEC):
            raise SourceWriterError(SourceWriterFailure.UNSUPPORTED_PLATFORM)
        path_descriptors: list[int] = []
        parent_descriptors: list[int] = []
        target_descriptor = -1
        operations = self._operations
        root_path = self._handle.source_root
        try:
            if not root_path.is_absolute() or ".." in root_path.parts:
                raise SourceWriterError(SourceWriterFailure.WORKSPACE_MISMATCH)
            flags = os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC
            path_descriptors.append(operations.open(root_path.anchor, flags))
            for component in root_path.parts[1:]:
                parent_fd = path_descriptors[-1]
                try:
                    named_before = operations.stat(
                        component, dir_fd=parent_fd, follow_symlinks=False
                    )
                except OSError as error:
                    raise _filesystem_error(error, parent=True) from None
                if stat.S_ISLNK(named_before.st_mode):
                    raise SourceWriterError(SourceWriterFailure.SYMLINK_REJECTED)
                try:
                    child_fd = operations.open(component, flags, dir_fd=parent_fd)
                except OSError as error:
                    raise _filesystem_error(error, parent=True) from None
                path_descriptors.append(child_fd)
                opened = operations.fstat(child_fd)
                if not _same_stat(named_before, opened):
                    raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)

            root_fd = path_descriptors[-1]
            root_info = operations.fstat(root_fd)
            _check_directory(root_info, operations.effective_uid(), root_info.st_dev)
            if operations.filesystem_type(root_fd) not in {"ext4", "xfs", "btrfs", "tmpfs"}:
                raise SourceWriterError(SourceWriterFailure.UNSUPPORTED_FILESYSTEM)
            try:
                if _mount_points_under(root_path, _read_mount_points()):
                    raise SourceWriterError(SourceWriterFailure.MOUNT_CROSSING)
            except WorkspaceError:
                raise SourceWriterError(SourceWriterFailure.UNSUPPORTED_METADATA) from None
            if _repository_digest(root_path, root_info) != intent.repository_identity:
                raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)

            snapshot = intent.snapshot
            baseline = next(
                (item for item in self._handle.baseline.files if item.path == intent.relative_path),
                None,
            )
            if baseline is None or baseline.source_identity is None:
                raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
            if (
                baseline.source_identity.relative_path,
                baseline.source_identity.device,
                baseline.source_identity.inode,
                baseline.source_identity.owner,
                baseline.source_identity.group,
                baseline.source_identity.mode,
            ) != (
                snapshot.relative_path,
                snapshot.device,
                snapshot.inode,
                snapshot.owner,
                snapshot.group,
                snapshot.mode,
            ):
                raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
            if not _matches_directory_identity(snapshot.parent_chain[0], "", root_info):
                raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
            if (
                len(snapshot.parent_chain) != len(baseline.source_parent_chain)
                or len(snapshot.parent_chain) != 2
            ):
                raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
            expected_chain = snapshot.parent_chain[1:]
            if tuple(
                (item.relative_path, item.device, item.inode, item.owner, item.group, item.mode)
                for item in baseline.source_parent_chain[1:]
            ) != tuple(
                (item.relative_path, item.device, item.inode, item.owner, item.group, item.mode)
                for item in expected_chain
            ):
                raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)

            directory_fd = root_fd
            parent_stats: list[os.stat_result] = [root_info]
            for index, component in enumerate(intent.relative_path.split("/")[:-1]):
                try:
                    named = operations.stat(component, dir_fd=directory_fd, follow_symlinks=False)
                except OSError as error:
                    raise _filesystem_error(error, parent=True) from None
                if stat.S_ISLNK(named.st_mode):
                    raise SourceWriterError(SourceWriterFailure.SYMLINK_REJECTED)
                try:
                    directory_fd = operations.open(component, flags, dir_fd=directory_fd)
                except OSError as error:
                    raise _filesystem_error(error, parent=True) from None
                parent_descriptors.append(directory_fd)
                opened = operations.fstat(directory_fd)
                _check_directory(opened, operations.effective_uid(), root_info.st_dev)
                if not _same_stat(named, opened):
                    raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
                expected = snapshot.parent_chain[index + 1]
                if not _matches_directory_identity(expected, component, opened):
                    raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
                _reject_xattrs(operations, directory_fd)
                parent_stats.append(opened)

            if len(parent_stats) != len(snapshot.parent_chain):
                raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
            _reject_xattrs(operations, root_fd)
            name = intent.relative_path.split("/")[-1]
            try:
                named_target = operations.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            except OSError as error:
                raise _filesystem_error(error, parent=False) from None
            _check_target(named_target, operations.effective_uid(), root_info.st_dev)
            if named_target.st_size > self._limits.max_original_bytes:
                raise SourceWriterError(SourceWriterFailure.LIMIT_EXCEEDED)
            try:
                target_descriptor = operations.open(
                    name, os.O_RDONLY | _NOFOLLOW | _CLOEXEC, dir_fd=directory_fd
                )
            except OSError as error:
                raise _filesystem_error(error, parent=False) from None
            opened_target = operations.fstat(target_descriptor)
            _check_target(opened_target, operations.effective_uid(), root_info.st_dev)
            _reject_xattrs(operations, target_descriptor)
            if not _same_stat(named_target, opened_target):
                raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
            content = _read_bounded(operations, target_descriptor, self._limits.max_original_bytes)
            if b"\0" in content:
                raise SourceWriterError(SourceWriterFailure.UNSUPPORTED_METADATA)
            try:
                content.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                raise SourceWriterError(SourceWriterFailure.UNSUPPORTED_METADATA) from None
            after = operations.fstat(target_descriptor)
            named_after = operations.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if not _same_stat(opened_target, after) or not _same_stat(opened_target, named_after):
                raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
            _verify_parent_names(operations, root_fd, intent.relative_path, parent_descriptors)
            if (
                _sha256(content) != intent.expected_original_sha256
                or _sha256(content) != snapshot.content_sha256
                or len(content) != snapshot.size_bytes
                or not _matches_file_identity(snapshot, opened_target)
            ):
                raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
            _verify_path_descriptors(operations, root_path, path_descriptors)
            return _PinnedSourceTarget(
                operations,
                root_path,
                intent.relative_path,
                path_descriptors,
                parent_descriptors,
                target_descriptor,
                root_info,
                tuple(parent_stats),
                opened_target,
                content,
            )
        except KeyboardInterrupt:
            closed = _close_descriptors(
                operations, target_descriptor, parent_descriptors, path_descriptors
            )
            raise SourceWriterError(
                SourceWriterFailure.CANCELLED,
                descriptors_closed=closed,
                cancelled=True,
            ) from None
        except SourceWriterError as error:
            error.descriptors_closed = _close_descriptors(
                operations, target_descriptor, parent_descriptors, path_descriptors
            )
            raise error
        except OSError as error:
            closed = _close_descriptors(
                operations, target_descriptor, parent_descriptors, path_descriptors
            )
            mapped = _filesystem_error(error, parent=False)
            mapped.descriptors_closed = closed
            raise mapped from None
        except (ValueError, WorkspaceError):
            closed = _close_descriptors(
                operations, target_descriptor, parent_descriptors, path_descriptors
            )
            raise SourceWriterError(
                SourceWriterFailure.UNSUPPORTED_METADATA, descriptors_closed=closed
            ) from None
        except Exception:
            closed = _close_descriptors(
                operations, target_descriptor, parent_descriptors, path_descriptors
            )
            raise SourceWriterError(
                SourceWriterFailure.IO_FAILURE, descriptors_closed=closed
            ) from None

    def _validate_intent(self, intent: SourceWriteIntent) -> SourceWriterFailure | None:
        if not sys.platform.startswith("linux"):
            return SourceWriterFailure.UNSUPPORTED_PLATFORM
        if not isinstance(intent, SourceWriteIntent):
            return SourceWriterFailure.INVALID_INTENT
        try:
            active = self._manager.cleanup_state(self._handle) is WorkspaceCleanupState.ACTIVE
        except WorkspaceError:
            active = False
        if not active:
            return SourceWriterFailure.WORKSPACE_MISMATCH
        snapshot = intent.snapshot
        if (
            not isinstance(snapshot, SourceIdentitySnapshot)
            or intent.workspace_identity != workspace_identity_for_handle(self._handle)
            or snapshot.workspace_identity != intent.workspace_identity
            or intent.repository_identity != snapshot.repository_identity
        ):
            return SourceWriterFailure.WORKSPACE_MISMATCH
        if (
            not _valid_source_path(intent.relative_path)
            or intent.relative_path != snapshot.relative_path
        ):
            return SourceWriterFailure.INVALID_PATH
        if (
            not isinstance(intent.expected_original_sha256, str)
            or _HEX_SHA256.fullmatch(intent.expected_original_sha256) is None
            or intent.expected_original_sha256 != snapshot.content_sha256
            or snapshot.baseline_sha256 != snapshot.content_sha256
        ):
            return SourceWriterFailure.SOURCE_CHANGED
        content = intent.replacement_bytes
        if (
            not isinstance(content, bytes)
            or not content
            or len(content) > self._limits.max_replacement_bytes
        ):
            return SourceWriterFailure.INVALID_REPLACEMENT
        if b"\0" in content:
            return SourceWriterFailure.INVALID_REPLACEMENT
        try:
            content.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return SourceWriterFailure.INVALID_REPLACEMENT
        if (
            not isinstance(intent.replacement_sha256, str)
            or _HEX_SHA256.fullmatch(intent.replacement_sha256) is None
            or hashlib.sha256(content).hexdigest() != intent.replacement_sha256
        ):
            return SourceWriterFailure.INVALID_INTENT
        if snapshot.size_bytes > self._limits.max_original_bytes:
            return SourceWriterFailure.LIMIT_EXCEEDED
        return None

    def _rejected(
        self,
        intent: object,
        reason: str | SourceWriterFailure,
        *,
        source_integrity: SourceIntegrityState = SourceIntegrityState.UNKNOWN,
        owned_descriptors_closed: bool | None = True,
        temporary_cleanup_succeeded: bool = True,
        cancelled: bool = False,
        replacement_operation_attempted: bool = False,
    ) -> SourceWriteResult:
        path = intent.relative_path if isinstance(intent, SourceWriteIntent) else None
        safe_path = path if isinstance(path, str) and _valid_source_path(path) else None
        snapshot = intent.snapshot if isinstance(intent, SourceWriteIntent) else None
        original_hash = (
            snapshot.content_sha256 if isinstance(snapshot, SourceIdentitySnapshot) else None
        )
        replacement_hash = (
            intent.replacement_sha256 if isinstance(intent, SourceWriteIntent) else None
        )
        return SourceWriteResult(
            status=SourceApplicationStatus.REJECTED,
            mutation=ApplicationMutationState.NOT_ATTEMPTED,
            source_integrity=source_integrity,
            durability=ApplicationDurabilityState.NOT_APPLICABLE,
            source_path=safe_path,
            source_sha256=original_hash,
            replacement_sha256=(
                replacement_hash
                if isinstance(replacement_hash, str) and _HEX_SHA256.fullmatch(replacement_hash)
                else None
            ),
            replacement_operation_attempted=replacement_operation_attempted,
            replacement_operation_observed=False,
            temporary_cleanup_succeeded=temporary_cleanup_succeeded,
            owned_descriptors_closed=owned_descriptors_closed,
            cancelled=cancelled or _was_interrupted(),
            reason_code=reason.value if isinstance(reason, SourceWriterFailure) else reason,
        )

    def _unknown_result(
        self,
        intent: SourceWriteIntent,
        *,
        cancelled: bool,
        cleanup: bool,
        descriptors_closed: bool,
        replacement_observed: bool | None = None,
    ) -> SourceWriteResult:
        return self._applied_result(
            intent,
            status=SourceApplicationStatus.MUTATION_ATTEMPTED_UNKNOWN,
            source_integrity=SourceIntegrityState.UNKNOWN,
            durability=ApplicationDurabilityState.UNKNOWN,
            observed_digest=None,
            replacement_observed=replacement_observed,
            readback=None,
            file_sync=False,
            directory_sync=False,
            cleanup=cleanup,
            descriptors_closed=descriptors_closed,
            cancelled=cancelled or _was_interrupted(),
            reason=SourceWriterFailure.MUTATION_OUTCOME_UNKNOWN,
            mutation=ApplicationMutationState.UNKNOWN,
        )

    def _applied_result(
        self,
        intent: SourceWriteIntent,
        *,
        status: SourceApplicationStatus,
        source_integrity: SourceIntegrityState,
        durability: ApplicationDurabilityState,
        observed_digest: str | None,
        replacement_observed: bool | None,
        readback: bool | None,
        file_sync: bool,
        directory_sync: bool,
        cleanup: bool,
        descriptors_closed: bool,
        cancelled: bool,
        reason: SourceWriterFailure | None,
        mutation: ApplicationMutationState = ApplicationMutationState.APPLIED,
    ) -> SourceWriteResult:
        return SourceWriteResult(
            status=status,
            mutation=mutation,
            source_integrity=source_integrity,
            durability=durability,
            source_path=intent.relative_path,
            source_sha256=intent.expected_original_sha256,
            replacement_sha256=intent.replacement_sha256,
            observed_source_sha256=observed_digest,
            replacement_operation_attempted=True,
            replacement_operation_observed=replacement_observed,
            readback_confirmed=readback,
            file_fsync_completed=file_sync,
            directory_fsync_completed=directory_sync,
            temporary_cleanup_succeeded=cleanup,
            owned_descriptors_closed=descriptors_closed,
            cancelled=cancelled or _was_interrupted(),
            reason_code=reason.value if reason is not None else None,
        )


def _final_revalidate(
    intent: SourceWriteIntent,
    pinned: _PinnedSourceTarget,
    operations: SourceWriterOperations,
    max_original_bytes: int,
) -> None:
    """Recheck pinned identities and the named original immediately before rename."""
    _verify_path_descriptors(operations, pinned.root_path, pinned.path_descriptors)
    root_fd = pinned.path_descriptors[-1]
    root_now = operations.fstat(root_fd)
    if (
        not _same_stat(pinned.root_stat, root_now)
        or _repository_digest(pinned.root_path, root_now) != intent.repository_identity
    ):
        raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
    _verify_parent_names(operations, root_fd, intent.relative_path, pinned.parent_descriptors)
    for descriptor, expected in zip(
        [root_fd, *pinned.parent_descriptors], pinned.parent_stats, strict=True
    ):
        if not _same_directory_stat(expected, operations.fstat(descriptor)):
            raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)

    parent_fd = pinned.parent_descriptors[-1]
    name = intent.relative_path.split("/")[-1]
    named = operations.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    old_open = operations.fstat(pinned.target_descriptor)
    _check_target(named, operations.effective_uid(), pinned.root_stat.st_dev)
    if not _same_stat(pinned.target_stat, named) or not _same_stat(pinned.target_stat, old_open):
        raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
    descriptor = -1
    try:
        descriptor = operations.open(name, os.O_RDONLY | _NOFOLLOW | _CLOEXEC, dir_fd=parent_fd)
        current = operations.fstat(descriptor)
        if not _same_stat(named, current):
            raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
        content = _read_bounded(operations, descriptor, max_original_bytes)
        after = operations.fstat(descriptor)
        named_after = operations.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            not _same_stat(current, after)
            or not _same_stat(current, named_after)
            or _sha256(content) != intent.expected_original_sha256
        ):
            raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
    except OSError as error:
        raise _filesystem_error(error, parent=False) from None
    finally:
        if descriptor >= 0 and not _close_one(operations, descriptor):
            raise SourceWriterError(SourceWriterFailure.IO_FAILURE, descriptors_closed=False)


def _named_inode_matches(
    operations: SourceWriterOperations,
    name: str,
    parent_fd: int,
    device: int,
    inode: int,
) -> bool:
    try:
        info = operations.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except KeyboardInterrupt:
        _mark_interrupted()
        return False
    except OSError:
        return False
    except Exception:
        return False
    return stat.S_ISREG(info.st_mode) and (info.st_dev, info.st_ino) == (device, inode)


def _verify_temporary_name(
    operations: SourceWriterOperations,
    record: _TemporaryFileRecord,
    parent_fd: int,
    expected_size: int,
) -> None:
    try:
        named = operations.stat(record.name, dir_fd=parent_fd, follow_symlinks=False)
        opened = operations.fstat(record.descriptor)
    except OSError:
        raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED) from None
    if (
        not stat.S_ISREG(named.st_mode)
        or not _same_stat(named, opened)
        or (named.st_dev, named.st_ino, named.st_uid, named.st_gid)
        != (record.device, record.inode, record.owner, record.group)
        or named.st_nlink != 1
        or stat.S_IMODE(named.st_mode) != 0o600
        or named.st_size != expected_size
    ):
        raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
    _reject_xattrs(operations, record.descriptor)


def _name_exists(operations: SourceWriterOperations, name: str, parent_fd: int) -> bool:
    try:
        operations.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        return True
    except FileNotFoundError:
        return False
    except KeyboardInterrupt:
        _mark_interrupted()
        return True
    except OSError:
        return True
    except Exception:
        return True


def _read_installed_target(
    operations: SourceWriterOperations,
    parent_fd: int,
    name: str,
    temporary: _TemporaryFileRecord,
    target_metadata: os.stat_result,
    limit: int,
) -> tuple[int, bytes | None, bool, bool]:
    """Open the installed name without following links and verify identity and content."""
    descriptor = -1
    try:
        named = operations.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        descriptor = operations.open(name, os.O_RDONLY | _NOFOLLOW | _CLOEXEC, dir_fd=parent_fd)
        opened = operations.fstat(descriptor)
        required_mode = stat.S_IMODE(target_metadata.st_mode)
        metadata_ok = (
            stat.S_ISREG(opened.st_mode)
            and _same_stat(named, opened)
            and (opened.st_dev, opened.st_ino) == (temporary.device, temporary.inode)
            and opened.st_uid == temporary.owner
            and opened.st_gid == target_metadata.st_gid
            and opened.st_nlink == 1
            and stat.S_IMODE(opened.st_mode) == required_mode
            and opened.st_size <= limit
        )
        try:
            _reject_xattrs(operations, descriptor)
        except SourceWriterError:
            metadata_ok = False
        content = _read_bounded(operations, descriptor, limit)
        after = operations.fstat(descriptor)
        named_after = operations.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not _same_stat(opened, after) or not _same_stat(opened, named_after):
            metadata_ok = False
        try:
            content.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            metadata_ok = False
        return descriptor, content, metadata_ok, False
    except KeyboardInterrupt:
        _mark_interrupted()
        if descriptor >= 0 and not _close_one(operations, descriptor):
            return descriptor, None, False, True
        return -1, None, False, True
    except (OSError, SourceWriterError):
        if descriptor >= 0 and not _close_one(operations, descriptor):
            return descriptor, None, False, False
        return -1, None, False, False
    except Exception:
        if descriptor >= 0 and not _close_one(operations, descriptor):
            return descriptor, None, False, False
        return -1, None, False, False


def _parent_mapping_matches(
    operations: SourceWriterOperations, pinned: _PinnedSourceTarget
) -> bool:
    try:
        _verify_path_descriptors(operations, pinned.root_path, pinned.path_descriptors)
        _verify_parent_names(
            operations,
            pinned.path_descriptors[-1],
            pinned.relative_path,
            pinned.parent_descriptors,
        )
        return all(
            _same_directory_stat(expected, operations.fstat(descriptor))
            for descriptor, expected in zip(
                [pinned.path_descriptors[-1], *pinned.parent_descriptors],
                pinned.parent_stats,
                strict=True,
            )
        )
    except (OSError, SourceWriterError):
        return False
    except KeyboardInterrupt:
        _mark_interrupted()
        return False
    except Exception:
        return False


def _valid_source_path(value: object) -> bool:
    return (
        isinstance(value, str)
        and value.startswith("src/")
        and value.endswith(".py")
        and len(value.split("/")) == 2
        and all(part not in {"", ".", ".."} for part in value.split("/"))
        and "\\" not in value
        and ":" not in value
    )


def _decode_mount_field(value: str) -> str:
    for encoded, decoded in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
        value = value.replace(encoded, decoded)
    return value


def _filesystem_error(error: OSError, *, parent: bool) -> SourceWriterError:
    if error.errno == errno.ELOOP:
        return SourceWriterError(SourceWriterFailure.SYMLINK_REJECTED)
    if error.errno in {errno.ENOENT, errno.ENOTDIR}:
        return SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
    if error.errno == errno.EXDEV:
        return SourceWriterError(SourceWriterFailure.MOUNT_CROSSING)
    del parent
    return SourceWriterError(SourceWriterFailure.IO_FAILURE)


def _check_directory(info: os.stat_result, owner: int, device: int) -> None:
    if not stat.S_ISDIR(info.st_mode):
        raise SourceWriterError(SourceWriterFailure.UNSUPPORTED_FILE_TYPE)
    if info.st_dev != device:
        raise SourceWriterError(SourceWriterFailure.MOUNT_CROSSING)
    if info.st_uid != owner:
        raise SourceWriterError(SourceWriterFailure.OWNERSHIP_MISMATCH)
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH | stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX):
        raise SourceWriterError(SourceWriterFailure.UNSAFE_PERMISSIONS)


def _check_target(info: os.stat_result, owner: int, device: int) -> None:
    if stat.S_ISLNK(info.st_mode):
        raise SourceWriterError(SourceWriterFailure.SYMLINK_REJECTED)
    if not stat.S_ISREG(info.st_mode):
        raise SourceWriterError(SourceWriterFailure.UNSUPPORTED_FILE_TYPE)
    if info.st_dev != device:
        raise SourceWriterError(SourceWriterFailure.MOUNT_CROSSING)
    if info.st_nlink != 1:
        raise SourceWriterError(SourceWriterFailure.HARDLINK_REJECTED)
    if info.st_uid != owner:
        raise SourceWriterError(SourceWriterFailure.OWNERSHIP_MISMATCH)
    if stat.S_IMODE(info.st_mode) not in _SAFE_MODES:
        raise SourceWriterError(SourceWriterFailure.UNSAFE_PERMISSIONS)


def _reject_xattrs(operations: SourceWriterOperations, descriptor: int) -> None:
    try:
        if operations.listxattr(descriptor):
            raise SourceWriterError(SourceWriterFailure.UNSUPPORTED_METADATA)
    except SourceWriterError:
        raise
    except OSError:
        raise SourceWriterError(SourceWriterFailure.UNSUPPORTED_METADATA) from None


def _read_bounded(operations: SourceWriterOperations, descriptor: int, limit: int) -> bytes:
    content = bytearray()
    while len(content) <= limit:
        try:
            chunk = operations.read(descriptor, min(64 * 1024, limit + 1 - len(content)))
        except InterruptedError:
            continue
        if not chunk:
            return bytes(content)
        content.extend(chunk)
    raise SourceWriterError(SourceWriterFailure.LIMIT_EXCEEDED)


def _matches_directory_identity(
    expected: SourceDirectoryIdentity, relative_path: str, actual: os.stat_result
) -> bool:
    return (
        expected.relative_path,
        expected.device,
        expected.inode,
        expected.owner,
        expected.group,
        expected.mode,
    ) == (
        relative_path,
        actual.st_dev,
        actual.st_ino,
        actual.st_uid,
        actual.st_gid,
        stat.S_IMODE(actual.st_mode),
    )


def _matches_file_identity(snapshot: SourceIdentitySnapshot, actual: os.stat_result) -> bool:
    return (
        snapshot.device,
        snapshot.inode,
        snapshot.owner,
        snapshot.group,
        snapshot.mode,
        snapshot.size_bytes,
    ) == (
        actual.st_dev,
        actual.st_ino,
        actual.st_uid,
        actual.st_gid,
        stat.S_IMODE(actual.st_mode),
        actual.st_size,
    )


def _verify_path_descriptors(
    operations: SourceWriterOperations, root_path: Path, descriptors: list[int]
) -> None:
    for index, component in enumerate(root_path.parts[1:]):
        named = operations.stat(component, dir_fd=descriptors[index], follow_symlinks=False)
        opened = operations.fstat(descriptors[index + 1])
        if stat.S_ISLNK(named.st_mode) or not _same_stat(named, opened):
            raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)


def _verify_parent_names(
    operations: SourceWriterOperations,
    root_fd: int,
    relative_path: str,
    parent_descriptors: list[int],
) -> None:
    directory_fd = root_fd
    for index, component in enumerate(relative_path.split("/")[:-1]):
        named = operations.stat(component, dir_fd=directory_fd, follow_symlinks=False)
        opened = operations.fstat(parent_descriptors[index])
        if stat.S_ISLNK(named.st_mode) or not _same_stat(named, opened):
            raise SourceWriterError(SourceWriterFailure.SOURCE_CHANGED)
        directory_fd = parent_descriptors[index]


def _same_stat(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino) and (
        left.st_mode,
        left.st_uid,
        left.st_gid,
        left.st_nlink,
        left.st_size,
        left.st_mtime_ns,
        left.st_ctime_ns,
    ) == (
        right.st_mode,
        right.st_uid,
        right.st_gid,
        right.st_nlink,
        right.st_size,
        right.st_mtime_ns,
        right.st_ctime_ns,
    )


def _same_directory_stat(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        stat.S_ISDIR(left.st_mode)
        and stat.S_ISDIR(right.st_mode)
        and (left.st_dev, left.st_ino, left.st_uid, left.st_gid, stat.S_IMODE(left.st_mode))
        == (right.st_dev, right.st_ino, right.st_uid, right.st_gid, stat.S_IMODE(right.st_mode))
    )


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _close_descriptors(
    operations: SourceWriterOperations,
    target_descriptor: int,
    parent_descriptors: list[int],
    path_descriptors: list[int],
) -> bool:
    success = True
    descriptors = [target_descriptor, *reversed(parent_descriptors), *reversed(path_descriptors)]
    seen: set[int] = set()
    for descriptor in descriptors:
        if descriptor < 0 or descriptor in seen:
            continue
        seen.add(descriptor)
        try:
            operations.close(descriptor)
        except KeyboardInterrupt:
            success = False
            _mark_interrupted()
        except Exception:
            success = False
    return success
