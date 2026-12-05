"""Ephemeral, read-only identity snapshots for one eligible source file."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import sys
from dataclasses import dataclass
from enum import StrEnum

from repopilot.sandbox.workspace import (
    _CLOEXEC,
    _DIRECTORY,
    _NOFOLLOW,
    WorkspaceCleanupState,
    WorkspaceError,
    WorkspaceHandle,
    WorkspaceLimits,
    WorkspaceManager,
    _is_excluded,
    _mount_points_under,
    _open_absolute_directory,
    _read_mount_points,
    workspace_identity_for_handle,
)


class SourceIdentityReasonCode(StrEnum):
    """Bounded failure categories for source snapshot inspection."""

    INVALID_PATH = "invalid_source_path"
    WORKSPACE_MISMATCH = "source_workspace_mismatch"
    UNSUPPORTED_PLATFORM = "source_identity_unsupported_platform"
    REPOSITORY_CHANGED = "source_repository_changed"
    PARENT_CHANGED = "source_parent_changed"
    TARGET_CHANGED = "source_target_changed"
    SYMLINK_REJECTED = "source_symlink_rejected"
    HARDLINK_REJECTED = "source_hardlink_rejected"
    UNSAFE_PERMISSIONS = "source_unsafe_permissions"
    OWNERSHIP_MISMATCH = "source_ownership_mismatch"
    MOUNT_CROSSING = "source_mount_crossing"
    UNSUPPORTED_FILE_TYPE = "source_file_type_unsupported"
    INVALID_TEXT = "source_text_invalid"
    UNSUPPORTED_METADATA = "source_metadata_unsupported"
    TOO_LARGE = "source_file_too_large"
    BASELINE_MISMATCH = "source_baseline_mismatch"
    UNREADABLE = "source_unreadable"


@dataclass(frozen=True, slots=True)
class SourceDirectoryIdentity:
    """Identity and relevant metadata for one directory in the opened path chain."""

    relative_path: str
    device: int
    inode: int
    owner: int
    group: int
    mode: int

    def __post_init__(self) -> None:
        if (
            (
                self.relative_path != ""
                and any(part in {"", ".", ".."} for part in self.relative_path.split("/"))
            )
            or self.device < 0
            or self.inode <= 0
            or self.owner < 0
            or self.group < 0
        ):
            raise ValueError("invalid_source_directory_identity")
        if not 0 <= self.mode <= 0o7777:
            raise ValueError("invalid_source_directory_mode")


@dataclass(frozen=True, slots=True)
class SourceIdentitySnapshot:
    """Immutable in-memory source identity; it contains no absolute path or source bytes."""

    repository_identity: str
    workspace_identity: str
    relative_path: str
    parent_chain: tuple[SourceDirectoryIdentity, ...]
    device: int
    inode: int
    owner: int
    group: int
    mode: int
    size_bytes: int
    content_sha256: str
    baseline_sha256: str

    def __post_init__(self) -> None:
        if not _valid_source_path(self.relative_path):
            raise ValueError(SourceIdentityReasonCode.INVALID_PATH.value)
        if (
            not isinstance(self.repository_identity, str)
            or not _is_digest(self.repository_identity)
            or not isinstance(self.content_sha256, str)
            or not _is_hash(self.content_sha256)
        ):
            raise ValueError("invalid_source_identity_digest")
        if (
            not isinstance(self.baseline_sha256, str)
            or not _is_hash(self.baseline_sha256)
            or self.content_sha256 != self.baseline_sha256
        ):
            raise ValueError(SourceIdentityReasonCode.BASELINE_MISMATCH.value)
        if (
            not isinstance(self.parent_chain, tuple)
            or any(not isinstance(item, SourceDirectoryIdentity) for item in self.parent_chain)
            or not isinstance(self.workspace_identity, str)
            or not self.workspace_identity.startswith("workspace:")
            or not self.parent_chain
            or type(self.size_bytes) is not int
            or self.size_bytes < 0
            or self.device < 0
            or self.inode <= 0
            or self.owner < 0
            or self.group < 0
            or not 0 <= self.mode <= 0o7777
        ):
            raise ValueError("invalid_source_identity_snapshot")

    @property
    def digest(self) -> str:
        """Return a canonical digest binding the snapshot without exposing source content."""
        payload = {
            "schema": "repopilot.source-identity.v1",
            "repository_identity": self.repository_identity,
            "workspace_identity": self.workspace_identity,
            "relative_path": self.relative_path,
            "parent_chain": [
                {
                    "relative_path": item.relative_path,
                    "device": item.device,
                    "inode": item.inode,
                    "owner": item.owner,
                    "group": item.group,
                    "mode": item.mode,
                }
                for item in self.parent_chain
            ],
            "target": {
                "device": self.device,
                "inode": self.inode,
                "owner": self.owner,
                "group": self.group,
                "mode": self.mode,
                "size_bytes": self.size_bytes,
                "content_sha256": self.content_sha256,
                "baseline_sha256": self.baseline_sha256,
            },
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return f"sha256:{hashlib.sha256(encoded).hexdigest()}"

    @classmethod
    def capture(
        cls,
        manager: WorkspaceManager,
        handle: WorkspaceHandle,
        relative_path: str,
    ) -> SourceIdentitySnapshot:
        """Capture the exact current source file only when it matches manager baseline."""
        if not sys.platform.startswith("linux"):
            raise SourceIdentityError(SourceIdentityReasonCode.UNSUPPORTED_PLATFORM)
        if not _valid_source_path(relative_path):
            raise SourceIdentityError(SourceIdentityReasonCode.INVALID_PATH)
        try:
            active = manager.cleanup_state(handle) is WorkspaceCleanupState.ACTIVE
        except WorkspaceError:
            active = False
        if not active:
            raise SourceIdentityError(SourceIdentityReasonCode.WORKSPACE_MISMATCH)
        baseline = next(
            (item for item in handle.baseline.files if item.path == relative_path), None
        )
        if baseline is None:
            raise SourceIdentityError(SourceIdentityReasonCode.BASELINE_MISMATCH)

        root_fd = -1
        try:
            try:
                root_fd = _open_absolute_directory(handle.source_root)
            except OSError:
                raise SourceIdentityError(SourceIdentityReasonCode.REPOSITORY_CHANGED) from None
            root_info = os.fstat(root_fd)
            _check_directory(root_info, expected_device=root_info.st_dev)
            _reject_extended_attributes(root_fd)
            if _mount_points_under(handle.source_root, _read_mount_points()):
                raise SourceIdentityError(SourceIdentityReasonCode.MOUNT_CROSSING)
            repository_identity = _repository_digest(handle.source_root, root_info)

            directory_fd = root_fd
            chain: list[SourceDirectoryIdentity] = [
                SourceDirectoryIdentity(
                    "",
                    root_info.st_dev,
                    root_info.st_ino,
                    root_info.st_uid,
                    root_info.st_gid,
                    stat.S_IMODE(root_info.st_mode),
                )
            ]
            opened_fds: list[int] = []
            try:
                parts = relative_path.split("/")
                for index, component in enumerate(parts[:-1]):
                    try:
                        next_fd = os.open(
                            component,
                            os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC,
                            dir_fd=directory_fd,
                        )
                    except OSError as error:
                        raise _reason_from_oserror(error, parent=True) from None
                    opened_fds.append(next_fd)
                    directory_fd = next_fd
                    info = os.fstat(directory_fd)
                    _check_directory(info, expected_device=root_info.st_dev)
                    _reject_extended_attributes(directory_fd)
                    relative = "/".join(parts[: index + 1])
                    chain.append(
                        SourceDirectoryIdentity(
                            relative,
                            info.st_dev,
                            info.st_ino,
                            info.st_uid,
                            info.st_gid,
                            stat.S_IMODE(info.st_mode),
                        )
                    )

                name = parts[-1]
                try:
                    before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                except OSError as error:
                    raise _reason_from_oserror(error, parent=False) from None
                _check_regular_file(before, expected_device=root_info.st_dev)
                if before.st_size > WorkspaceLimits().max_file_bytes:
                    raise SourceIdentityError(SourceIdentityReasonCode.TOO_LARGE)
                try:
                    file_fd = os.open(name, os.O_RDONLY | _NOFOLLOW | _CLOEXEC, dir_fd=directory_fd)
                except OSError as error:
                    raise _reason_from_oserror(error, parent=False) from None
                try:
                    opened = os.fstat(file_fd)
                    _check_regular_file(opened, expected_device=root_info.st_dev)
                    _reject_extended_attributes(file_fd)
                    if not _same_identity(before, opened):
                        raise SourceIdentityError(SourceIdentityReasonCode.TARGET_CHANGED)
                    content = _read_bounded(file_fd, WorkspaceLimits().max_file_bytes)
                    if b"\x00" in content:
                        raise SourceIdentityError(SourceIdentityReasonCode.INVALID_TEXT)
                    try:
                        content.decode("utf-8", errors="strict")
                    except UnicodeDecodeError:
                        raise SourceIdentityError(SourceIdentityReasonCode.INVALID_TEXT) from None
                    after = os.fstat(file_fd)
                    named_after = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                    if not _same_stat(opened, after) or not _same_identity(opened, named_after):
                        raise SourceIdentityError(SourceIdentityReasonCode.TARGET_CHANGED)
                    _verify_opened_directory_names(root_fd, parts[:-1], opened_fds)
                    try:
                        current_root_fd = _open_absolute_directory(handle.source_root)
                    except OSError:
                        raise SourceIdentityError(
                            SourceIdentityReasonCode.REPOSITORY_CHANGED
                        ) from None
                    try:
                        if not _same_stat(root_info, os.fstat(current_root_fd)):
                            raise SourceIdentityError(SourceIdentityReasonCode.REPOSITORY_CHANGED)
                    finally:
                        os.close(current_root_fd)
                    digest = hashlib.sha256(content).hexdigest()
                    if digest != baseline.sha256 or len(content) != baseline.size_bytes:
                        raise SourceIdentityError(SourceIdentityReasonCode.BASELINE_MISMATCH)
                    if baseline.source_identity is None:
                        raise SourceIdentityError(SourceIdentityReasonCode.BASELINE_MISMATCH)
                    captured_parent_identity = tuple(
                        (
                            item.relative_path,
                            item.device,
                            item.inode,
                            item.owner,
                            item.group,
                            item.mode,
                        )
                        for item in baseline.source_parent_chain
                    )
                    current_parent_identity = tuple(
                        (
                            item.relative_path,
                            item.device,
                            item.inode,
                            item.owner,
                            item.group,
                            item.mode,
                        )
                        for item in chain
                    )
                    if captured_parent_identity[:1] != current_parent_identity[:1]:
                        raise SourceIdentityError(SourceIdentityReasonCode.REPOSITORY_CHANGED)
                    if captured_parent_identity != current_parent_identity:
                        raise SourceIdentityError(SourceIdentityReasonCode.PARENT_CHANGED)
                    if (
                        baseline.source_identity.relative_path,
                        baseline.source_identity.device,
                        baseline.source_identity.inode,
                        baseline.source_identity.owner,
                        baseline.source_identity.group,
                        baseline.source_identity.mode,
                    ) != (
                        relative_path,
                        opened.st_dev,
                        opened.st_ino,
                        opened.st_uid,
                        opened.st_gid,
                        stat.S_IMODE(opened.st_mode),
                    ):
                        raise SourceIdentityError(SourceIdentityReasonCode.TARGET_CHANGED)
                    return cls(
                        repository_identity=repository_identity,
                        workspace_identity=workspace_identity_for_handle(handle),
                        relative_path=relative_path,
                        parent_chain=tuple(chain),
                        device=opened.st_dev,
                        inode=opened.st_ino,
                        owner=opened.st_uid,
                        group=opened.st_gid,
                        mode=stat.S_IMODE(opened.st_mode),
                        size_bytes=len(content),
                        content_sha256=digest,
                        baseline_sha256=baseline.sha256,
                    )
                finally:
                    os.close(file_fd)
            finally:
                for descriptor in reversed(opened_fds):
                    os.close(descriptor)
        except SourceIdentityError:
            raise
        except (OSError, ValueError, WorkspaceError):
            raise SourceIdentityError(SourceIdentityReasonCode.UNREADABLE) from None
        finally:
            if root_fd >= 0:
                os.close(root_fd)


@dataclass(frozen=True, slots=True)
class SourceIdentityValidation:
    valid: bool
    reason: SourceIdentityReasonCode | None = None


class SourceIdentityError(ValueError):
    """Safe source identity failure containing a bounded reason code only."""

    def __init__(self, reason: SourceIdentityReasonCode) -> None:
        self.reason = reason
        super().__init__(reason.value)


def revalidate_source_identity(
    manager: WorkspaceManager,
    handle: WorkspaceHandle,
    snapshot: SourceIdentitySnapshot,
) -> SourceIdentityValidation:
    """Read-only compare a fresh descriptor inspection with a prior snapshot."""
    if not isinstance(snapshot, SourceIdentitySnapshot):
        return SourceIdentityValidation(False, SourceIdentityReasonCode.WORKSPACE_MISMATCH)
    if snapshot.workspace_identity != workspace_identity_for_handle(handle):
        return SourceIdentityValidation(False, SourceIdentityReasonCode.WORKSPACE_MISMATCH)
    try:
        current = SourceIdentitySnapshot.capture(manager, handle, snapshot.relative_path)
    except SourceIdentityError as error:
        reason = (
            SourceIdentityReasonCode.TARGET_CHANGED
            if error.reason is SourceIdentityReasonCode.BASELINE_MISMATCH
            else error.reason
        )
        return SourceIdentityValidation(False, reason)
    if current.repository_identity != snapshot.repository_identity:
        return SourceIdentityValidation(False, SourceIdentityReasonCode.REPOSITORY_CHANGED)
    if current.parent_chain != snapshot.parent_chain:
        return SourceIdentityValidation(False, SourceIdentityReasonCode.PARENT_CHANGED)
    if current != snapshot:
        return SourceIdentityValidation(False, SourceIdentityReasonCode.TARGET_CHANGED)
    return SourceIdentityValidation(True)


def _valid_source_path(value: object) -> bool:
    return (
        isinstance(value, str)
        and value.startswith("src/")
        and value.endswith(".py")
        and len(value.split("/")) == 2
        and all(part not in {"", ".", ".."} for part in value.split("/"))
        and "\\" not in value
        and ":" not in value
        and not _is_excluded(value)
    )


def _check_directory(info: os.stat_result, *, expected_device: int) -> None:
    if not stat.S_ISDIR(info.st_mode):
        raise SourceIdentityError(SourceIdentityReasonCode.UNSUPPORTED_FILE_TYPE)
    if info.st_dev != expected_device:
        raise SourceIdentityError(SourceIdentityReasonCode.MOUNT_CROSSING)
    if info.st_uid != os.geteuid():
        raise SourceIdentityError(SourceIdentityReasonCode.OWNERSHIP_MISMATCH)
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH | stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX):
        raise SourceIdentityError(SourceIdentityReasonCode.UNSAFE_PERMISSIONS)


def _check_regular_file(info: os.stat_result, *, expected_device: int) -> None:
    if stat.S_ISLNK(info.st_mode):
        raise SourceIdentityError(SourceIdentityReasonCode.SYMLINK_REJECTED)
    if not stat.S_ISREG(info.st_mode):
        raise SourceIdentityError(SourceIdentityReasonCode.UNSUPPORTED_FILE_TYPE)
    if info.st_dev != expected_device:
        raise SourceIdentityError(SourceIdentityReasonCode.MOUNT_CROSSING)
    if info.st_nlink != 1:
        raise SourceIdentityError(SourceIdentityReasonCode.HARDLINK_REJECTED)
    if info.st_uid != os.geteuid():
        raise SourceIdentityError(SourceIdentityReasonCode.OWNERSHIP_MISMATCH)
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH | stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX):
        raise SourceIdentityError(SourceIdentityReasonCode.UNSAFE_PERMISSIONS)


def _reject_extended_attributes(descriptor: int) -> None:
    try:
        attributes = os.listxattr(descriptor)
    except OSError:
        raise SourceIdentityError(SourceIdentityReasonCode.UNSUPPORTED_METADATA) from None
    if attributes:
        raise SourceIdentityError(SourceIdentityReasonCode.UNSUPPORTED_METADATA)


def _repository_digest(root: object, info: os.stat_result) -> str:
    value = (
        f"{root}\0{info.st_dev}\0{info.st_ino}\0{info.st_uid}\0{info.st_gid}"
        f"\0{stat.S_IMODE(info.st_mode)}"
    )
    return f"sha256:{hashlib.sha256(value.encode()).hexdigest()}"


def _read_bounded(descriptor: int, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(descriptor, min(65_536, limit + 1 - total))
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        total += len(chunk)
        if total > limit:
            raise SourceIdentityError(SourceIdentityReasonCode.TOO_LARGE)


def _verify_opened_directory_names(
    root_fd: int,
    directory_names: list[str] | tuple[str, ...],
    opened_fds: list[int],
) -> None:
    for index, name in enumerate(directory_names):
        parent_fd = root_fd if index == 0 else opened_fds[index - 1]
        try:
            named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except OSError as error:
            raise _reason_from_oserror(error, parent=True) from None
        opened = os.fstat(opened_fds[index])
        if stat.S_ISLNK(named.st_mode) or not _same_stat(opened, named):
            raise SourceIdentityError(SourceIdentityReasonCode.PARENT_CHANGED)


def _reason_from_oserror(error: OSError, *, parent: bool) -> SourceIdentityError:
    if error.errno == errno.ELOOP:
        reason = SourceIdentityReasonCode.SYMLINK_REJECTED
    elif error.errno in {errno.ENOENT, errno.ENOTDIR}:
        reason = (
            SourceIdentityReasonCode.PARENT_CHANGED
            if parent
            else SourceIdentityReasonCode.TARGET_CHANGED
        )
    else:
        reason = SourceIdentityReasonCode.UNREADABLE
    return SourceIdentityError(reason)


def _same_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _same_stat(left: os.stat_result, right: os.stat_result) -> bool:
    return _same_identity(left, right) and (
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


def _is_digest(value: str) -> bool:
    return value.startswith("sha256:") and _is_hash(value[7:])


def _is_hash(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)
