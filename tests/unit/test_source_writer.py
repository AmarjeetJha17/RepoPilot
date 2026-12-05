"""API and trust-boundary tests for the controlled source writer."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

import pytest

from repopilot.application.source_identity import SourceIdentitySnapshot
from repopilot.application.source_writer import (
    SourceFileWriter,
    SourceWriteIntent,
    SourceWriterFailure,
    SourceWriterLimits,
    _trusted_source_write_intent,
)
from repopilot.sandbox.workspace import WorkspaceLimits, WorkspaceManager

pytestmark = pytest.mark.unit

_ORIGINAL = b"VALUE = 1\n"
_REPLACEMENT = b"VALUE = 2\n"


def _prepared(
    tmp_path: Path,
    *,
    name: str = "source",
    limits: WorkspaceLimits | None = None,
    source_mode: int = 0o644,
):
    source = tmp_path / name
    (source / "src").mkdir(parents=True)
    (source / "src" / "target.py").write_bytes(_ORIGINAL)
    (source / "src" / "target.py").chmod(source_mode)
    staging = tmp_path / f"{name}-staging"
    staging.mkdir()
    manager = WorkspaceManager(temp_root=staging, limits=limits)
    handle = manager.prepare(source)
    return source, manager, handle


def _intent(snapshot, *, path: str = "src/target.py", content: bytes = _REPLACEMENT):
    return _trusted_source_write_intent(
        snapshot,
        path,
        hashlib.sha256(_ORIGINAL).hexdigest(),
        hashlib.sha256(content).hexdigest(),
        content,
    )


def _writer(manager, handle, *, max_original: int = 1024, max_replacement: int = 1024):
    return SourceFileWriter(
        manager,
        handle,
        SourceWriterLimits(max_original, max_replacement),
    )


def test_valid_intent_is_not_a_raw_path_and_content_api(tmp_path: Path) -> None:
    _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        intent = _intent(snapshot)

        result = _writer(manager, handle).replace(intent)

        assert result.status.value == "applied_confirmed"
        assert (handle.source_root / "src" / "target.py").read_bytes() == _REPLACEMENT
        assert not hasattr(result, "content")
        assert not hasattr(result, "absolute_path")
    finally:
        manager.cleanup(handle)


def test_writer_exposes_only_exact_manager_and_handle_binding(tmp_path: Path) -> None:
    _, manager, handle = _prepared(tmp_path, name="first")
    _, other_manager, other_handle = _prepared(tmp_path, name="other")
    try:
        writer = _writer(manager, handle)

        assert writer.is_bound_to(manager, handle)
        assert not writer.is_bound_to(other_manager, other_handle)
        assert not writer.is_bound_to(manager, other_handle)
    finally:
        manager.cleanup(handle)
        other_manager.cleanup(other_handle)


@pytest.mark.parametrize(
    "path", ["../target.py", "/src/target.py", "src/../target.py", "other.py", "src/pkg/target.py"]
)
def test_writer_rejects_paths_outside_one_existing_src_python_file(
    tmp_path: Path, path: str
) -> None:
    _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")

        result = _writer(manager, handle).replace(_intent(snapshot, path=path))

        assert result.reason_code == SourceWriterFailure.INVALID_PATH.value
        assert result.replacement_operation_observed is False
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
        assert str(handle.source_root) not in repr(result)
    finally:
        manager.cleanup(handle)


def test_writer_rejects_wrong_workspace_and_repository_bindings(tmp_path: Path) -> None:
    _, manager_a, handle_a = _prepared(tmp_path, name="source-a")
    _, manager_b, handle_b = _prepared(tmp_path, name="source-b")
    try:
        snapshot_a = SourceIdentitySnapshot.capture(manager_a, handle_a, "src/target.py")
        wrong_workspace = _writer(manager_b, handle_b).replace(_intent(snapshot_a))

        assert wrong_workspace.reason_code == SourceWriterFailure.WORKSPACE_MISMATCH.value

        snapshot_b = SourceIdentitySnapshot.capture(manager_b, handle_b, "src/target.py")
        altered_root = _intent(snapshot_b)
        object.__setattr__(altered_root, "repository_identity", "sha256:" + "f" * 64)
        wrong_root = _writer(manager_b, handle_b).replace(altered_root)

        assert wrong_root.reason_code == SourceWriterFailure.WORKSPACE_MISMATCH.value
        assert (handle_a.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
        assert (handle_b.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
    finally:
        manager_a.cleanup(handle_a)
        manager_b.cleanup(handle_b)


def test_writer_rejects_inactive_workspace_and_unsupported_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
    intent = _intent(snapshot)
    manager.cleanup(handle)
    try:
        inactive = _writer(manager, handle).replace(intent)
        assert inactive.reason_code == SourceWriterFailure.WORKSPACE_MISMATCH.value

        monkeypatch.setattr(source_writer.sys, "platform", "darwin")
        unsupported = _writer(manager, handle).replace(intent)
        assert unsupported.reason_code == SourceWriterFailure.UNSUPPORTED_PLATFORM.value
    finally:
        # The manager already performed its normal cleanup above.
        pass


def test_writer_rejects_unsealed_or_non_intent_values(tmp_path: Path) -> None:
    _, manager, handle = _prepared(tmp_path)
    try:
        with pytest.raises((TypeError, ValueError)):
            SourceWriteIntent("not a trusted intent")
        result = _writer(manager, handle).replace("not an intent")

        assert result.reason_code == SourceWriterFailure.INVALID_INTENT.value
        assert result.replacement_operation_observed is False
    finally:
        manager.cleanup(handle)


@pytest.mark.parametrize(
    "content",
    [b"", b"x" * 1025, b"VALUE = 1\x00\n", b"\xff\xfe"],
)
def test_writer_rejects_empty_oversized_binary_or_invalid_text(
    tmp_path: Path, content: bytes
) -> None:
    _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = _writer(manager, handle).replace(_intent(snapshot, content=content))

        assert result.reason_code == SourceWriterFailure.INVALID_REPLACEMENT.value
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
    finally:
        manager.cleanup(handle)


def test_writer_rejects_replacement_digest_and_original_digest_mismatches(tmp_path: Path) -> None:
    _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        wrong_replacement = _intent(snapshot)
        object.__setattr__(wrong_replacement, "replacement_sha256", "0" * 64)
        wrong_original = _intent(snapshot)
        object.__setattr__(wrong_original, "expected_original_sha256", "0" * 64)

        assert (
            _writer(manager, handle).replace(wrong_replacement).reason_code
            == SourceWriterFailure.INVALID_INTENT.value
        )
        assert (
            _writer(manager, handle).replace(wrong_original).reason_code
            == SourceWriterFailure.SOURCE_CHANGED.value
        )
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
    finally:
        manager.cleanup(handle)


def test_writer_rechecks_replacement_digest_after_intent_construction(tmp_path: Path) -> None:
    _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        intent = _intent(snapshot)
        object.__setattr__(intent, "replacement_bytes", b"VALUE = 3\n")

        result = _writer(manager, handle).replace(intent)

        assert result.reason_code == SourceWriterFailure.INVALID_INTENT.value
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
    finally:
        manager.cleanup(handle)


def test_writer_rejects_limits_above_manager_ceiling(tmp_path: Path) -> None:
    _, manager, handle = _prepared(
        tmp_path,
        limits=WorkspaceLimits(
            max_file_bytes=1024, max_total_bytes=4096, max_files=10, max_depth=5
        ),
    )
    try:
        with pytest.raises(ValueError, match="trusted_source_writer_limit_exceeds_workspace"):
            _writer(manager, handle, max_original=1025)
        with pytest.raises(ValueError, match="trusted_source_writer_limit_exceeds_workspace"):
            _writer(manager, handle, max_replacement=1025)
    finally:
        manager.cleanup(handle)


def test_writer_accepts_current_descriptor_bound_source_and_replaces_it(tmp_path: Path) -> None:
    _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")

        result = _writer(manager, handle).replace(_intent(snapshot))

        assert result.status.value == "applied_confirmed"
        assert result.source_integrity.value == "matches_replacement"
        assert result.replacement_operation_observed is True
    finally:
        manager.cleanup(handle)


def test_writer_rejects_same_content_target_inode_substitution(tmp_path: Path) -> None:
    _, manager, handle = _prepared(tmp_path)
    target = handle.source_root / "src" / "target.py"
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        replacement = target.with_name("replacement.py")
        replacement.write_bytes(_ORIGINAL)
        os.replace(replacement, target)

        result = _writer(manager, handle).replace(_intent(snapshot))

        assert result.reason_code == SourceWriterFailure.SOURCE_CHANGED.value
        assert result.replacement_operation_observed is False
    finally:
        manager.cleanup(handle)


def test_writer_rejects_parent_directory_replacement(tmp_path: Path) -> None:
    _, manager, handle = _prepared(tmp_path)
    source = handle.source_root
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        (source / "src").rename(source / "src-old")
        (source / "src").mkdir()
        (source / "src" / "target.py").write_bytes(_ORIGINAL)

        result = _writer(manager, handle).replace(_intent(snapshot))

        assert result.reason_code == SourceWriterFailure.SOURCE_CHANGED.value
        assert (source / "src" / "target.py").read_bytes() == _ORIGINAL
    finally:
        manager.cleanup(handle)


def test_writer_rejects_repository_root_replacement(tmp_path: Path) -> None:
    _, manager, handle = _prepared(tmp_path)
    source = handle.source_root
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        source.rename(source.with_name("source-old"))
        (source / "src").mkdir(parents=True)
        (source / "src" / "target.py").write_bytes(_ORIGINAL)

        result = _writer(manager, handle).replace(_intent(snapshot))

        assert result.reason_code == SourceWriterFailure.SOURCE_CHANGED.value
    finally:
        manager.cleanup(handle)


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_writer_rejects_unsafe_target_type_and_links(tmp_path: Path, kind: str) -> None:
    _, manager, handle = _prepared(tmp_path)
    target = handle.source_root / "src" / "target.py"
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        target.unlink()
        external = tmp_path / "external.py"
        external.write_bytes(_ORIGINAL)
        if kind == "symlink":
            target.symlink_to(external)
        elif kind == "hardlink":
            target.hardlink_to(external)
        else:
            os.mkfifo(target)

        result = _writer(manager, handle).replace(_intent(snapshot))

        expected = {
            "symlink": SourceWriterFailure.SYMLINK_REJECTED.value,
            "hardlink": SourceWriterFailure.HARDLINK_REJECTED.value,
            "fifo": SourceWriterFailure.UNSUPPORTED_FILE_TYPE.value,
        }
        assert result.reason_code == expected[kind]
        assert result.replacement_operation_observed is False
    finally:
        manager.cleanup(handle)


@pytest.mark.parametrize("mode", [0o666, 0o755, 0o4755])
def test_writer_rejects_unsafe_and_executable_target_modes(tmp_path: Path, mode: int) -> None:
    _, manager, handle = _prepared(tmp_path)
    target = handle.source_root / "src" / "target.py"
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        target.chmod(mode)

        result = _writer(manager, handle).replace(_intent(snapshot))

        assert result.reason_code in {
            SourceWriterFailure.SOURCE_CHANGED.value,
            SourceWriterFailure.UNSAFE_PERMISSIONS.value,
        }
        assert result.replacement_operation_observed is False
    finally:
        target.chmod(0o600)
        manager.cleanup(handle)


def test_writer_rejects_unexpected_owner_and_extended_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        owner = os.geteuid()
        with monkeypatch.context() as scoped:
            scoped.setattr(source_writer.os, "geteuid", lambda: owner + 100)
            ownership = _writer(manager, handle).replace(_intent(snapshot))
        assert ownership.reason_code == SourceWriterFailure.OWNERSHIP_MISMATCH.value

        class UnexpectedXattr(source_writer._SystemSourceWriterOperations):
            @staticmethod
            def listxattr(_descriptor: int) -> list[str]:
                return ["user.note"]

        metadata = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=UnexpectedXattr()
        ).replace(_intent(snapshot))
        assert metadata.reason_code == SourceWriterFailure.UNSUPPORTED_METADATA.value
    finally:
        manager.cleanup(handle)


def test_writer_rejects_mount_crossing_and_unknown_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        with monkeypatch.context() as scoped:
            scoped.setattr(
                source_writer, "_mount_points_under", lambda *_args: (handle.source_root / "src",)
            )
            crossing = _writer(manager, handle).replace(_intent(snapshot))
        assert crossing.reason_code == SourceWriterFailure.MOUNT_CROSSING.value

        class UnsupportedFilesystem(source_writer._SystemSourceWriterOperations):
            @staticmethod
            def filesystem_type(_descriptor: int) -> str:
                return "unknownfs"

        unsupported = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=UnsupportedFilesystem()
        )
        result = unsupported.replace(_intent(snapshot))
        assert result.reason_code == SourceWriterFailure.UNSUPPORTED_FILESYSTEM.value
    finally:
        manager.cleanup(handle)


def test_temporary_write_handles_interruptions_short_writes_and_syncs(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    writer = _writer(manager, handle)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        intent = _intent(snapshot)
        pinned = writer._pin_and_validate(intent)

        class ShortWriter(source_writer._SystemSourceWriterOperations):
            interrupted = False

            @staticmethod
            def write(descriptor: int, content: bytes) -> int:
                if not ShortWriter.interrupted:
                    ShortWriter.interrupted = True
                    raise InterruptedError
                return os.write(descriptor, content[:2])

        writer._operations = ShortWriter()
        temporary = source_writer._write_temporary(
            pinned.parent_descriptors[-1], intent, pinned.target_stat
        )
        try:
            assert temporary.file_fsync_completed is True
            assert temporary.owner == os.geteuid()
            assert temporary.group == pinned.target_stat.st_gid
            assert temporary.mode == 0o600
            assert (handle.source_root / "src" / temporary.name).read_bytes() == _REPLACEMENT
        finally:
            assert source_writer._cleanup_temporary(
                pinned.parent_descriptors[-1], temporary, writer._operations
            )
            writer._operations.close(temporary.descriptor)
            pinned.close()
    finally:
        manager.cleanup(handle)


def test_temporary_write_failure_cleans_only_its_matching_inode(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    writer = _writer(manager, handle)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        intent = _intent(snapshot)
        pinned = writer._pin_and_validate(intent)

        class SyncFailure(source_writer._SystemSourceWriterOperations):
            @staticmethod
            def fsync(_descriptor: int) -> None:
                raise OSError("synthetic fsync failure")

        with pytest.raises(source_writer.SourceWriterError) as error:
            source_writer._write_temporary(
                pinned.parent_descriptors[-1], intent, pinned.target_stat, SyncFailure()
            )
        assert error.value.reason is SourceWriterFailure.IO_FAILURE
        assert sorted(path.name for path in (handle.source_root / "src").iterdir()) == ["target.py"]
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
        pinned.close()
    finally:
        manager.cleanup(handle)


def test_temporary_cleanup_refuses_replaced_name_and_reports_unlink_failure(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    writer = _writer(manager, handle)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        pinned = writer._pin_and_validate(_intent(snapshot))
        parent_fd = pinned.parent_descriptors[-1]
        temporary = source_writer._write_temporary(parent_fd, _intent(snapshot), pinned.target_stat)
        replacement = f"{temporary.name}.replacement"
        os.rename(temporary.name, replacement, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        (handle.source_root / "src" / temporary.name).write_bytes(b"unowned")

        assert not source_writer._cleanup_temporary(parent_fd, temporary, writer._operations)
        assert (handle.source_root / "src" / temporary.name).read_bytes() == b"unowned"
        os.unlink(replacement, dir_fd=parent_fd)
        os.unlink(temporary.name, dir_fd=parent_fd)
        writer._operations.close(temporary.descriptor)
        pinned.close()
    finally:
        manager.cleanup(handle)


def test_temporary_cancellation_and_cleanup_error_are_explicit(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    writer = _writer(manager, handle)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        intent = _intent(snapshot)
        pinned = writer._pin_and_validate(intent)
        parent_fd = pinned.parent_descriptors[-1]
        source_dir = handle.source_root / "src"

        with pytest.raises(source_writer.SourceWriterError) as cancelled:
            source_writer._write_temporary(
                parent_fd, intent, pinned.target_stat, is_cancelled=lambda: True
            )
        assert cancelled.value.reason is SourceWriterFailure.CANCELLED
        assert sorted(path.name for path in source_dir.iterdir()) == ["target.py"]

        class PartialThenCancel(source_writer._SystemSourceWriterOperations):
            calls = 0

            @staticmethod
            def write(descriptor: int, content: bytes) -> int:
                PartialThenCancel.calls += 1
                return os.write(descriptor, content[:2])

            @staticmethod
            def unlink(path: str, *, dir_fd: int) -> None:
                raise OSError("synthetic unlink failure")

        with pytest.raises(source_writer.SourceWriterError) as cleanup_failed:
            source_writer._write_temporary(
                parent_fd,
                intent,
                pinned.target_stat,
                PartialThenCancel(),
                is_cancelled=lambda: PartialThenCancel.calls > 0,
            )
        assert cleanup_failed.value.reason is SourceWriterFailure.CLEANUP_FAILED
        remaining = [path for path in source_dir.iterdir() if path.name != "target.py"]
        assert len(remaining) == 1
        assert remaining[0].name.startswith(".repopilot-")
        remaining[0].unlink()
        pinned.close()
    finally:
        manager.cleanup(handle)


def test_writer_replaces_only_the_bound_file_and_confirms_readback(tmp_path: Path) -> None:
    _, manager, handle = _prepared(tmp_path)
    target = handle.source_root / "src" / "target.py"
    unrelated = handle.source_root / "src" / "unrelated.py"
    git_marker = handle.source_root / ".git" / "marker"
    unrelated.write_bytes(b"KEEP = True\n")
    git_marker.parent.mkdir()
    git_marker.write_bytes(b"git state")
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")

        result = _writer(manager, handle).replace(_intent(snapshot))

        assert result.status.value == "applied_confirmed"
        assert result.mutation.value == "applied"
        assert result.source_integrity.value == "matches_replacement"
        assert result.observed_source_sha256 == hashlib.sha256(_REPLACEMENT).hexdigest()
        assert result.replacement_operation_observed is True
        assert result.readback_confirmed is True
        assert result.file_fsync_completed is True
        assert result.directory_fsync_completed is True
        assert result.temporary_cleanup_succeeded is True
        assert result.owned_descriptors_closed is True
        assert target.read_bytes() == _REPLACEMENT
        assert unrelated.read_bytes() == b"KEEP = True\n"
        assert git_marker.read_bytes() == b"git state"
        assert target.stat().st_mode & 0o777 == 0o644
    finally:
        manager.cleanup(handle)


@pytest.mark.parametrize("mode", [0o600, 0o640, 0o644])
def test_writer_preserves_each_supported_existing_mode(tmp_path: Path, mode: int) -> None:
    _, manager, handle = _prepared(tmp_path, source_mode=mode)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = _writer(manager, handle).replace(_intent(snapshot))

        assert result.status.value == "applied_confirmed"
        assert (handle.source_root / "src" / "target.py").stat().st_mode & 0o777 == mode
    finally:
        manager.cleanup(handle)


def test_writer_reports_sync_failure_after_confirmed_replacement_as_uncertain(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    target = handle.source_root / "src" / "target.py"

    class SecondSyncFails(source_writer._SystemSourceWriterOperations):
        sync_calls = 0

        @staticmethod
        def fsync(descriptor: int) -> None:
            SecondSyncFails.sync_calls += 1
            if SecondSyncFails.sync_calls == 2:
                raise OSError("synthetic post-rename sync failure")
            os.fsync(descriptor)

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=SecondSyncFails()
        ).replace(_intent(snapshot))

        assert result.status.value == "applied_durability_uncertain"
        assert result.replacement_operation_observed is True
        assert result.readback_confirmed is True
        assert result.source_integrity.value == "matches_replacement"
        assert result.file_fsync_completed is False
        assert target.read_bytes() == _REPLACEMENT
    finally:
        manager.cleanup(handle)


def test_writer_reconciles_rename_exception_after_namespace_change(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class RenameThenError(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def rename(source: str, target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            os.rename(source, target, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            raise OSError("synthetic response lost after rename")

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=RenameThenError()
        ).replace(_intent(snapshot))

        assert result.replacement_operation_observed is True
        assert result.readback_confirmed is True
        assert result.status.value == "applied_confirmed"
        assert (handle.source_root / "src" / "target.py").read_bytes() == _REPLACEMENT
    finally:
        manager.cleanup(handle)


def test_writer_cancellation_before_rename_cleans_temporary_without_source_change(
    tmp_path: Path,
) -> None:
    _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        checks = 0

        def cancel_at_final_checkpoint() -> bool:
            nonlocal checks
            checks += 1
            return checks >= 4

        result = _writer(manager, handle).replace(
            _intent(snapshot), is_cancelled=cancel_at_final_checkpoint
        )

        assert result.status.value == "rejected"
        assert result.cancelled is True
        assert result.replacement_operation_observed is False
        assert result.temporary_cleanup_succeeded is True
        assert result.temporary_cleanup_succeeded is True
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
        assert not tuple((handle.source_root / "src").glob(".repopilot-*"))
    finally:
        manager.cleanup(handle)


def test_writer_failure_before_rename_is_cleaned_and_never_claims_mutation(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class RenameFailure(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def rename(_source: str, _target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            raise OSError("synthetic rename failure before effect")

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=RenameFailure()
        ).replace(_intent(snapshot))

        assert result.status.value == "rejected"
        assert result.mutation.value == "not_attempted"
        assert result.replacement_operation_attempted is True
        assert result.replacement_operation_observed is False
        assert result.temporary_cleanup_succeeded is True
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
        assert not tuple((handle.source_root / "src").glob(".repopilot-*"))
    finally:
        manager.cleanup(handle)


@pytest.mark.parametrize("after_effect", [False, True])
def test_unexpected_rename_exception_is_reconciled_and_cleaned(
    tmp_path: Path, after_effect: bool
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class UnexpectedRenameFailure(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def rename(source: str, target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            if after_effect:
                os.rename(source, target, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            raise RuntimeError("untrusted injected rename failure /home/operator")

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager,
            handle,
            SourceWriterLimits(1024, 1024),
            operations=UnexpectedRenameFailure(),
        ).replace(_intent(snapshot))

        assert result.replacement_operation_attempted is True
        assert result.replacement_operation_observed is None
        assert result.temporary_cleanup_succeeded is True
        assert result.owned_descriptors_closed is True
        assert result.status.value == "mutation_attempted_unknown"
        assert (handle.source_root / "src" / "target.py").read_bytes() == (
            _REPLACEMENT if after_effect else _ORIGINAL
        )
        assert not tuple((handle.source_root / "src").glob(".repopilot-*"))
        assert "/home/operator" not in str(result)
    finally:
        manager.cleanup(handle)


def test_writer_disk_full_during_temporary_write_never_changes_source(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class DiskFull(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def write(_descriptor: int, _content: bytes) -> int:
            raise OSError("synthetic disk full")

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=DiskFull()
        ).replace(_intent(snapshot))

        assert result.status.value == "rejected"
        assert result.reason_code == SourceWriterFailure.IO_FAILURE.value
        assert result.replacement_operation_observed is False
        assert result.temporary_cleanup_succeeded is True
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
        assert not tuple((handle.source_root / "src").glob(".repopilot-*"))
    finally:
        manager.cleanup(handle)


def test_writer_cancellation_after_rename_preserves_observed_mutation_facts(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    cancelled = False

    class CancelAfterRename(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def rename(source: str, target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            nonlocal cancelled
            os.rename(source, target, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            cancelled = True

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=CancelAfterRename()
        ).replace(_intent(snapshot), is_cancelled=lambda: cancelled)

        assert result.cancelled is True
        assert result.replacement_operation_observed is True
        assert result.readback_confirmed is True
        assert result.status.value == "applied_confirmed"
        assert (handle.source_root / "src" / "target.py").read_bytes() == _REPLACEMENT
    finally:
        manager.cleanup(handle)


def test_writer_readback_mismatch_is_not_reported_as_success(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class CorruptReadback(source_writer._SystemSourceWriterOperations):
        target_opens = 0

        @staticmethod
        def open(path: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
            if path == "target.py" and flags & os.O_ACCMODE == os.O_RDONLY:
                CorruptReadback.target_opens += 1
            if (
                path == "target.py"
                and flags & os.O_ACCMODE == os.O_RDONLY
                and CorruptReadback.target_opens == 3
            ):
                descriptor = os.open(path, os.O_RDWR, dir_fd=dir_fd)
                os.write(descriptor, b"X")
                os.close(descriptor)
            return os.open(path, flags, mode, dir_fd=dir_fd)

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=CorruptReadback()
        ).replace(_intent(snapshot))

        assert result.status.value == "post_write_integrity_failed"
        assert result.replacement_operation_observed is True
        assert result.readback_confirmed is False
        assert result.source_integrity.value == "mismatch"
        assert result.status.value != "applied_confirmed"
    finally:
        manager.cleanup(handle)


def test_writer_stops_when_target_changes_during_temporary_preparation(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    target = handle.source_root / "src" / "target.py"

    class ChangeTargetDuringWrite(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def write(descriptor: int, content: bytes) -> int:
            replacement = target.with_name("external.py")
            replacement.write_bytes(b"VALUE = 9\n")
            os.replace(replacement, target)
            return os.write(descriptor, content)

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=ChangeTargetDuringWrite()
        ).replace(_intent(snapshot))

        assert result.status.value == "rejected"
        assert result.replacement_operation_observed is False
        assert result.temporary_cleanup_succeeded is True
        assert target.read_bytes() == b"VALUE = 9\n"
        assert not tuple((handle.source_root / "src").glob(".repopilot-*"))
    finally:
        manager.cleanup(handle)


def test_writer_refuses_replaced_temporary_name_before_rename(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class ReplaceTemporaryName(source_writer._SystemSourceWriterOperations):
        swapped = False

        @staticmethod
        def stat(path: str, *, dir_fd: int, follow_symlinks: bool) -> os.stat_result:
            if path.startswith(".repopilot-") and not ReplaceTemporaryName.swapped:
                ReplaceTemporaryName.swapped = True
                os.rename(path, f"{path}.moved", src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=dir_fd)
                os.write(fd, b"attacker")
                os.close(fd)
            return os.stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=ReplaceTemporaryName()
        ).replace(_intent(snapshot))

        assert result.status.value == "rejected"
        assert result.replacement_operation_observed is False
        assert result.reason_code == SourceWriterFailure.CLEANUP_FAILED.value
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
        entries = list(
            set((handle.source_root / "src").glob(".repopilot-*"))
            | set((handle.source_root / "src").glob("*.moved"))
        )
        assert len(entries) == 2
        assert any(entry.read_bytes() == b"attacker" for entry in entries)
    finally:
        manager.cleanup(handle)


def test_writer_reports_unknown_when_rename_result_cannot_be_reconciled(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class HideRenameEvidence(source_writer._SystemSourceWriterOperations):
        hidden = False

        @staticmethod
        def rename(_source: str, _target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            HideRenameEvidence.hidden = True
            raise OSError("synthetic uncertain rename result")

        @staticmethod
        def stat(path: str, *, dir_fd: int, follow_symlinks: bool) -> os.stat_result:
            if (
                HideRenameEvidence.hidden
                and path in {"target.py"}
                or (HideRenameEvidence.hidden and path.startswith(".repopilot-"))
            ):
                raise OSError("synthetic namespace inspection failure")
            return os.stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=HideRenameEvidence()
        ).replace(_intent(snapshot))

        assert result.status.value == "mutation_attempted_unknown"
        assert result.mutation.value == "unknown"
        assert result.source_integrity.value == "unknown"
        assert result.replacement_operation_observed is None
    finally:
        manager.cleanup(handle)


def test_writer_directory_sync_failure_is_durability_uncertain(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class DirectorySyncFailure(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def fsync(descriptor: int) -> None:
            if stat.S_ISDIR(os.fstat(descriptor).st_mode):
                raise OSError("synthetic directory sync failure")
            os.fsync(descriptor)

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=DirectorySyncFailure()
        ).replace(_intent(snapshot))

        assert result.status.value == "applied_durability_uncertain"
        assert result.file_fsync_completed is True
        assert result.directory_fsync_completed is False
        assert result.readback_confirmed is True
        assert result.source_integrity.value == "matches_replacement"
    finally:
        manager.cleanup(handle)


def test_writer_descriptor_close_failure_prevents_confirmed_success(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class CloseFailure(source_writer._SystemSourceWriterOperations):
        failed = False
        renamed = False

        @staticmethod
        def rename(source: str, target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            os.rename(source, target, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            CloseFailure.renamed = True

        @staticmethod
        def close(descriptor: int) -> None:
            os.close(descriptor)
            if CloseFailure.renamed and not CloseFailure.failed:
                CloseFailure.failed = True
                raise OSError("synthetic close status failure")

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=CloseFailure()
        ).replace(_intent(snapshot))

        assert result.status.value == "applied_durability_uncertain"
        assert result.owned_descriptors_closed is False
        assert result.readback_confirmed is True
    finally:
        manager.cleanup(handle)


def test_writer_reports_descriptor_close_failure_during_source_preflight(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class XattrAndCloseFailure(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def listxattr(_descriptor: int) -> list[str]:
            return ["user.synthetic"]

        @staticmethod
        def close(descriptor: int) -> None:
            os.close(descriptor)
            raise RuntimeError("synthetic close failure")

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=XattrAndCloseFailure()
        ).replace(_intent(snapshot))

        assert result.status.value == "rejected"
        assert result.owned_descriptors_closed is False
        assert result.replacement_operation_observed is False
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
    finally:
        manager.cleanup(handle)


def test_unexpected_readback_exception_closes_descriptor_and_reports_unknown_mutation(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class ReadbackFailure(source_writer._SystemSourceWriterOperations):
        renamed = False
        readback_descriptors: set[int] = set()
        closed: set[int] = set()

        @staticmethod
        def rename(source: str, target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            os.rename(source, target, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            ReadbackFailure.renamed = True

        @staticmethod
        def open(path: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
            descriptor = os.open(path, flags, mode, dir_fd=dir_fd)
            if ReadbackFailure.renamed:
                ReadbackFailure.readback_descriptors.add(descriptor)
            return descriptor

        @staticmethod
        def fstat(descriptor: int) -> os.stat_result:
            if descriptor in ReadbackFailure.readback_descriptors:
                raise RuntimeError("private readback failure /home/operator")
            return os.fstat(descriptor)

        @staticmethod
        def close(descriptor: int) -> None:
            os.close(descriptor)
            ReadbackFailure.closed.add(descriptor)

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=ReadbackFailure()
        ).replace(_intent(snapshot))

        assert result.status.value == "mutation_attempted_unknown"
        assert result.source_integrity.value == "unknown"
        assert result.replacement_operation_observed is True
        assert result.readback_confirmed is None
        assert result.owned_descriptors_closed is True
        assert ReadbackFailure.readback_descriptors <= ReadbackFailure.closed
        assert (handle.source_root / "src" / "target.py").read_bytes() == _REPLACEMENT
    finally:
        manager.cleanup(handle)


def test_writer_handles_keyboard_interrupt_during_pinned_preflight(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class InterruptDuringPin(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def fstat(_descriptor: int) -> os.stat_result:
            raise KeyboardInterrupt

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=InterruptDuringPin()
        ).replace(_intent(snapshot))

        assert result.status.value == "rejected"
        assert result.cancelled is True
        assert result.owned_descriptors_closed is True
        assert result.replacement_operation_observed is False
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
    finally:
        manager.cleanup(handle)


def test_writer_handles_keyboard_interrupt_during_temp_write_with_cleanup(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class InterruptDuringWrite(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def write(_descriptor: int, _content: bytes) -> int:
            raise KeyboardInterrupt

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=InterruptDuringWrite()
        ).replace(_intent(snapshot))

        assert result.status.value == "rejected"
        assert result.cancelled is True
        assert result.temporary_cleanup_succeeded is True
        assert result.owned_descriptors_closed is True
        assert result.replacement_operation_observed is False
        assert (handle.source_root / "src" / "target.py").read_bytes() == _ORIGINAL
        assert not tuple((handle.source_root / "src").glob(".repopilot-*"))
    finally:
        manager.cleanup(handle)


def test_writer_records_keyboard_interrupt_during_final_descriptor_cleanup(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class InterruptDuringClose(source_writer._SystemSourceWriterOperations):
        renamed = False
        interrupted = False

        @staticmethod
        def rename(source: str, target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            os.rename(source, target, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            InterruptDuringClose.renamed = True

        @staticmethod
        def close(descriptor: int) -> None:
            os.close(descriptor)
            if InterruptDuringClose.renamed and not InterruptDuringClose.interrupted:
                InterruptDuringClose.interrupted = True
                raise KeyboardInterrupt

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=InterruptDuringClose()
        ).replace(_intent(snapshot))

        assert result.cancelled is True
        assert result.status.value == "applied_durability_uncertain"
        assert result.readback_confirmed is True
        assert result.owned_descriptors_closed is False
    finally:
        manager.cleanup(handle)


def test_writer_interruption_state_does_not_leak_between_calls(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class InterruptOnce(source_writer._SystemSourceWriterOperations):
        renamed = False
        interrupted = False

        @staticmethod
        def rename(source: str, target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            os.rename(source, target, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            InterruptOnce.renamed = True

        @staticmethod
        def close(descriptor: int) -> None:
            os.close(descriptor)
            if InterruptOnce.renamed and not InterruptOnce.interrupted:
                InterruptOnce.interrupted = True
                raise KeyboardInterrupt

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        intent = _intent(snapshot)
        writer = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=InterruptOnce()
        )

        first = writer.replace(intent)
        second = writer.replace(intent)

        assert first.cancelled is True
        assert second.cancelled is False
        assert second.status.value == "rejected"
    finally:
        manager.cleanup(handle)


def test_writer_does_not_confirm_replacement_after_parent_mapping_changes(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)
    source = handle.source_root

    class ReplaceParentAfterRename(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def rename(source_name: str, target_name: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            os.rename(source_name, target_name, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            (source / "src").rename(source / "src-detached")
            (source / "src").mkdir()
            (source / "src" / "target.py").write_bytes(b"external replacement\n")

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager,
            handle,
            SourceWriterLimits(1024, 1024),
            operations=ReplaceParentAfterRename(),
        ).replace(_intent(snapshot))

        assert result.status.value == "mutation_attempted_unknown"
        assert result.replacement_operation_observed is True
        assert result.readback_confirmed is None
        assert result.source_integrity.value == "unknown"
        assert (source / "src" / "target.py").read_bytes() == b"external replacement\n"
    finally:
        manager.cleanup(handle)


def test_writer_reconciles_keyboard_interrupt_after_rename(tmp_path: Path) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class RenameThenInterrupt(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def rename(source: str, target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            os.rename(source, target, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            raise KeyboardInterrupt

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager, handle, SourceWriterLimits(1024, 1024), operations=RenameThenInterrupt()
        ).replace(_intent(snapshot))

        assert result.cancelled is True
        assert result.replacement_operation_observed is True
        assert result.readback_confirmed is True
        assert result.status.value in {"applied_confirmed", "applied_durability_uncertain"}
        assert (handle.source_root / "src" / "target.py").read_bytes() == _REPLACEMENT
    finally:
        manager.cleanup(handle)


def test_writer_reports_interruption_during_finalization_without_false_success(
    tmp_path: Path,
) -> None:
    import repopilot.application.source_writer as source_writer

    _, manager, handle = _prepared(tmp_path)

    class InterruptAfterModeChange(source_writer._SystemSourceWriterOperations):
        @staticmethod
        def rename(source: str, target: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
            os.rename(source, target, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

        @staticmethod
        def fchmod(descriptor: int, mode: int) -> None:
            os.fchmod(descriptor, mode)
            raise KeyboardInterrupt

    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        result = SourceFileWriter(
            manager,
            handle,
            SourceWriterLimits(1024, 1024),
            operations=InterruptAfterModeChange(),
        ).replace(_intent(snapshot))

        assert result.cancelled is True
        assert result.replacement_operation_observed is True
        assert result.readback_confirmed is True
        assert result.status.value == "applied_durability_uncertain"
        assert result.file_fsync_completed is False
        assert (handle.source_root / "src" / "target.py").read_bytes() == _REPLACEMENT
    finally:
        manager.cleanup(handle)
