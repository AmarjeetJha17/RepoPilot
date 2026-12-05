"""Read-only source identity snapshot contracts."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from repopilot.application.source_identity import (
    SourceIdentityReasonCode,
    SourceIdentitySnapshot,
    revalidate_source_identity,
)
from repopilot.sandbox.workspace import WorkspaceLimits, WorkspaceManager

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(os.name != "posix", reason="Descriptor-relative snapshots are Linux-only."),
]


def _prepared(tmp_path: Path):
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    target = source / "src" / "target.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    manager = WorkspaceManager(temp_root=staging)
    handle = manager.prepare(source)
    return source, target, manager, handle


def test_snapshot_is_immutable_and_revalidates_unchanged_source(tmp_path: Path) -> None:
    source, _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")

        result = revalidate_source_identity(manager, handle, snapshot)

        assert result.valid
        assert result.reason is None
        assert snapshot.relative_path == "src/target.py"
        assert snapshot.baseline_sha256 == snapshot.content_sha256
        assert snapshot.digest.startswith("sha256:")
        assert str(source) not in repr(snapshot)
    finally:
        manager.cleanup(handle)


def test_snapshot_revalidation_rejects_same_content_file_inode_replacement(
    tmp_path: Path,
) -> None:
    _, target, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        replacement = target.with_name("replacement.py")
        replacement.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        os.replace(replacement, target)

        result = revalidate_source_identity(manager, handle, snapshot)

        assert not result.valid
        assert result.reason is SourceIdentityReasonCode.TARGET_CHANGED
    finally:
        manager.cleanup(handle)


def test_snapshot_capture_rejects_inode_changed_after_workspace_baseline(tmp_path: Path) -> None:
    _, target, manager, handle = _prepared(tmp_path)
    try:
        replacement = target.with_name("replacement.py")
        replacement.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        os.replace(replacement, target)

        with pytest.raises(ValueError) as error:
            SourceIdentitySnapshot.capture(manager, handle, "src/target.py")

        assert error.value.args == (SourceIdentityReasonCode.TARGET_CHANGED.value,)
    finally:
        manager.cleanup(handle)


def test_snapshot_revalidation_rejects_parent_directory_replacement(tmp_path: Path) -> None:
    source, _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        (source / "src").rename(source / "src-old")
        (source / "src").mkdir()
        (source / "src" / "target.py").write_text("VALUE = 1\n", encoding="utf-8")

        result = revalidate_source_identity(manager, handle, snapshot)

        assert not result.valid
        assert result.reason is SourceIdentityReasonCode.PARENT_CHANGED
    finally:
        manager.cleanup(handle)


def test_snapshot_revalidation_rejects_repository_root_replacement(tmp_path: Path) -> None:
    source, _, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        source.rename(tmp_path / "source-old")
        (tmp_path / "source" / "src").mkdir(parents=True)
        (tmp_path / "source" / "src" / "target.py").write_text("VALUE = 1\n", encoding="utf-8")

        result = revalidate_source_identity(manager, handle, snapshot)

        assert not result.valid
        assert result.reason is SourceIdentityReasonCode.REPOSITORY_CHANGED
    finally:
        manager.cleanup(handle)


@pytest.mark.parametrize(
    "path",
    ["../target.py", "/src/target.py", "src/../target.py", "other.py", "src/secrets.py"],
)
def test_snapshot_rejects_paths_outside_single_src_python_file_scope(
    tmp_path: Path, path: str
) -> None:
    _, _, manager, handle = _prepared(tmp_path)
    try:
        with pytest.raises(ValueError) as error:
            SourceIdentitySnapshot.capture(manager, handle, path)
        assert error.value.args == (SourceIdentityReasonCode.INVALID_PATH.value,)
    finally:
        manager.cleanup(handle)


def test_snapshot_rejects_symlink_and_hardlink_targets(tmp_path: Path) -> None:
    source, target, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        target.unlink()
        outside = tmp_path / "outside.py"
        outside.write_text("VALUE = 1\n", encoding="utf-8")
        target.symlink_to(outside)
        symlink_result = revalidate_source_identity(manager, handle, snapshot)
        assert not symlink_result.valid
        assert symlink_result.reason is SourceIdentityReasonCode.SYMLINK_REJECTED

        target.unlink()
        target.hardlink_to(outside)
        hardlink_result = revalidate_source_identity(manager, handle, snapshot)
        assert not hardlink_result.valid
        assert hardlink_result.reason is SourceIdentityReasonCode.HARDLINK_REJECTED
    finally:
        manager.cleanup(handle)


def test_snapshot_rejects_changed_content_and_unsafe_permissions(tmp_path: Path) -> None:
    _, target, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        target.write_text("VALUE = 2\n", encoding="utf-8")
        changed = revalidate_source_identity(manager, handle, snapshot)
        assert changed.reason is SourceIdentityReasonCode.TARGET_CHANGED

        target.write_text("VALUE = 1\n", encoding="utf-8")
        target.chmod(0o666)
        permissions = revalidate_source_identity(manager, handle, snapshot)
        assert permissions.reason is SourceIdentityReasonCode.UNSAFE_PERMISSIONS
    finally:
        target.chmod(0o600)
        manager.cleanup(handle)


def test_snapshot_rejects_non_utf8_or_binary_source(tmp_path: Path) -> None:
    _, target, manager, handle = _prepared(tmp_path)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        target.write_bytes(b"VALUE = 1\x00\n")

        result = revalidate_source_identity(manager, handle, snapshot)

        assert not result.valid
        assert result.reason is SourceIdentityReasonCode.INVALID_TEXT
    finally:
        manager.cleanup(handle)


def test_snapshot_rejects_special_file_oversize_and_mount_crossing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import repopilot.application.source_identity as source_identity

    source, target, manager, handle = _prepared(tmp_path)
    try:
        target.unlink()
        os.mkfifo(target)
        with pytest.raises(ValueError) as special:
            SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        assert special.value.args == (SourceIdentityReasonCode.UNSUPPORTED_FILE_TYPE.value,)

        target.unlink()
        target.write_bytes(b"x" * (WorkspaceLimits().max_file_bytes + 1))
        with pytest.raises(ValueError) as oversized:
            SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        assert oversized.value.args == (SourceIdentityReasonCode.TOO_LARGE.value,)

        target.write_text("VALUE = 1\n", encoding="utf-8")
        monkeypatch.setattr(
            source_identity,
            "_mount_points_under",
            lambda root, mounts: (root / "src",),
        )
        with pytest.raises(ValueError) as mount:
            SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        assert mount.value.args == (SourceIdentityReasonCode.MOUNT_CROSSING.value,)
    finally:
        manager.cleanup(handle)


def test_snapshot_rejects_unexpected_owner_and_extended_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import repopilot.application.source_identity as source_identity

    _, _, manager, handle = _prepared(tmp_path)
    try:
        expected_owner = os.geteuid()
        with monkeypatch.context() as scoped:
            scoped.setattr(source_identity.os, "geteuid", lambda: expected_owner + 1000)
            with pytest.raises(ValueError) as owner:
                SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        assert owner.value.args == (SourceIdentityReasonCode.OWNERSHIP_MISMATCH.value,)

        with monkeypatch.context() as scoped:
            scoped.setattr(source_identity.os, "listxattr", lambda descriptor: ["user.note"])
            with pytest.raises(ValueError) as metadata:
                SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        assert metadata.value.args == (SourceIdentityReasonCode.UNSUPPORTED_METADATA.value,)
    finally:
        manager.cleanup(handle)


def test_workspace_baseline_keeps_source_identity_ephemeral(tmp_path: Path) -> None:
    _, _, manager, handle = _prepared(tmp_path)
    try:
        baseline_json = handle.baseline.to_json()

        assert handle.baseline.files[0].source_identity is not None
        assert handle.baseline.files[0].source_parent_chain
        assert '"source_identity"' not in baseline_json
        assert '"inode"' not in baseline_json
    finally:
        manager.cleanup(handle)
