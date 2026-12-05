import errno
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest

import repopilot.persistence.sqlite_storage as sqlite_storage
from repopilot.application.cli_workflow import WorkflowReport
from repopilot.persistence.run_history import project_workflow_report
from repopilot.persistence.sqlite_storage import (
    SQLiteRunHistoryRepository,
    StorageConfig,
    StorageOpenStatus,
)

_detect_filesystem = sqlite_storage._filesystem_type


def _record():
    report = WorkflowReport(
        max_requests=1,
        max_input_tokens=500,
        max_output_tokens=200,
        max_repairs=0,
        max_wall_seconds=30,
        run_id=UUID("81000000-0000-4000-8000-000000000001"),
        repository_identity=None,
        task_sha256="a" * 64,
        mode="dry_run",
        status="dry_run",
        reason="scope_preview",
        source_path="src/target.py",
        provider=None,
        model=None,
    )
    return project_workflow_report(report, recorded_at=datetime.now(UTC))


@pytest.fixture(autouse=True)
def allow_test_filesystem(monkeypatch):
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "ext4")


def _config(tmp_path: Path, directory: Path | None = None) -> StorageConfig:
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    return StorageConfig(data_dir=directory or (tmp_path / "private"), source_repository=source)


def test_symlinked_data_directory_is_rejected_without_creating_target(tmp_path):
    target = tmp_path / "target"
    link = tmp_path / "link"
    target.mkdir(mode=0o700)
    link.symlink_to(target, target_is_directory=True)

    result = SQLiteRunHistoryRepository.open_for_write(_config(tmp_path, link))

    assert result.status is StorageOpenStatus.UNSAFE_STORAGE_PATH
    assert not (target / "repopilot.db").exists()


def test_symlinked_database_is_rejected_without_following_target(tmp_path):
    config = _config(tmp_path)
    config.data_dir.mkdir(mode=0o700)
    target = tmp_path / "outside.db"
    target.write_bytes(b"unrelated data")
    target.chmod(0o600)
    config.database_path.symlink_to(target)

    result = SQLiteRunHistoryRepository.open_for_write(config)

    assert result.status is StorageOpenStatus.UNSAFE_STORAGE_PATH
    assert target.read_bytes() == b"unrelated data"


def test_permissive_database_file_is_rejected_without_chmod_or_recreation(tmp_path):
    config = _config(tmp_path)
    initialized = SQLiteRunHistoryRepository.open_for_write(config)
    assert initialized.repository is not None
    initialized.repository.close()
    config.database_path.chmod(0o644)
    before = config.database_path.read_bytes()

    result = SQLiteRunHistoryRepository.open_read_only(config)

    assert result.status is StorageOpenStatus.UNSAFE_STORAGE_PATH
    assert config.database_path.stat().st_mode & 0o777 == 0o644
    assert config.database_path.read_bytes() == before


def test_sidecar_permissions_are_validated_without_mutation(tmp_path):
    config = _config(tmp_path)
    initialized = SQLiteRunHistoryRepository.open_for_write(config)
    assert initialized.repository is not None
    initialized.repository.close()
    sidecar = config.data_dir / "repopilot.db-wal"
    sidecar.write_bytes(b"test-owned sidecar")
    sidecar.chmod(0o644)
    before = sidecar.read_bytes()

    result = SQLiteRunHistoryRepository.open_read_only(config)

    assert result.status is StorageOpenStatus.UNSAFE_STORAGE_PATH
    assert sidecar.read_bytes() == before
    assert sidecar.stat().st_mode & 0o777 == 0o644


def test_restrictive_sidecar_is_treated_as_locked_without_mutation(tmp_path):
    config = _config(tmp_path)
    initialized = SQLiteRunHistoryRepository.open_for_write(config)
    assert initialized.repository is not None
    initialized.repository.close()
    sidecar = config.data_dir / "repopilot.db-journal"
    sidecar.write_bytes(b"test-owned sidecar")
    sidecar.chmod(0o600)

    result = SQLiteRunHistoryRepository.open_read_only(config)

    assert result.status.value == "database_locked"
    assert sidecar.read_bytes() == b"test-owned sidecar"


def test_permissive_data_directory_is_rejected(tmp_path):
    config = _config(tmp_path)
    config.data_dir.mkdir(mode=0o755, parents=True)
    config.data_dir.chmod(0o755)

    result = SQLiteRunHistoryRepository.open_for_write(config)

    assert result.status is StorageOpenStatus.UNSAFE_STORAGE_PATH
    assert not config.database_path.exists()


def test_world_writable_non_sticky_parent_is_rejected(tmp_path):
    unsafe_parent = tmp_path / "parent"
    unsafe_parent.mkdir(mode=0o777)
    unsafe_parent.chmod(0o777)
    config = _config(tmp_path, unsafe_parent / "child")

    result = SQLiteRunHistoryRepository.open_for_write(config)

    assert result.status is StorageOpenStatus.UNSAFE_STORAGE_PATH
    assert not (unsafe_parent / "child").exists()


@pytest.mark.skipif(os.geteuid() != 0, reason="requires root to assign test-owned uid")
def test_wrong_owner_parent_is_rejected(tmp_path):
    parent = tmp_path / "wrong-owner"
    parent.mkdir(mode=0o700)
    os.chown(parent, 65534, 65534)
    config = _config(tmp_path, parent / "private")

    result = SQLiteRunHistoryRepository.open_for_write(config)

    assert result.status is StorageOpenStatus.UNSAFE_STORAGE_PATH
    assert not (parent / "private").exists()


@pytest.mark.skipif(os.geteuid() != 0, reason="requires root to assign test-owned uid")
def test_wrong_owner_database_is_rejected(tmp_path):
    config = _config(tmp_path)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    opened.repository.close()
    os.chown(config.database_path, 65534, 65534)

    result = SQLiteRunHistoryRepository.open_read_only(config)

    assert result.status is StorageOpenStatus.UNSAFE_STORAGE_PATH


def test_unsupported_network_filesystem_is_rejected(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "nfs4")

    result = SQLiteRunHistoryRepository.open_for_write(config)

    assert result.status is StorageOpenStatus.UNSUPPORTED_FILESYSTEM
    assert not config.data_dir.exists()


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_non_linux_platform_is_rejected_without_creating_storage(tmp_path, monkeypatch, platform):
    config = _config(tmp_path)
    monkeypatch.setattr(sqlite_storage.sys, "platform", platform)

    result = SQLiteRunHistoryRepository.open_for_write(config)

    assert result.status is StorageOpenStatus.UNSUPPORTED_FILESYSTEM
    assert not config.data_dir.exists()


def test_actual_mount_detection_controls_production_filesystem_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(sqlite_storage, "_filesystem_type", _detect_filesystem)
    config = _config(tmp_path)
    filesystem = _detect_filesystem(config.data_dir)

    result = SQLiteRunHistoryRepository.open_for_write(config)

    if filesystem in {"ext4", "xfs", "btrfs", "f2fs"}:
        assert result.status is StorageOpenStatus.INITIALIZED
        assert result.repository is not None
        result.repository.close()
    else:
        assert result.status is StorageOpenStatus.UNSUPPORTED_FILESYSTEM
        assert not config.data_dir.exists()


def test_environment_cannot_enable_a_test_filesystem_override(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setenv("REPOPILOT_FILESYSTEM_TYPE", "ext4")
    monkeypatch.setattr("repopilot.persistence.sqlite_storage._filesystem_type", lambda _: "nfs4")

    result = SQLiteRunHistoryRepository.open_for_write(config)

    assert result.status is StorageOpenStatus.UNSUPPORTED_FILESYSTEM
    assert not config.data_dir.exists()


def test_database_directory_inside_source_repository_is_rejected(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError, match="storage_inside_source_repository"):
        StorageConfig(data_dir=source / ".repopilot", source_repository=source)
    assert not (source / ".repopilot").exists()


def test_database_path_replacement_after_open_is_detected_before_write(tmp_path):
    config = _config(tmp_path)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    repository = opened.repository
    original = config.data_dir / "original.db"
    config.database_path.rename(original)
    replacement = tmp_path / "replacement.db"
    replacement.write_bytes(b"do not touch")
    replacement.chmod(0o600)
    config.database_path.symlink_to(replacement)

    result = repository.insert(_record())

    assert result.status.value == "unsafe_storage_path"
    assert replacement.read_bytes() == b"do not touch"
    assert repository.get(_record().run_id).status.value == "unsafe_storage_path"
    repository.close()


def test_read_only_file_open_does_not_create_journal_or_wal_sidecars(tmp_path):
    config = _config(tmp_path)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    opened.repository.insert(_record())
    opened.repository.close()

    readonly = SQLiteRunHistoryRepository.open_read_only(config)
    assert readonly.repository is not None
    assert readonly.repository.get(_record().run_id).record is not None
    readonly.repository.close()

    names = {item.name for item in config.data_dir.iterdir()}
    assert names == {"repopilot.db"}


def test_parent_or_data_directory_mode_is_not_weakened_during_open(tmp_path):
    config = _config(tmp_path)
    result = SQLiteRunHistoryRepository.open_for_write(config)
    assert result.repository is not None
    result.repository.insert(_record())
    result.repository.close()

    assert config.data_dir.stat().st_mode & 0o777 == 0o700
    assert config.database_path.stat().st_mode & 0o777 == 0o600
    assert all(item.stat().st_mode & 0o777 == 0o600 for item in config.data_dir.iterdir())


def test_directory_permission_change_after_open_blocks_repository_operations(tmp_path):
    config = _config(tmp_path)
    opened = SQLiteRunHistoryRepository.open_for_write(config)
    assert opened.repository is not None
    repository = opened.repository
    config.data_dir.chmod(0o755)

    inserted = repository.insert(_record())
    listed = repository.list_recent(10)

    assert inserted.status.value == "unsafe_storage_path"
    assert listed.status.value == "unsafe_storage_path"
    assert config.data_dir.stat().st_mode & 0o777 == 0o755
    repository.close()


def test_directory_permission_change_before_database_open_fails_closed(tmp_path, monkeypatch):
    config = _config(tmp_path)
    initialized = SQLiteRunHistoryRepository.open_for_write(config)
    assert initialized.repository is not None
    initialized.repository.close()
    original_open = sqlite_storage._open_database_file

    def change_permissions_then_open(directory_fd, *, read_only):
        config.data_dir.chmod(0o755)
        return original_open(directory_fd, read_only=read_only)

    monkeypatch.setattr(sqlite_storage, "_open_database_file", change_permissions_then_open)

    result = SQLiteRunHistoryRepository.open_read_only(config)

    assert result.status is StorageOpenStatus.UNSAFE_STORAGE_PATH


def test_read_only_filesystem_write_failure_is_safe_and_preserves_database(tmp_path, monkeypatch):
    config = _config(tmp_path)
    initialized = SQLiteRunHistoryRepository.open_for_write(config)
    assert initialized.repository is not None
    initialized.repository.close()
    before = config.database_path.read_bytes()
    original_open = sqlite_storage.os.open

    def reject_database_write(path, flags, *args, **kwargs):
        if path == "repopilot.db" and flags & os.O_RDWR:
            raise OSError(errno.EROFS, "read-only filesystem")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(sqlite_storage.os, "open", reject_database_write)

    result = SQLiteRunHistoryRepository.open_for_write(config)

    assert result.status is StorageOpenStatus.STORAGE_UNAVAILABLE
    assert config.database_path.read_bytes() == before


def test_repository_close_releases_descriptors_when_engine_disposal_fails(tmp_path, monkeypatch):
    opened = SQLiteRunHistoryRepository.open_for_write(_config(tmp_path))
    assert opened.repository is not None
    repository = opened.repository
    descriptors = (repository._database_fd, repository._directory_fd)

    def fail_dispose():
        raise OSError("synthetic disposal failure")

    monkeypatch.setattr(repository._engine, "dispose", fail_dispose)
    with pytest.raises(OSError, match="synthetic disposal failure"):
        repository.close()

    assert repository._closed is True
    for descriptor in descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)
