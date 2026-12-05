from pathlib import Path

import pytest

from repopilot.persistence.sqlite_storage import StorageConfig


def test_default_storage_location_is_outside_the_source_repository(tmp_path):
    repository = tmp_path / "project"
    repository.mkdir()

    config = StorageConfig.default_for(repository)

    assert config.data_dir == Path.home() / ".local" / "share" / "repopilot"
    assert config.source_repository == repository
    assert config.database_name == "repopilot.db"


@pytest.mark.parametrize("directory", [Path("relative/data"), Path("/tmp/../var/lib/repopilot")])
def test_storage_config_rejects_relative_and_traversal_paths(tmp_path, directory):
    repository = tmp_path / "project"
    repository.mkdir()

    with pytest.raises(ValueError, match="unsafe_storage_path"):
        StorageConfig(data_dir=directory, source_repository=repository)


def test_storage_config_rejects_database_directory_inside_source_repository(tmp_path):
    repository = tmp_path / "project"
    repository.mkdir()

    with pytest.raises(ValueError, match="storage_inside_source_repository"):
        StorageConfig(data_dir=repository / ".local-data", source_repository=repository)


def test_storage_config_rejects_filesystem_root_as_data_directory(tmp_path):
    repository = tmp_path / "project"
    repository.mkdir()

    with pytest.raises(ValueError, match="unsafe_storage_path"):
        StorageConfig(data_dir=Path("/"), source_repository=repository)


def test_storage_config_rejects_unbounded_busy_timeout(tmp_path):
    repository = tmp_path / "project"
    repository.mkdir()

    with pytest.raises(ValueError, match="invalid_busy_timeout"):
        StorageConfig(
            data_dir=tmp_path / "data",
            source_repository=repository,
            busy_timeout_ms=30_000,
        )
