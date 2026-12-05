"""Source writer confinement tests; all writes target temporary synthetic repositories."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from repopilot.application.source_identity import SourceIdentitySnapshot
from repopilot.application.source_writer import (
    SourceFileWriter,
    SourceWriterFailure,
    SourceWriterLimits,
    _SystemSourceWriterOperations,
    _trusted_source_write_intent,
)
from repopilot.sandbox.workspace import WorkspaceManager
from repopilot.tools.proposals import create_patch_proposal_registry

pytestmark = pytest.mark.security


def test_rejected_source_write_does_not_change_synthetic_repository_or_git_metadata(
    tmp_path: Path,
) -> None:
    source = tmp_path / "synthetic"
    (source / "src").mkdir(parents=True)
    (source / "src" / "target.py").write_bytes(b"VALUE = 1\n")
    (source / ".git").mkdir()
    (source / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    manager = WorkspaceManager(temp_root=staging)
    handle = manager.prepare(source)
    before_head = (source / ".git" / "HEAD").read_bytes()
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        intent = _trusted_source_write_intent(
            snapshot,
            "src/target.py",
            hashlib.sha256(b"VALUE = 1\n").hexdigest(),
            hashlib.sha256(b"VALUE = 2\n").hexdigest(),
            b"VALUE = 2\n",
        )

        class DeniedFilesystem(_SystemSourceWriterOperations):
            @staticmethod
            def filesystem_type(_descriptor: int) -> str:
                return "nfs"

        unsafe = SourceFileWriter(
            manager,
            handle,
            SourceWriterLimits(1024, 1024),
            operations=DeniedFilesystem(),
        )

        result = unsafe.replace(intent)

        assert result.reason_code == SourceWriterFailure.UNSUPPORTED_FILESYSTEM.value
        assert (source / "src" / "target.py").read_bytes() == b"VALUE = 1\n"
        assert (source / ".git" / "HEAD").read_bytes() == before_head
        assert not tuple((source / "src").glob(".repopilot-*"))
        assert not result.source_path.startswith("/")
        assert str(source) not in repr(result)
        assert "VALUE = 1" not in repr(result)
        assert "synthetic" not in repr(result)
    finally:
        manager.cleanup(handle)


def test_successful_writer_is_confined_to_one_source_path_and_not_a_cli_tool(
    tmp_path: Path,
) -> None:
    from repopilot.cli.main import app
    from repopilot.tools.readonly import create_readonly_tool_registry

    source = tmp_path / "synthetic"
    (source / "src").mkdir(parents=True)
    target = source / "src" / "target.py"
    target.write_bytes(b"VALUE = 1\n")
    unrelated = source / "src" / "other.py"
    unrelated.write_bytes(b"OTHER = 1\n")
    (source / ".git").mkdir()
    (source / ".git" / "HEAD").write_bytes(b"sentinel")
    git_before = (source / ".git" / "HEAD").read_bytes()
    other_before = unrelated.read_bytes()
    staging = tmp_path / "staging"
    staging.mkdir()
    manager = WorkspaceManager(temp_root=staging)
    handle = manager.prepare(source)
    try:
        snapshot = SourceIdentitySnapshot.capture(manager, handle, "src/target.py")
        intent = _trusted_source_write_intent(
            snapshot,
            "src/target.py",
            hashlib.sha256(b"VALUE = 1\n").hexdigest(),
            hashlib.sha256(b"VALUE = 2\n").hexdigest(),
            b"VALUE = 2\n",
        )

        result = SourceFileWriter(manager, handle, SourceWriterLimits(1024, 1024)).replace(intent)

        assert result.status.value == "applied_confirmed"
        assert target.read_bytes() == b"VALUE = 2\n"
        assert unrelated.read_bytes() == other_before
        assert (source / ".git" / "HEAD").read_bytes() == git_before
        assert not tuple((source / "src").glob(".repopilot-*"))
        assert "apply" not in {command.name for command in app.registered_commands}
        assert "source_write" not in create_readonly_tool_registry().names
        assert "source_write" not in create_patch_proposal_registry().names
        assert not hasattr(result, "content")
        assert not hasattr(result, "absolute_path")
    finally:
        manager.cleanup(handle)
