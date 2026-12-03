"""Linux security tests for the trusted same-file staged revision protocol."""

from __future__ import annotations

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Event, current_thread

import pytest

from repopilot.application.patch_staging import PatchStager
from repopilot.application.repair_loop import _source_matches_baseline
from repopilot.sandbox.patches import (
    FileReplacement,
    PatchFailure,
    PatchProposal,
    PatchStagingStatus,
)
from repopilot.sandbox.workspace import WorkspaceManager, workspace_identity_for_handle
from repopilot.security.capabilities import Capability
from repopilot.security.policy import AuthorizationContext, ExecutionWorkspace

pytestmark = [
    pytest.mark.security,
    pytest.mark.skipif(
        not sys.platform.startswith("linux"), reason="Secure staging is Linux-only."
    ),
]

_PATH = "src/one.py"
_ORIGINAL = b"VALUE = 1\n"
_INITIAL = b"VALUE = 2\n"
_REPAIR = b"VALUE = 3\n"


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _proposal(path: str, expected: str, content: bytes) -> PatchProposal:
    return PatchProposal(
        replacements=(
            FileReplacement(
                path=path,
                operation="replace_text",
                expected_sha256=expected,
                content=content.decode("utf-8"),
            ),
        )
    )


def _workspace(tmp_path: Path, *, allow: bool = True):
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    (source / _PATH).write_bytes(_ORIGINAL)
    (source / "src/two.py").write_bytes(b"VALUE = 10\n")
    staging_parent = tmp_path / "staging-parent"
    staging_parent.mkdir()
    manager = WorkspaceManager(temp_root=staging_parent)
    handle = manager.prepare(source)
    authorization = AuthorizationContext(
        run_id="repair-run",
        workspace_root=handle.staging_root,
        workspace=ExecutionWorkspace.STAGING,
        workspace_identity=workspace_identity_for_handle(handle),
        allowed_capabilities=(
            frozenset({Capability.STAGED_FILE_MODIFICATION}) if allow else frozenset()
        ),
    )
    stager = PatchStager(manager, handle, authorization)
    return source, manager, handle, authorization, stager


def _stage_initial(stager: PatchStager) -> None:
    result = stager.stage(_proposal(_PATH, _digest(_ORIGINAL), _INITIAL))
    assert result.status is PatchStagingStatus.STAGED


def test_revision_uses_current_hash_and_diff_keeps_original_baseline(tmp_path: Path) -> None:
    _source, manager, handle, _authorization, stager = _workspace(tmp_path)
    try:
        _stage_initial(stager)
        current_hash = _digest((handle.staging_root / _PATH).read_bytes())

        result = stager.revise(
            _proposal(_PATH, current_hash, _REPAIR),
            authorized_path=_PATH,
            baseline_sha256=_digest(_ORIGINAL),
            expected_current_sha256=current_hash,
        )

        assert result.status is PatchStagingStatus.STAGED
        assert result.applied[0].before_sha256 == current_hash
        assert result.applied[0].after_sha256 == _digest(_REPAIR)
        assert (handle.staging_root / _PATH).read_bytes() == _REPAIR
        diff = stager.generate_diff()
        assert "-VALUE = 1" in diff.text
        assert "+VALUE = 3" in diff.text
        assert "VALUE = 2" not in diff.text
    finally:
        manager.close()


def test_revision_rejects_stale_current_hash_without_changing_candidate(tmp_path: Path) -> None:
    _source, manager, handle, _authorization, stager = _workspace(tmp_path)
    try:
        _stage_initial(stager)
        before = (handle.staging_root / _PATH).read_bytes()

        result = stager.revise(
            _proposal(_PATH, _digest(_ORIGINAL), _REPAIR),
            authorized_path=_PATH,
            baseline_sha256=_digest(_ORIGINAL),
            expected_current_sha256=_digest(_INITIAL),
        )

        assert result.status is PatchStagingStatus.FAILED
        assert result.reason is PatchFailure.SOURCE_CHANGED
        assert (handle.staging_root / _PATH).read_bytes() == before
    finally:
        manager.close()


def test_revision_is_bound_to_one_file_and_original_baseline(tmp_path: Path) -> None:
    _source, manager, handle, _authorization, stager = _workspace(tmp_path)
    try:
        _stage_initial(stager)
        current_hash = _digest((handle.staging_root / _PATH).read_bytes())

        wrong_path = stager.revise(
            _proposal("src/two.py", _digest(b"VALUE = 10\n"), _REPAIR),
            authorized_path=_PATH,
            baseline_sha256=_digest(_ORIGINAL),
            expected_current_sha256=_digest(b"VALUE = 10\n"),
        )
        wrong_baseline = stager.revise(
            _proposal(_PATH, current_hash, _REPAIR),
            authorized_path=_PATH,
            baseline_sha256="f" * 64,
            expected_current_sha256=current_hash,
        )

        assert wrong_path.status is PatchStagingStatus.FAILED
        assert wrong_path.reason is PatchFailure.PATH_NOT_ELIGIBLE
        assert wrong_baseline.status is PatchStagingStatus.FAILED
        assert (handle.staging_root / _PATH).read_bytes() == _INITIAL
    finally:
        manager.close()


def test_revision_rejects_unrelated_workspace_mutation(tmp_path: Path) -> None:
    _source, manager, handle, _authorization, stager = _workspace(tmp_path)
    try:
        _stage_initial(stager)
        current_hash = _digest((handle.staging_root / _PATH).read_bytes())
        (handle.staging_root / "src/two.py").write_bytes(b"VALUE = 99\n")

        result = stager.revise(
            _proposal(_PATH, current_hash, _REPAIR),
            authorized_path=_PATH,
            baseline_sha256=_digest(_ORIGINAL),
            expected_current_sha256=current_hash,
        )

        assert result.status is PatchStagingStatus.FAILED
        assert result.reason is PatchFailure.WORKSPACE_MISMATCH
        assert (handle.staging_root / _PATH).read_bytes() == _INITIAL
    finally:
        manager.close()


@pytest.mark.parametrize("substitution", ["symlink", "hardlink"])
def test_revision_rejects_link_substitution(tmp_path: Path, substitution: str) -> None:
    source, manager, handle, _authorization, stager = _workspace(tmp_path)
    try:
        _stage_initial(stager)
        target = handle.staging_root / _PATH
        target.unlink()
        if substitution == "symlink":
            target.symlink_to(source / _PATH)
        else:
            target.hardlink_to(handle.staging_root / "src/two.py")

        result = stager.revise(
            _proposal(_PATH, _digest(_INITIAL), _REPAIR),
            authorized_path=_PATH,
            baseline_sha256=_digest(_ORIGINAL),
            expected_current_sha256=_digest(_INITIAL),
        )

        assert result.status is PatchStagingStatus.FAILED
        assert result.reason in {
            PatchFailure.WORKSPACE_MISMATCH,
            PatchFailure.PATH_NOT_ELIGIBLE,
            PatchFailure.POLICY_DENIED,
        }
    finally:
        manager.close()


def test_revision_rechecks_staged_write_capability(tmp_path: Path) -> None:
    _source, manager, handle, _authorization, allowed_stager = _workspace(tmp_path)
    try:
        _stage_initial(allowed_stager)
        current_hash = _digest((handle.staging_root / _PATH).read_bytes())
        denied = PatchStager(
            manager,
            handle,
            AuthorizationContext(
                run_id="repair-run",
                workspace_root=handle.staging_root,
                workspace=ExecutionWorkspace.STAGING,
                workspace_identity=workspace_identity_for_handle(handle),
                allowed_capabilities=frozenset(),
            ),
        )

        result = denied.revise(
            _proposal(_PATH, current_hash, _REPAIR),
            authorized_path=_PATH,
            baseline_sha256=_digest(_ORIGINAL),
            expected_current_sha256=current_hash,
        )

        assert result.status is PatchStagingStatus.FAILED
        assert result.reason is PatchFailure.POLICY_DENIED
        assert (handle.staging_root / _PATH).read_bytes() == _INITIAL
    finally:
        manager.close()


def test_source_baseline_check_detects_an_unexpected_source_change(tmp_path: Path) -> None:
    source, manager, handle, _authorization, _stager = _workspace(tmp_path)
    try:
        assert _source_matches_baseline(handle)
        (source / _PATH).write_bytes(b"VALUE = 999\n")

        assert not _source_matches_baseline(handle)
    finally:
        manager.close()


def test_revision_holds_workspace_lock_through_integrity_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, manager, handle, _authorization, stager = _workspace(tmp_path)
    revision_written = Event()
    allow_revision_to_verify = Event()
    competing_lock_attempted = Event()
    competing_lock_acquired = Event()
    original_synchronize = manager.synchronized
    original_replace = stager._writer.replace_bytes

    @contextmanager
    def observe_synchronize(workspace_handle):
        competing = current_thread().name.startswith("competing")
        if competing:
            competing_lock_attempted.set()
        with original_synchronize(workspace_handle):
            if competing:
                competing_lock_acquired.set()
            yield

    def pause_after_revision_write(
        relative_path: str,
        *,
        expected_sha256: str,
        content: bytes,
        max_original_bytes: int,
        max_replacement_bytes: int,
    ) -> str:
        digest = original_replace(
            relative_path,
            expected_sha256=expected_sha256,
            content=content,
            max_original_bytes=max_original_bytes,
            max_replacement_bytes=max_replacement_bytes,
        )
        if current_thread().name.startswith("revision"):
            revision_written.set()
            assert allow_revision_to_verify.wait(timeout=5)
        return digest

    monkeypatch.setattr(manager, "synchronized", observe_synchronize)
    monkeypatch.setattr(stager._writer, "replace_bytes", pause_after_revision_write)
    try:
        _stage_initial(stager)
        current_hash = _digest((handle.staging_root / _PATH).read_bytes())

        def revise():
            return stager.revise(
                _proposal(_PATH, current_hash, _REPAIR),
                authorized_path=_PATH,
                baseline_sha256=_digest(_ORIGINAL),
                expected_current_sha256=current_hash,
            )

        def write_other_file() -> str:
            return manager.write_access(handle).replace_bytes(
                "src/two.py",
                expected_sha256=_digest(b"VALUE = 10\n"),
                content=b"VALUE = 11\n",
                max_original_bytes=stager.limits.max_file_bytes,
                max_replacement_bytes=stager.limits.max_file_bytes,
            )

        with (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="revision") as revision_pool,
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="competing") as competing_pool,
        ):
            revision = revision_pool.submit(revise)
            assert revision_written.wait(timeout=5)
            competing = competing_pool.submit(write_other_file)
            assert competing_lock_attempted.wait(timeout=5)
            # The first revision is paused after replacement but before readback
            # and whole-workspace integrity verification.
            assert not competing_lock_acquired.is_set()
            allow_revision_to_verify.set()
            result = revision.result(timeout=5)
            competing_digest = competing.result(timeout=5)

        assert result.status is PatchStagingStatus.STAGED
        assert result.applied[0].after_sha256 == _digest(_REPAIR)
        assert (handle.staging_root / _PATH).read_bytes() == _REPAIR
        assert (handle.staging_root / "src/two.py").read_bytes() == b"VALUE = 11\n"
        assert competing_digest == _digest(b"VALUE = 11\n")
        assert (source / _PATH).read_bytes() == _ORIGINAL
        assert (source / "src/two.py").read_bytes() == b"VALUE = 10\n"
    finally:
        allow_revision_to_verify.set()
        manager.close()


def test_concurrent_revisions_use_compare_and_swap(tmp_path: Path) -> None:
    source, manager, handle, _authorization, stager = _workspace(tmp_path)
    try:
        _stage_initial(stager)
        current_hash = _digest((handle.staging_root / _PATH).read_bytes())
        barrier = Barrier(2)

        def revise(content: bytes):
            barrier.wait(timeout=5)
            return stager.revise(
                _proposal(_PATH, current_hash, content),
                authorized_path=_PATH,
                baseline_sha256=_digest(_ORIGINAL),
                expected_current_sha256=current_hash,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = tuple(pool.map(revise, (_REPAIR, b"VALUE = 4\n")))

        assert sorted(item.status.value for item in results) == ["failed", "staged"]
        failed = next(item for item in results if item.status is PatchStagingStatus.FAILED)
        staged = next(item for item in results if item.status is PatchStagingStatus.STAGED)
        assert failed.reason is PatchFailure.SOURCE_CHANGED
        final_bytes = (handle.staging_root / _PATH).read_bytes()
        assert final_bytes in {_REPAIR, b"VALUE = 4\n"}
        assert _digest(final_bytes) == staged.applied[0].after_sha256
        assert (source / _PATH).read_bytes() == _ORIGINAL
    finally:
        manager.close()
