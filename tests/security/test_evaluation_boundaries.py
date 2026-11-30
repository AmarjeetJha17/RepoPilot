"""Evaluator-private data stays outside the agent workspace and evidence path."""

from __future__ import annotations

import asyncio
import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from repopilot.application.patch_proposals import PatchProposalStatus
from repopilot.application.patch_staging import PatchStagingStatus
from repopilot.application.repair_loop import (
    RepairAttemptRecord,
    RepairLoopResult,
    RepairOutcome,
    RepairState,
)
from repopilot.evaluation.manifest import load_manifest
from repopilot.evaluation.models import ArtifactReference, OracleReference, PrivateCaseArtifacts
from repopilot.evaluation.oracle import capture_final_candidate, score_candidate_with_docker
from repopilot.providers.base import ModelIdentifier
from repopilot.sandbox.execution import CleanupStatus
from repopilot.sandbox.workspace import WorkspaceManager

pytestmark = [
    pytest.mark.security,
    pytest.mark.skipif(
        not sys.platform.startswith("linux"), reason="Secure workspaces are Linux-only."
    ),
]


@pytest.fixture(scope="module")
def _suite():
    repository = Path(__file__).resolve().parents[2]
    suite_root = repository / "benchmarks" / "suites" / "python-maintenance-v1"
    return load_manifest(
        suite_root / "manifest.json",
        benchmark_root=suite_root / "fixtures",
    )


def _repair_result(run_id, case, candidate_sha: str) -> RepairLoopResult:
    return RepairLoopResult(
        run_id=run_id,
        model=ModelIdentifier("scripted", "test"),
        outcome=RepairOutcome.VERIFICATION_FAILED,
        final_state=RepairState.FAILED,
        initial_proposal_status=PatchProposalStatus.STAGED,
        candidate_count=1,
        repair_attempts=0,
        verification_executions=0,
        attempts=(
            RepairAttemptRecord(
                0,
                "0" * 64,
                candidate_sha,
                None,
                PatchStagingStatus.STAGED,
                (),
                "verification_failed",
            ),
        ),
        changed_paths=case.allowed_modification_paths,
        final_candidate_sha256=candidate_sha,
        diff=None,
        real_backend_used=False,
        image_digest=None,
        cleanup_status=CleanupStatus.REMOVED,
        all_required_checks_passed=False,
        source_unchanged=True,
    )


def test_final_candidate_handoff_reads_exact_staged_bytes_before_cleanup(
    tmp_path: Path, _suite
) -> None:
    suite = _suite
    case = suite.manifest.cases[0]
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    (source / "tests").mkdir()
    (source / "src" / "target.py").write_text("def transform(a, b): return a - b\n")
    (source / "tests" / "test_public.py").write_text("def test_public(): pass\n")
    manager = WorkspaceManager(temp_root=tmp_path / "manager")
    (tmp_path / "manager").mkdir()
    handle = manager.prepare(source)
    try:
        path = case.allowed_modification_paths[0]
        target = handle.staging_root / Path(path)
        candidate = b"def transform(a, b):\n    return a + b\n"
        target.write_bytes(candidate)
        candidate_sha = hashlib.sha256(candidate).hexdigest()
        result = _repair_result(uuid4(), case, candidate_sha)

        snapshot = capture_final_candidate(manager, handle, case, result)

        assert snapshot.candidate_sha256 == candidate_sha
        assert dict(snapshot.files)[path] == candidate
        assert all("oracle" not in name for name in snapshot.files)
    finally:
        manager.close()


def test_candidate_handoff_rejects_result_digest_mismatch(tmp_path: Path, _suite) -> None:
    suite = _suite
    case = suite.manifest.cases[0]
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    (source / "tests").mkdir()
    (source / "src" / "target.py").write_text("def transform(a, b): return a - b\n")
    (source / "tests" / "test_public.py").write_text("def test_public(): pass\n")
    manager_root = tmp_path / "manager"
    manager_root.mkdir()
    manager = WorkspaceManager(temp_root=manager_root)
    handle = manager.prepare(source)
    try:
        target = handle.staging_root / Path(case.allowed_modification_paths[0])
        target.write_text("candidate\n", encoding="utf-8")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        result = replace(_repair_result(uuid4(), case, actual), final_candidate_sha256="f" * 64)

        with pytest.raises(ValueError, match="candidate"):
            capture_final_candidate(manager, handle, case, result)
    finally:
        manager.close()


def test_oracle_rejects_forged_snapshot_before_any_sandbox_creation(tmp_path: Path, _suite) -> None:
    suite = _suite
    case = suite.manifest.cases[0]
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    (source / "tests").mkdir()
    (source / "src" / "target.py").write_text("def transform(a, b): return a - b\n")
    (source / "tests" / "test_public.py").write_text("def test_public(): pass\n")
    manager_root = tmp_path / "manager"
    manager_root.mkdir()
    manager = WorkspaceManager(temp_root=manager_root)
    handle = manager.prepare(source)
    try:
        target = handle.staging_root / Path(case.allowed_modification_paths[0])
        candidate = b"def transform(a, b): return a + b\n"
        target.write_bytes(candidate)
        actual = hashlib.sha256(candidate).hexdigest()
        valid_snapshot = capture_final_candidate(
            manager, handle, case, _repair_result(uuid4(), case, actual)
        )
    finally:
        manager.close()
    forged = replace(valid_snapshot, candidate_sha256="f" * 64)
    private_artifacts = PrivateCaseArtifacts(
        case_id=case.id,
        oracle_refs=(
            OracleReference(role="task", path="task.py", sha256="a" * 64),
            OracleReference(role="regression", path="regression.py", sha256="b" * 64),
        ),
        reference_solution=ArtifactReference(path="reference.py", sha256="c" * 64),
        scripted_candidate=ArtifactReference(path="scripted.py", sha256="d" * 64),
    )

    with pytest.raises(ValueError, match="candidate digest"):
        asyncio.run(
            score_candidate_with_docker(
                snapshot=forged,
                case=case,
                private_artifacts=private_artifacts,
                private_root=tmp_path,
                benchmark_root=Path(suite.benchmark_root),
                image="local.invalid/test@sha256:" + "1" * 64,
                docker_context="rootless",
                run_id=uuid4(),
            )
        )

    injected_files = (*valid_snapshot.files, ("src/injected.py", b"pass\n"))
    injected_digest = hashlib.sha256()
    for path, content in injected_files:
        injected_digest.update(path.encode("utf-8") + b"\0")
        injected_digest.update(hashlib.sha256(content).digest())
    injected = replace(
        valid_snapshot,
        files=injected_files,
        snapshot_sha256=injected_digest.hexdigest(),
    )

    with pytest.raises(ValueError, match="finalized fixture workspace"):
        asyncio.run(
            score_candidate_with_docker(
                snapshot=injected,
                case=case,
                private_artifacts=private_artifacts,
                private_root=tmp_path,
                benchmark_root=Path(suite.benchmark_root),
                image="local.invalid/test@sha256:" + "1" * 64,
                docker_context="rootless",
                run_id=uuid4(),
            )
        )
