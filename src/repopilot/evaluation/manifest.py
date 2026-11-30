"""Strict JSON manifest loading and benchmark-tree integrity validation."""

from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

from pydantic import ValidationError

from repopilot.evaluation.fixtures import rooted_file, tree_sha256, verify_artifact
from repopilot.evaluation.models import (
    BenchmarkManifest,
    LoadedBenchmarkSuite,
    PrivateArtifactsManifest,
    PrivateCaseArtifacts,
)

_MAX_MANIFEST_BYTES = 1_000_000


def load_manifest(
    manifest_path: Path,
    *,
    benchmark_root: Path,
    private_root: Path | None = None,
) -> LoadedBenchmarkSuite:
    """Load public tasks and, only when supplied externally, private evaluator data."""
    if not isinstance(manifest_path, Path):
        raise ValueError("manifest path must be a path")
    try:
        raw = rooted_file(manifest_path.parent, manifest_path.name, max_bytes=_MAX_MANIFEST_BYTES)
        raw_object = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError("invalid benchmark manifest JSON") from error
    if not isinstance(raw_object, dict) or raw_object.get("schema_version") != 1:
        raise ValueError("unsupported manifest schema version")
    try:
        manifest = BenchmarkManifest.model_validate_json(raw, strict=True)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors(include_input=False)
        )
        raise ValueError(f"invalid benchmark manifest: {details}") from None

    for case in manifest.cases:
        fixture = _rooted_directory(benchmark_root, case.fixture_ref)
        if tree_sha256(fixture) != case.fixture_sha256:
            raise ValueError("fixture digest mismatch")
        for path in case.allowed_modification_paths:
            rooted_file(fixture, path)
        for path in case.public_verification_targets:
            rooted_file(fixture, path)
    private_cases: tuple[PrivateCaseArtifacts, ...] = ()
    private_root_string = None
    if private_root is not None:
        try:
            private_root_info = private_root.lstat()
        except OSError as error:
            raise ValueError("private evaluator root is unavailable") from error
        if private_root.is_symlink() or not stat.S_ISDIR(private_root_info.st_mode):
            raise ValueError("private evaluator root must be a real directory")
        canonical_private_root = private_root.resolve(strict=True)
        repository_root = _repository_root(manifest_path)
        if canonical_private_root.is_relative_to(repository_root):
            raise ValueError("private evaluator data must be outside the repository")
        private_manifest = _load_private_manifest(canonical_private_root / "manifest.json")
        if (
            private_manifest.suite_id != manifest.suite_id
            or private_manifest.suite_version != manifest.suite_version
            or {item.case_id for item in private_manifest.cases}
            != {case.id for case in manifest.cases}
        ):
            raise ValueError("private evaluator manifest does not match the public suite")
        for private_case in private_manifest.cases:
            for reference in private_case.oracle_refs:
                verify_artifact(canonical_private_root, reference.path, reference.sha256)
            verify_artifact(
                canonical_private_root,
                private_case.reference_solution.path,
                private_case.reference_solution.sha256,
            )
            verify_artifact(
                canonical_private_root,
                private_case.scripted_candidate.path,
                private_case.scripted_candidate.sha256,
            )
        private_cases = private_manifest.cases
        private_root_string = str(canonical_private_root)
    return LoadedBenchmarkSuite(
        manifest,
        hashlib.sha256(raw).hexdigest(),
        str(benchmark_root.resolve(strict=True)),
        private_root_string,
        private_cases,
    )


def _load_private_manifest(path: Path) -> PrivateArtifactsManifest:
    try:
        raw = rooted_file(path.parent, path.name, max_bytes=_MAX_MANIFEST_BYTES)
        manifest = PrivateArtifactsManifest.model_validate_json(raw, strict=True)
    except (OSError, UnicodeError, ValueError, ValidationError) as error:
        raise ValueError("invalid private evaluator manifest") from error
    return manifest


def _repository_root(manifest_path: Path) -> Path:
    resolved = manifest_path.resolve(strict=True)
    for parent in resolved.parents:
        if (parent / ".git").exists():
            return parent.resolve(strict=True)
    return resolved.parent


def _rooted_directory(root: Path, relative_path: str) -> Path:
    """Resolve a real non-symlink directory below the configured benchmark root."""
    root_info = root.lstat()
    if root.is_symlink() or not stat.S_ISDIR(root_info.st_mode):
        raise ValueError("benchmark root must be a real directory")
    canonical_root = root.resolve(strict=True)
    current = canonical_root
    for part in relative_path.split("/"):
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink is not allowed in fixture path")
    if not current.is_dir() or not current.resolve(strict=True).is_relative_to(canonical_root):
        raise ValueError("fixture reference is outside benchmark root")
    return current
