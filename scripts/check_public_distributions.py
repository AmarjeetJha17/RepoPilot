"""Reject held-out benchmark paths from public source and wheel distributions."""

from __future__ import annotations

import argparse
import json
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

_PRIVATE_MANIFEST_FIELDS = frozenset(
    {"oracle_refs", "reference_solution", "scripted_candidate", "oracle_sha256"}
)


def verify_public_distributions(distribution_root: Path, public_manifest: Path) -> None:
    """Fail closed if public manifests or built archives contain held-out paths."""
    try:
        manifest = json.loads(public_manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("public benchmark manifest is unavailable or invalid") from error
    cases = manifest.get("cases") if isinstance(manifest, dict) else None
    if not isinstance(cases, list) or any(
        not isinstance(case, dict) or _PRIVATE_MANIFEST_FIELDS.intersection(case) for case in cases
    ):
        raise ValueError("public benchmark manifest contains evaluator-private fields")

    archives = tuple(
        sorted((*distribution_root.glob("*.whl"), *distribution_root.glob("*.tar.gz")))
    )
    if not archives:
        raise ValueError("no built distributions were found")
    for archive in archives:
        names = _archive_members(archive)
        if any(_is_private_member(name) for name in names):
            raise ValueError("a public distribution contains held-out benchmark paths")


def _archive_members(archive: Path) -> tuple[str, ...]:
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as package:
            return tuple(package.namelist())
    with tarfile.open(archive, "r:gz") as package:
        return tuple(member.name for member in package.getmembers())


def _is_private_member(name: str) -> bool:
    parts = {part.casefold() for part in PurePosixPath(name).parts}
    return bool(
        {"private", "oracle_private"}.intersection(parts)
        or "oracle_refs.json" in parts
        or "private_oracles" in parts
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution_root", type=Path)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    try:
        verify_public_distributions(
            args.distribution_root,
            repository / "benchmarks" / "suites" / "python-maintenance-v1" / "manifest.json",
        )
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        print(f"distribution privacy check failed: {type(error).__name__}")
        return 1
    print("distribution privacy check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
