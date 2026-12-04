"""Bounded metadata discovery over an owned disposable workspace."""

import os
import re
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from repopilot.context import RepositoryIntelligence
from repopilot.sandbox.workspace import WorkspaceManager


class InspectionReport(BaseModel):
    status: Literal["inspected"] = "inspected"
    python_files: tuple[str, ...]
    test_files: tuple[str, ...]
    entries_scanned: int
    truncated: bool
    git_head: str | None


def _git_head(root: Path) -> str | None:
    metadata = root / ".git"
    if metadata.is_symlink() or not metadata.is_dir():
        return None
    try:
        result = subprocess.run(
            ["git", "--git-dir", str(metadata), "rev-parse", "--verify", "HEAD"],
            cwd="/",
            env={
                "PATH": os.defpath,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_OPTIONAL_LOCKS": "0",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = result.stdout.strip()
    return (
        value.decode("ascii")
        if result.returncode == 0 and re.fullmatch(rb"[a-f0-9]{40}|[a-f0-9]{64}", value)
        else None
    )


def inspect_repository(root: Path) -> InspectionReport:
    with WorkspaceManager() as manager:
        handle = manager.prepare(root)
        found = RepositoryIntelligence(manager, handle).discover_files(
            suffixes=(".py",), max_files=64
        )
        paths = tuple(
            f.path
            for f in found.files
            if len(f.path) <= 256
            and re.fullmatch(r"[a-zA-Z0-9_./-]+", f.path)
            and not {"private", "private_oracles", "oracle_private"}.intersection(
                f.path.lower().split("/")
            )
        )
        return InspectionReport(
            python_files=paths,
            test_files=tuple(
                p for p in paths if Path(p).name.startswith("test_") or p.endswith("_test.py")
            ),
            entries_scanned=found.entries_scanned,
            truncated=found.truncated or len(paths) != len(found.files),
            git_head=_git_head(handle.source_root),
        )
