"""Bounded, no-symlink reads and content digests for benchmark inputs."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

_MAX_FILE_BYTES = 1_000_000
_MAX_TREE_BYTES = 64_000_000
_MAX_TREE_FILES = 5_000


def rooted_file(root: Path, relative_path: str, *, max_bytes: int = _MAX_FILE_BYTES) -> bytes:
    """Read one normalized regular file below a trusted root, rejecting links and escapes."""
    if not isinstance(root, Path) or not isinstance(relative_path, str) or max_bytes < 1:
        raise ValueError("invalid rooted file request")
    parts = relative_path.split("/")
    if (
        not relative_path
        or relative_path.startswith(("/", "\\"))
        or "\\" in relative_path
        or ":" in relative_path
        or "\x00" in relative_path
        or any(part in {"", ".", ".."} for part in parts)
    ):
        raise ValueError("path must be normalized and relative")
    root_info = root.lstat()
    if stat.S_ISLNK(root_info.st_mode) or not stat.S_ISDIR(root_info.st_mode):
        raise ValueError("root must be a real directory")
    canonical_root = root.resolve(strict=True)
    current = canonical_root
    for part in parts:
        current = current / part
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise ValueError("symlink is not allowed")
    if not stat.S_ISREG(info.st_mode) or not current.resolve(strict=True).is_relative_to(
        canonical_root
    ):
        raise ValueError("path does not identify a regular file below root")
    descriptor = os.open(current, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or opened.st_size > max_bytes:
            raise ValueError("file type or size is outside trusted bounds")
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining:
            chunk = os.read(descriptor, min(65_536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        content = b"".join(chunks)
        if len(content) > max_bytes:
            raise ValueError("file exceeds trusted size limit")
        return content
    finally:
        os.close(descriptor)


def tree_sha256(root: Path) -> str:
    """Hash a sorted tree by normalized path and bytes, rejecting links and special files."""
    digest = hashlib.sha256()
    for relative, content in tree_files(root):
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def tree_files(root: Path) -> tuple[tuple[str, bytes], ...]:
    """Read a bounded immutable-content view of a no-symlink directory tree."""
    root_info = root.lstat()
    if stat.S_ISLNK(root_info.st_mode) or not stat.S_ISDIR(root_info.st_mode):
        raise ValueError("fixture root must be a real directory")
    file_count = 0
    total = 0
    pending = [root]
    files: list[Path] = []
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    raise ValueError("symlink is not allowed in fixture")
                if stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                elif stat.S_ISREG(info.st_mode):
                    file_count += 1
                    total += info.st_size
                    if file_count > _MAX_TREE_FILES or total > _MAX_TREE_BYTES:
                        raise ValueError("fixture exceeds trusted tree limits")
                    files.append(path)
                else:
                    raise ValueError("special file is not allowed in fixture")
    contents = []
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        content = rooted_file(root, relative)
        contents.append((relative, content))
    return tuple(contents)


def verify_artifact(root: Path, relative_path: str, expected_sha256: str) -> bytes:
    """Read a bounded private artifact and require its declared content digest."""
    content = rooted_file(root, relative_path)
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected_sha256:
        raise ValueError("artifact digest mismatch")
    return content
