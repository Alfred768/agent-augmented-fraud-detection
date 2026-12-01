from __future__ import annotations

import hashlib
from pathlib import Path


def git_blob_sha1(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the Git blob object ID for a local file.

    Git hashes ``b"blob <size>\\0" + content`` rather than the file content alone.
    This lets a downloaded file be checked against the blob recorded in a pinned
    Git commit before a potentially unsafe format such as pickle is opened.
    """

    source = Path(path)
    size = source.stat().st_size
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size}\0".encode())
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_git_blob(
    path: str | Path,
    *,
    expected_sha1: str,
    expected_bytes: int,
) -> None:
    """Fail closed when a file differs from its pinned Git tree record."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    observed_bytes = source.stat().st_size
    if observed_bytes != int(expected_bytes):
        raise ValueError(
            f"Size mismatch for {source}: expected {expected_bytes}, got {observed_bytes}"
        )
    observed_sha1 = git_blob_sha1(source)
    if observed_sha1 != expected_sha1:
        raise ValueError(
            f"Git blob mismatch for {source}: expected {expected_sha1}, got {observed_sha1}"
        )
