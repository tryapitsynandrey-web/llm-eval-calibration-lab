"""Download and verify pinned dataset files."""

import hashlib
import os
import urllib.request
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol

from evallens.data.registry import DATASETS, RemoteFile


class DataIntegrityError(RuntimeError):
    """Downloaded data did not match its pinned checksum."""


class MissingDataError(FileNotFoundError):
    """A required dataset has not been cached."""

    def __init__(self, name: str, path: Path) -> None:
        super().__init__(f"dataset '{name}' is not cached at {path}; run `evallens fetch` first")


class Readable(Protocol):
    def read(self, size: int = -1) -> bytes: ...


type Opener = Callable[[str], AbstractContextManager[Readable]]

_CHUNK_SIZE = 1024 * 1024


def _remote(name: str) -> RemoteFile:
    try:
        return DATASETS[name]
    except KeyError:
        raise KeyError(f"unknown dataset '{name}'; valid names: {', '.join(DATASETS)}") from None


def cached_path(name: str, cache_dir: Path) -> Path:
    return cache_dir / name / _remote(name).filename


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, cache_dir: Path, opener: Opener = urllib.request.urlopen) -> Path:
    remote = _remote(name)
    path = cached_path(name, cache_dir)
    if path.is_file() and _sha256(path) == remote.sha256:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part")
    try:
        digest = hashlib.sha256()
        with opener(remote.url) as source, part.open("wb") as target:
            while chunk := source.read(_CHUNK_SIZE):
                target.write(chunk)
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != remote.sha256:
            raise DataIntegrityError(
                f"dataset '{name}' checksum mismatch: expected {remote.sha256}, got {actual}"
            )
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return path


def require(name: str, cache_dir: Path) -> Path:
    path = cached_path(name, cache_dir)
    if not path.is_file():
        raise MissingDataError(name, path)
    expected = _remote(name).sha256
    if (actual := _sha256(path)) != expected:
        raise DataIntegrityError(
            f"cached dataset '{name}' checksum mismatch: expected {expected}, got {actual}; "
            "delete it and run `evallens fetch`"
        )
    return path
