"""Checksum and cache behavior."""

import hashlib
import io
from contextlib import nullcontext
from pathlib import Path

import pytest

from evallens.data.fetch import DataIntegrityError, MissingDataError, cached_path, fetch, require
from evallens.data.registry import DATASETS, RemoteFile


def _register(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        DATASETS,
        "tiny",
        RemoteFile("test/repo", "revision", "tiny.bin", hashlib.sha256(b"hello").hexdigest()),
    )


def test_fetch_caches_verified_bytes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _register(monkeypatch)
    path = fetch("tiny", tmp_path, opener=lambda _url: nullcontext(io.BytesIO(b"hello")))
    assert path == cached_path("tiny", tmp_path)
    assert path.read_bytes() == b"hello"

    def fail_opener(_url: str) -> nullcontext[io.BytesIO]:
        raise AssertionError("cached file should avoid network")

    assert fetch("tiny", tmp_path, opener=fail_opener) == path


def test_fetch_rejects_bad_checksum(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _register(monkeypatch)
    path = cached_path("tiny", tmp_path)
    with pytest.raises(DataIntegrityError) as error:
        fetch("tiny", tmp_path, opener=lambda _url: nullcontext(io.BytesIO(b"wrong")))
    assert "tiny" in str(error.value)
    assert DATASETS["tiny"].sha256 in str(error.value)
    assert hashlib.sha256(b"wrong").hexdigest() in str(error.value)
    assert not path.exists()
    assert not path.with_name(f"{path.name}.part").exists()


def test_fetch_removes_partial_file_on_read_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _register(monkeypatch)

    class BrokenStream(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            if self.tell():
                raise OSError("read failed")
            return super().read(1)

    path = cached_path("tiny", tmp_path)
    with pytest.raises(OSError, match="read failed"):
        fetch("tiny", tmp_path, opener=lambda _url: nullcontext(BrokenStream(b"hello")))
    assert not path.with_name(f"{path.name}.part").exists()


def test_require_reports_missing_cache(tmp_path: Path) -> None:
    with pytest.raises(MissingDataError, match="evallens fetch"):
        require("mtbench_gpt4", tmp_path)


def test_require_rejects_a_cached_file_that_changed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _register(monkeypatch)
    path = cached_path("tiny", tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"tampered")
    with pytest.raises(DataIntegrityError, match="checksum mismatch"):
        require("tiny", tmp_path)
    path.write_bytes(b"hello")
    assert require("tiny", tmp_path) == path


def test_unknown_name_lists_valid_names(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="mtbench_gpt4"):
        fetch("unknown", tmp_path)
