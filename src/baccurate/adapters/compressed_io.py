"""Streaming access to uncompressed and gzip-compressed files."""

import gzip
import io
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO


def open_text(path: str | Path, *, newline: str | None = None) -> IO[str]:
    """Open plain text or a gzip-compressed text file based on its suffix."""
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline=newline)
    return path.open(encoding="utf-8", newline=newline)


def open_binary(path: str | Path) -> IO[bytes]:
    """Open a plain or gzip-compressed binary file based on its suffix."""
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.GzipFile(filename=path, mode="rb")
    return path.open("rb")


@contextmanager
def open_deterministic_gzip_text(path: str | Path) -> Iterator[io.TextIOWrapper]:
    with (
        Path(path).open("wb") as raw_stream,
        gzip.GzipFile(fileobj=raw_stream, mode="wb", filename="", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text_stream,
    ):
        yield text_stream
