"""Streaming access to selected columns of tab-separated files."""

from collections.abc import Iterator
from pathlib import Path

from baccurate.adapters.compressed_io import open_text


def iter_tsv_rows(path: Path, columns: tuple[str, ...]) -> Iterator[tuple[str, list[str]]]:
    """Yield ("path:line", values) for the requested columns of each row below the header.

    Skip "##" lines above the header, and ignore a leading "#" on the header.
    """
    with open_text(path, newline="\n") as stream:
        header: list[str] | None = None
        for line_num, line in enumerate(stream, start=1):
            location = f"{path}:{line_num}"
            fields = line.rstrip("\r\n").split("\t")
            if header is None:
                if line.startswith("##"):
                    continue
                header = [fields[0].lstrip("# "), *fields[1:]]
                missing_columns = [column for column in columns if column not in header]
                if missing_columns:
                    raise ValueError(f"{location}: missing required columns {missing_columns}")
                indexes = [header.index(column) for column in columns]
                continue
            if len(fields) != len(header):
                raise ValueError(f"{location}: expected {len(header)} columns, got {len(fields)}")
            yield location, [fields[index] for index in indexes]
        if header is None:
            raise ValueError(f"{path}:1: missing header row")
