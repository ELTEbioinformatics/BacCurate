from __future__ import annotations

import gzip
from collections.abc import Callable
from pathlib import Path

import pytest

from baccurate.snapshots import PreparationPaths


@pytest.fixture
def root_args() -> Callable[[PreparationPaths], list[str]]:
    def build(paths: PreparationPaths) -> list[str]:
        return [
            "--raw-dir",
            str(paths.raw_dir),
            "--manifests-dir",
            str(paths.manifests_dir),
            "--taxonomy-dir",
            str(paths.taxonomy_dir),
            "--taxa-yaml",
            str(paths.taxa_yaml),
        ]

    return build


@pytest.fixture
def write_tsv() -> Callable[[Path, list[list[str]]], Path]:
    def write(path: Path, rows: list[list[str]]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = "".join("\t".join(row) + "\n" for row in rows).encode("utf-8")
        path.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)
        return path

    return write


@pytest.fixture
def write_dmp() -> Callable[[Path, list[tuple[int, int]]], Path]:
    def write(path: Path, pairs: list[tuple[int, int]]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(f"{a}\t|\t{b}\t|\tspecies\t|\n" for a, b in pairs), encoding="utf-8"
        )
        return path

    return write


@pytest.fixture
def write_biosample_dump() -> Callable[[Path, list[tuple[str, str, str]]], Path]:
    def write(path: Path, records: list[tuple[str, str, str]]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        body = "".join(
            f'<BioSample accession="{accession}"><Description>'
            f'<Organism taxonomy_id="{taxid}" taxonomy_name="{name}"/>'
            "</Description></BioSample>\n"
            for accession, taxid, name in records
        )
        xml = f'<?xml version="1.0" encoding="UTF-8"?>\n<BioSampleSet>\n{body}</BioSampleSet>\n'
        data = xml.encode("utf-8")
        path.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)
        return path

    return write
