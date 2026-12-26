from __future__ import annotations

import gzip
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from baccurate.preparation.cli import main
from baccurate.preparation.sequence_accessions import RUN_EXPERIMENT_COLUMNS
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotManifest
from baccurate.snapshots import SNAPSHOTS, PreparationPaths


def _experiment(accession: str, strategy: str, source: str, platform: str) -> str:
    return (
        f'<EXPERIMENT accession="{accession}"><DESIGN><LIBRARY_DESCRIPTOR>'
        f"<LIBRARY_STRATEGY>{strategy}</LIBRARY_STRATEGY>"
        f"<LIBRARY_SOURCE>{source}</LIBRARY_SOURCE>"
        f"</LIBRARY_DESCRIPTOR></DESIGN><PLATFORM>{platform}</PLATFORM></EXPERIMENT>"
    )


_ILLUMINA = "<ILLUMINA><INSTRUMENT_MODEL>Illumina MiSeq</INSTRUMENT_MODEL></ILLUMINA>"
_SUBMISSIONS = [
    (
        "SRA1",
        _experiment("SRX1", "WGS", "GENOMIC", _ILLUMINA)
        + _experiment("SRX9", "Hi-C", "OTHER", "<CAPILLARY/>"),
    ),
    ("ERA1", _experiment("ERX1", "RNA-Seq", "TRANSCRIPTOMIC", "<OXFORD_NANOPORE/>")),
    ("DRA1", _experiment("DRX1", "", " METAGENOMIC ", "") + '<EXPERIMENT accession="DRX2"/>'),
    ("SRA2", _experiment("SRX1", "AMPLICON", "GENOMIC", _ILLUMINA)),
    ("ERA2", _experiment("ERX1", "RNA-Seq", "TRANSCRIPTOMIC", "<OXFORD_NANOPORE/>")),
]
_RUN_EXPERIMENTS = [
    ["SRR2", "SRX1"],
    ["SRR1", "SRX1"],
    ["ERR1", "ERX1"],
    ["ERR2", "ERX404"],
    ["DRR1", "DRX1"],
    ["DRR2", "DRX2"],
]


@pytest.fixture
def paths(
    tmp_path: Path,
    write_tsv: Callable[[Path, list[list[str]]], Path],
    write_sra_metadata_archive: Callable[[Path, list[tuple[str, str]]], Path],
) -> PreparationPaths:
    paths = PreparationPaths(raw_dir=tmp_path / "raw", manifests_dir=tmp_path / "manifests")
    write_sra_metadata_archive(paths.snapshot_path("sra_metadata"), _SUBMISSIONS)
    write_tsv(paths.sra_run_experiments, [list(RUN_EXPERIMENT_COLUMNS), *_RUN_EXPERIMENTS])
    return paths


@pytest.fixture
def run_sra_libraries(
    paths: PreparationPaths, root_args: Callable[[PreparationPaths], list[str]]
) -> Callable[[], int]:
    return lambda: main(["sra-libraries", *root_args(paths), "--retrieved-on", "2026-12-22"])


def _log_text(paths: PreparationPaths) -> str:
    return (paths.raw_dir / "prepare_sra-libraries.log").read_text(encoding="utf-8")


def test_sra_libraries_writes_one_row_per_run_sorted_by_run(
    paths: PreparationPaths, run_sra_libraries: Callable[[], int]
) -> None:
    assert run_sra_libraries() == 0

    output = paths.sra_libraries.read_bytes()
    assert gzip.decompress(output).decode("utf-8").splitlines() == [
        "sra_run_accession\tlibrary_strategy\tlibrary_source\tplatform",
        "DRR1\tunknown\tMETAGENOMIC\tunknown",
        "DRR2\tunknown\tunknown\tunknown",
        "ERR1\tRNA-Seq\tTRANSCRIPTOMIC\tOXFORD_NANOPORE",
        "ERR2\tunknown\tunknown\tunknown",
        "SRR1\tWGS\tGENOMIC\tILLUMINA",
        "SRR2\tWGS\tGENOMIC\tILLUMINA",
    ]

    assert run_sra_libraries() == 0
    assert paths.sra_libraries.read_bytes() == output


def test_sra_libraries_logs_run_unknown_and_value_counts(
    paths: PreparationPaths, run_sra_libraries: Callable[[], int]
) -> None:
    assert run_sra_libraries() == 0

    log_text = _log_text(paths)
    assert "runs: 6" in log_text
    assert "in scope: 5 | found: 4 | repeated with different values: 1" in log_text
    assert "unknown library_strategy: 3 | library_source: 2 | platform: 3" in log_text
    assert "library_strategy counts: unknown: 3 | WGS: 2 | RNA-Seq: 1" in log_text
    assert "platform counts: unknown: 3 | ILLUMINA: 2 | OXFORD_NANOPORE: 1" in log_text


def test_sra_libraries_writes_the_archive_manifest(
    paths: PreparationPaths, run_sra_libraries: Callable[[], int]
) -> None:
    assert run_sra_libraries() == 0

    archive = paths.snapshot_path("sra_metadata")
    manifest = SnapshotManifest.load(paths.manifest_path("sra_metadata"))
    assert manifest.url == SNAPSHOTS["sra_metadata"].url
    assert manifest.retrieved_on == date(2026, 12, 22)
    assert manifest.snapshot_as_of == date(2026, 8, 14)
    assert manifest.file.name == archive.name
    assert manifest.file.sha256 == sha256_file(archive)


@pytest.mark.parametrize("damage", ["missing", "truncated", "corrupt tar header", "malformed XML"])
def test_sra_libraries_fails_without_outputs_on_an_unusable_archive(
    paths: PreparationPaths,
    run_sra_libraries: Callable[[], int],
    write_sra_metadata_archive: Callable[[Path, list[tuple[str, str]]], Path],
    damage: str,
) -> None:
    archive = paths.snapshot_path("sra_metadata")
    if damage == "missing":
        archive.unlink()
    elif damage == "truncated":
        archive.write_bytes(archive.read_bytes()[:-20])
    elif damage == "corrupt tar header":
        content = gzip.decompress(archive.read_bytes())
        archive.write_bytes(gzip.compress(content.replace(b"ERA1/ERA1.exp", b"ERA1/ERA1.EXP")))
    else:
        write_sra_metadata_archive(archive, [("SRA1", "<EXPERIMENT>")])

    assert run_sra_libraries() == 1

    expected = {"missing": "missing prerequisites", "malformed XML": "SRA1/SRA1.experiment.xml"}
    assert expected.get(damage, "step failed") in _log_text(paths)
    assert not paths.sra_libraries.exists()
    assert not paths.manifest_path("sra_metadata").exists()
