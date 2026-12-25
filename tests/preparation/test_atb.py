from __future__ import annotations

import gzip
import os
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from baccurate.preparation import atb
from baccurate.preparation.cli import main
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest
from baccurate.snapshots import SNAPSHOTS
from baccurate.taxon_registry.registry import TaxonRegistry
from baccurate.taxon_registry.species_label_matching import NA

_SPECIES_CALLS_HEADER = ["sample_accession", "scientific_name", "sylph_species", "HQ"]
_SPECIES_CALL = ["SAMN1", "Escherichia coli", "Escherichia coli", "T"]
_ATB_METADATA_HEADER = list(atb.ATB_METADATA_COLUMNS)


@pytest.fixture
def write_species_calls(
    write_tsv: Callable[[Path, list[list[str]]], Path],
) -> Callable[[Path, list[list[str]]], Path]:
    return lambda path, rows: write_tsv(path, [_SPECIES_CALLS_HEADER, *rows])


def _build(input_path: Path, output_path: Path, manifest_path: Path) -> None:
    atb.build(
        input_path=input_path,
        output_path=output_path,
        manifest_path=manifest_path,
        retrieved_on=date(2026, 1, 2),
    )


def _prepare_atb(input_path: Path, output_path: Path, manifest_path: Path) -> int:
    return main(
        [
            "atb",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--manifest-path",
            str(manifest_path),
        ]
    )


def test_build_normalizes_every_species_call_and_records_the_snapshot(
    tmp_path: Path, write_species_calls: Callable[[Path, list[list[str]]], Path]
) -> None:
    input_path = write_species_calls(
        tmp_path / "species_calls.tsv.gz",
        [
            ["SAMN2", "Escherichia coli", "Escherichia coli", "T"],
            [" SAMD1 ", "Klebsiella pneumoniae", "unknown", "F"],
            ["SAMEA3", "Enterococcus faecium", "Enterococcus_B faecium", "F"],
            ["SAMEA4", "Candidatus Foo", 'Candidatus "Foo" bar', "T"],
        ],
    )

    _build(input_path, tmp_path / "atb.tsv.gz", tmp_path / "atb.yaml")

    assert gzip.decompress((tmp_path / "atb.tsv.gz").read_bytes()).decode("utf-8") == (
        "accession\tatb_species\tatb_hq\n"
        "SAMD1\tNA\tfalse\n"
        "SAMEA3\tEnterococcus_B faecium\tfalse\n"
        'SAMEA4\tCandidatus "Foo" bar\ttrue\n'
        "SAMN2\tEscherichia coli\ttrue\n"
    )
    assert SnapshotManifest.load(tmp_path / "atb.yaml") == SnapshotManifest(
        snapshot_id=atb.DEFAULT_SNAPSHOT_ID,
        provider="AllTheBacteria",
        url=SNAPSHOTS["atb"].url,
        retrieved_on=date(2026, 1, 2),
        snapshot_as_of=None,
        file=SnapshotFile(name="species_calls.tsv.gz", sha256=sha256_file(input_path)),
    )


def test_build_output_is_byte_identical_across_runs(
    tmp_path: Path, write_species_calls: Callable[[Path, list[list[str]]], Path]
) -> None:
    input_path = write_species_calls(tmp_path / "species_calls.tsv.gz", [_SPECIES_CALL])

    _build(input_path, tmp_path / "first.tsv.gz", tmp_path / "first.yaml")
    _build(input_path, tmp_path / "second.tsv.gz", tmp_path / "second.yaml")

    first = (tmp_path / "first.tsv.gz").read_bytes()
    assert first == (tmp_path / "second.tsv.gz").read_bytes()
    assert (tmp_path / "first.yaml").read_bytes() == (tmp_path / "second.yaml").read_bytes()
    with gzip.open(tmp_path / "first.tsv.gz") as stream:
        stream.read()
        assert stream.mtime == 0


def _assert_rejected(
    tmp_path: Path,
    write_tsv: Callable[[Path, list[list[str]]], Path],
    header: list[str],
    rows: list[list[str]],
    match: str,
) -> None:
    input_path = write_tsv(tmp_path / "species_calls.tsv.gz", [header, *rows])

    with pytest.raises(ValueError, match=match):
        _build(input_path, tmp_path / "atb.tsv.gz", tmp_path / "atb.yaml")

    assert [path.name for path in tmp_path.iterdir()] == ["species_calls.tsv.gz"]


def test_build_rejects_a_snapshot_without_a_required_column(
    tmp_path: Path, write_tsv: Callable[[Path, list[list[str]]], Path]
) -> None:
    for column in atb.SPECIES_CALLS_COLUMNS:
        kept = [index for index, name in enumerate(_SPECIES_CALLS_HEADER) if name != column]
        _assert_rejected(
            tmp_path,
            write_tsv,
            [_SPECIES_CALLS_HEADER[index] for index in kept],
            [[_SPECIES_CALL[index] for index in kept]],
            rf":1: missing required columns \['{column}'\]",
        )


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        pytest.param([[" ", "Escherichia coli", "Escherichia coli", "T"]], ":2: blank", id="blank"),
        pytest.param(
            [
                ["SAMN1", "Escherichia coli", "Escherichia coli", "T"],
                [" SAMN1", "Escherichia coli", "Escherichia coli", "F"],
            ],
            ":3: duplicate sample_accession SAMN1",
            id="duplicate",
        ),
        pytest.param(
            [["SAMN1", "Escherichia coli", "   ", "T"]],
            "empty sylph_species",
            id="whitespace-species",
        ),
        pytest.param([["SAMN1", "Escherichia coli", "unknown", "Y"]], "HQ must be", id="hq"),
        pytest.param(
            [["SAMN1", "Escherichia coli"]],
            ":2: expected 4 columns, got 2",
            id="missing-columns",
        ),
    ],
)
def test_build_rejects_invalid_species_calls_without_writing(
    tmp_path: Path,
    write_tsv: Callable[[Path, list[list[str]]], Path],
    rows: list[list[str]],
    match: str,
) -> None:
    _assert_rejected(tmp_path, write_tsv, _SPECIES_CALLS_HEADER, rows, match)


def test_build_rejects_non_gzip_output_path(
    tmp_path: Path, write_species_calls: Callable[[Path, list[list[str]]], Path]
) -> None:
    input_path = write_species_calls(tmp_path / "species_calls.tsv.gz", [_SPECIES_CALL])

    with pytest.raises(ValueError, match=r"must end with \.gz"):
        _build(input_path, tmp_path / "atb.tsv", tmp_path / "atb.yaml")

    assert [path.name for path in tmp_path.iterdir()] == ["species_calls.tsv.gz"]


def test_build_keeps_existing_outputs_and_cleans_up_temp_files_on_manifest_error(
    tmp_path: Path,
    write_species_calls: Callable[[Path, list[list[str]]], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_path = tmp_path / "atb.tsv.gz"
    manifest_path = tmp_path / "atb.yaml"
    first_input = write_species_calls(tmp_path / "first.tsv.gz", [_SPECIES_CALL])
    _build(first_input, output_path, manifest_path)
    original_output = output_path.read_bytes()
    original_manifest = manifest_path.read_bytes()

    second_input = write_species_calls(
        tmp_path / "second.tsv.gz",
        [["SAMN2", "Klebsiella pneumoniae", "Klebsiella pneumoniae", "F"]],
    )

    def fail_write(self: SnapshotManifest, path: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(SnapshotManifest, "write", fail_write)

    with pytest.raises(OSError, match="disk full"):
        _build(second_input, output_path, manifest_path)

    assert output_path.read_bytes() == original_output
    assert manifest_path.read_bytes() == original_manifest
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "atb.tsv.gz",
        "atb.yaml",
        "first.tsv.gz",
        "second.tsv.gz",
    ]


def test_prepare_atb_dates_the_snapshot_by_the_input_modification_time(
    tmp_path: Path, write_species_calls: Callable[[Path, list[list[str]]], Path]
) -> None:
    input_path = write_species_calls(tmp_path / "species_calls.tsv.gz", [_SPECIES_CALL])
    modified = datetime(2025, 5, 31, 23, 30, tzinfo=UTC).timestamp()
    os.utime(input_path, (modified, modified))

    exit_code = _prepare_atb(input_path, tmp_path / "out" / "atb.tsv.gz", tmp_path / "atb.yaml")

    assert exit_code == 0
    assert SnapshotManifest.load(tmp_path / "atb.yaml").retrieved_on == date(2025, 5, 31)


def test_prepare_atb_logs_and_returns_nonzero_on_truncated_gzip(
    tmp_path: Path, write_species_calls: Callable[[Path, list[list[str]]], Path]
) -> None:
    input_path = write_species_calls(tmp_path / "species_calls.tsv.gz", [_SPECIES_CALL])
    input_path.write_bytes(input_path.read_bytes()[:-10])
    output_path = tmp_path / "out" / "atb.tsv.gz"
    manifest_path = tmp_path / "atb.yaml"

    exit_code = _prepare_atb(input_path, output_path, manifest_path)

    assert exit_code == 1
    assert not output_path.exists()
    assert not manifest_path.exists()
    log_text = (output_path.parent / "prepare_atb.log").read_text(encoding="utf-8")
    assert "Compressed file ended" in log_text


def test_load_atb_index_data_keeps_metadata_for_registered_and_extra_accessions(
    tmp_path: Path,
    write_tsv: Callable[[Path, list[list[str]]], Path],
    fixture_taxon_registry: TaxonRegistry,
) -> None:
    atb_path = write_tsv(
        tmp_path / "atb.tsv.gz",
        [
            _ATB_METADATA_HEADER,
            ["SAMN_REG_ONLY", "Acinetobacter baumannii", "true"],
            ["SAMN_REG_BOTH", "Escherichia coli", "false"],
            ["SAMN_EXTRA_OUT", "Salmonella enterica", "true"],
            ["SAMN_EXTRA_UNKNOWN", NA, "true"],
            ["SAMN_EXCLUDED", 'Candidatus "Foo" bar', "true"],
        ],
    )
    extra = {"SAMN_REG_BOTH", "SAMN_EXTRA_OUT", "SAMN_EXTRA_UNKNOWN", "SAMN_NOT_IN_ATB"}

    registered, atb_by_acc = atb.load_atb_index_data(atb_path, fixture_taxon_registry, extra)

    assert registered == {"SAMN_REG_ONLY", "SAMN_REG_BOTH"}
    assert atb_by_acc == {
        "SAMN_REG_ONLY": atb.AtbEntry("Acinetobacter baumannii", "true"),
        "SAMN_REG_BOTH": atb.AtbEntry("Escherichia coli", "false"),
        "SAMN_EXTRA_OUT": atb.AtbEntry("Salmonella enterica", "true"),
        "SAMN_EXTRA_UNKNOWN": atb.AtbEntry(NA, "true"),
    }


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        pytest.param(
            [
                ["SAMN1", "Escherichia coli", "true"],
                [" SAMN1 ", "Klebsiella pneumoniae", "false"],
            ],
            ":3: duplicate accession SAMN1",
            id="duplicate",
        ),
        pytest.param([["SAMN1", "   ", "true"]], "empty atb_species", id="blank-species"),
        pytest.param([["SAMN1", "Escherichia coli", "T"]], "atb_hq must be", id="hq"),
    ],
)
def test_atb_metadata_rejects_invalid_rows(
    tmp_path: Path,
    write_tsv: Callable[[Path, list[list[str]]], Path],
    fixture_taxon_registry: TaxonRegistry,
    rows: list[list[str]],
    match: str,
) -> None:
    path = write_tsv(tmp_path / "invalid.tsv", [_ATB_METADATA_HEADER, *rows])

    with pytest.raises(ValueError, match=match):
        atb.load_atb_index_data(path, fixture_taxon_registry, set())
