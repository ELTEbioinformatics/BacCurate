from __future__ import annotations

import gzip
import importlib.util
import os
from datetime import UTC, date, datetime
from pathlib import Path
from types import ModuleType

import pytest

from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest

SCRIPT = Path(__file__).parents[1] / "scripts" / "build_atb_metadata.py"
_HEADER = ["sample_accession", "scientific_name", "sylph_species", "HQ"]


@pytest.fixture(scope="module")
def build_atb_metadata() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_atb_metadata", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_species_calls(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    text = "".join("\t".join(row) + "\n" for row in [header, *rows])
    path.write_bytes(gzip.compress(text.encode("utf-8")))
    return path


def _build(module: ModuleType, input_path: Path, output_path: Path, manifest_path: Path) -> None:
    module.build(
        input_path=input_path,
        output_path=output_path,
        manifest_path=manifest_path,
        retrieved_on=date(2026, 1, 2),
    )


def test_build_normalizes_every_species_call_and_records_the_snapshot(
    build_atb_metadata: ModuleType,
    tmp_path: Path,
) -> None:
    input_path = _write_species_calls(
        tmp_path / "species_calls.tsv.gz",
        _HEADER,
        [
            ["SAMN2", "Escherichia coli", "Escherichia coli", "T"],
            [" SAMD1 ", "Klebsiella pneumoniae", "unknown", "F"],
            ["SAMEA3", "Enterococcus faecium", "Enterococcus_B faecium", "F"],
            ["SAMEA4", "Candidatus Foo", 'Candidatus "Foo" bar', "T"],
        ],
    )

    _build(build_atb_metadata, input_path, tmp_path / "atb.tsv.gz", tmp_path / "atb.yaml")

    assert gzip.decompress((tmp_path / "atb.tsv.gz").read_bytes()).decode("utf-8") == (
        "accession\tatb_species\tatb_hq\n"
        "SAMD1\tNA\tfalse\n"
        "SAMEA3\tEnterococcus_B faecium\tfalse\n"
        'SAMEA4\tCandidatus "Foo" bar\ttrue\n'
        "SAMN2\tEscherichia coli\ttrue\n"
    )
    assert SnapshotManifest.load(tmp_path / "atb.yaml") == SnapshotManifest(
        snapshot_id=build_atb_metadata.DEFAULT_SNAPSHOT_ID,
        provider="AllTheBacteria",
        url=build_atb_metadata.DEFAULT_URL,
        retrieved_on=date(2026, 1, 2),
        snapshot_as_of=None,
        file=SnapshotFile(name="species_calls.tsv.gz", sha256=sha256_file(input_path)),
    )


def test_build_output_is_byte_identical_across_runs(
    build_atb_metadata: ModuleType,
    tmp_path: Path,
) -> None:
    input_path = _write_species_calls(
        tmp_path / "species_calls.tsv.gz",
        _HEADER,
        [["SAMN1", "Escherichia coli", "Escherichia coli", "T"]],
    )

    _build(build_atb_metadata, input_path, tmp_path / "first.tsv.gz", tmp_path / "first.yaml")
    _build(build_atb_metadata, input_path, tmp_path / "second.tsv.gz", tmp_path / "second.yaml")

    first = (tmp_path / "first.tsv.gz").read_bytes()
    assert first == (tmp_path / "second.tsv.gz").read_bytes()
    assert (tmp_path / "first.yaml").read_bytes() == (tmp_path / "second.yaml").read_bytes()
    with gzip.open(tmp_path / "first.tsv.gz") as stream:
        stream.read()
        assert stream.mtime == 0


def _assert_rejected(
    module: ModuleType, tmp_path: Path, header: list[str], rows: list[list[str]], match: str
) -> None:
    input_path = _write_species_calls(tmp_path / "species_calls.tsv.gz", header, rows)

    with pytest.raises(ValueError, match=match):
        _build(module, input_path, tmp_path / "atb.tsv.gz", tmp_path / "atb.yaml")

    assert [path.name for path in tmp_path.iterdir()] == ["species_calls.tsv.gz"]


def test_build_rejects_a_snapshot_without_a_required_column(
    build_atb_metadata: ModuleType,
    tmp_path: Path,
) -> None:
    for column in build_atb_metadata.REQUIRED_COLUMNS:
        kept = [index for index, name in enumerate(_HEADER) if name != column]
        row = ["SAMN1", "Escherichia coli", "Escherichia coli", "T"]
        _assert_rejected(
            build_atb_metadata,
            tmp_path,
            [_HEADER[index] for index in kept],
            [[row[index] for index in kept]],
            rf"missing required columns \['{column}'\]",
        )


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        pytest.param([[" ", "Escherichia coli", "Escherichia coli", "T"]], "blank", id="blank"),
        pytest.param(
            [
                ["SAMN1", "Escherichia coli", "Escherichia coli", "T"],
                [" SAMN1", "Escherichia coli", "Escherichia coli", "F"],
            ],
            "duplicate sample_accession SAMN1",
            id="duplicate",
        ),
        pytest.param([["SAMN1", "Escherichia coli", "", "T"]], "empty sylph_species", id="species"),
        pytest.param(
            [["SAMN1", "Escherichia coli", "   ", "T"]],
            "empty sylph_species",
            id="whitespace-species",
        ),
        pytest.param([["SAMN1", "Escherichia coli", "unknown", "Y"]], "HQ must be", id="hq"),
        pytest.param(
            [["SAMN1", "Escherichia", "coli", "Escherichia coli", "T"]],
            "expected 4 columns, got 5",
            id="extra-columns",
        ),
        pytest.param(
            [["SAMN1", "Escherichia coli"]],
            "expected 4 columns, got 2",
            id="missing-columns",
        ),
    ],
)
def test_build_rejects_invalid_species_calls_without_writing(
    build_atb_metadata: ModuleType,
    tmp_path: Path,
    rows: list[list[str]],
    match: str,
) -> None:
    _assert_rejected(build_atb_metadata, tmp_path, _HEADER, rows, match)


def test_build_rejects_non_gzip_output_path(
    build_atb_metadata: ModuleType,
    tmp_path: Path,
) -> None:
    input_path = _write_species_calls(
        tmp_path / "species_calls.tsv.gz",
        _HEADER,
        [["SAMN1", "Escherichia coli", "Escherichia coli", "T"]],
    )

    with pytest.raises(ValueError, match=r"must end with \.gz"):
        _build(build_atb_metadata, input_path, tmp_path / "atb.tsv", tmp_path / "atb.yaml")

    assert [path.name for path in tmp_path.iterdir()] == ["species_calls.tsv.gz"]


def test_build_keeps_existing_outputs_and_cleans_up_temp_files_on_manifest_error(
    build_atb_metadata: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_path = tmp_path / "atb.tsv.gz"
    manifest_path = tmp_path / "atb.yaml"
    first_input = _write_species_calls(
        tmp_path / "first.tsv.gz",
        _HEADER,
        [["SAMN1", "Escherichia coli", "Escherichia coli", "T"]],
    )
    _build(build_atb_metadata, first_input, output_path, manifest_path)
    original_output = output_path.read_bytes()
    original_manifest = manifest_path.read_bytes()

    second_input = _write_species_calls(
        tmp_path / "second.tsv.gz",
        _HEADER,
        [["SAMN2", "Klebsiella pneumoniae", "Klebsiella pneumoniae", "F"]],
    )

    def fail_write(self: SnapshotManifest, path: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(build_atb_metadata.SnapshotManifest, "write", fail_write)

    with pytest.raises(OSError, match="disk full"):
        _build(build_atb_metadata, second_input, output_path, manifest_path)

    assert output_path.read_bytes() == original_output
    assert manifest_path.read_bytes() == original_manifest
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "atb.tsv.gz",
        "atb.yaml",
        "first.tsv.gz",
        "second.tsv.gz",
    ]


def test_main_dates_the_snapshot_by_the_input_modification_time(
    build_atb_metadata: ModuleType,
    tmp_path: Path,
) -> None:
    input_path = _write_species_calls(
        tmp_path / "species_calls.tsv.gz",
        _HEADER,
        [["SAMN1", "Escherichia coli", "Escherichia coli", "T"]],
    )
    modified = datetime(2025, 5, 31, 23, 30, tzinfo=UTC).timestamp()
    os.utime(input_path, (modified, modified))
    output_path = tmp_path / "out" / "atb.tsv.gz"

    exit_code = build_atb_metadata.main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--manifest-path",
            str(tmp_path / "atb.yaml"),
        ]
    )

    assert exit_code == 0
    assert SnapshotManifest.load(tmp_path / "atb.yaml").retrieved_on == date(2025, 5, 31)
    assert (output_path.parent / "build_atb_metadata.log").is_file()


@pytest.mark.parametrize(
    ("raw_bytes", "error_fragment"),
    [
        pytest.param(
            gzip.compress(b"sample_accession\tsylph_species\tHQ\nSAMN1\tEscherichia coli\tT\n")[
                :-10
            ],
            "Compressed file ended",
            id="truncated-gzip",
        ),
        pytest.param(
            gzip.compress(b"sample_accession\tsylph_species\tHQ\nSAMN1\tEscherichia coli\tY\n"),
            "HQ must be",
            id="validation-error",
        ),
    ],
)
def test_main_logs_and_returns_nonzero_on_corrupt_or_invalid_input(
    build_atb_metadata: ModuleType,
    tmp_path: Path,
    raw_bytes: bytes,
    error_fragment: str,
) -> None:
    input_path = tmp_path / "species_calls.tsv.gz"
    input_path.write_bytes(raw_bytes)
    output_path = tmp_path / "out" / "atb.tsv.gz"
    manifest_path = tmp_path / "atb.yaml"

    exit_code = build_atb_metadata.main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--manifest-path",
            str(manifest_path),
        ]
    )

    assert exit_code == 1
    assert not output_path.exists()
    assert not manifest_path.exists()
    log_text = (output_path.parent / "build_atb_metadata.log").read_text(encoding="utf-8")
    assert "build failed:" in log_text
    assert error_fragment in log_text
