from __future__ import annotations

import csv
import gzip
import os
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from lxml import etree

from baccurate.preparation import biosample
from baccurate.preparation.cli import main
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest
from baccurate.taxon_registry.registry import TaxonRegistry

_NODES = [(1, 1), (470, 1), (562, 1), (620, 1), (10, 562), (999, 1)]
_MERGED = [(11, 10), (12, 999)]
_RECORDS = [
    ("SAMN_STRAIN", "10", "Escherichia coli K-12"),
    ("SAMN_RETIRED", "11", "Escherichia coli"),
    ("SAMN_SECOND_SEED", "620", "Shigella"),
    ("SAMN_ATB_ONLY", "999", "Unclassified"),
    ("SAMN_OUT", "999", "Unclassified"),
    ("SAMN_ACINETO", "470", "Acinetobacter baumannii"),
]


def _write_dmp(path: Path, pairs: list[tuple[int, int]]) -> Path:
    path.write_text("".join(f"{a}\t|\t{b}\t|\tspecies\t|\n" for a, b in pairs), encoding="utf-8")
    return path


def _write_dump(path: Path, records: list[tuple[str, str, str]]) -> Path:
    body = "".join(
        f'<BioSample accession="{accession}"><Description>'
        f'<Organism taxonomy_id="{taxid}" taxonomy_name="{name}"/>'
        "</Description></BioSample>\n"
        for accession, taxid, name in records
    )
    xml = f'<?xml version="1.0" encoding="UTF-8"?>\n<BioSampleSet>\n{body}</BioSampleSet>\n'
    path.write_bytes(gzip.compress(xml.encode("utf-8")))
    return path


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Path]:
    atb_path = tmp_path / "atb.tsv"
    atb_path.write_text(
        "accession\tatb_species\tatb_hq\n"
        "SAMN_ATB_ONLY\tEscherichia coli\ttrue\n"
        "SAMN_OUT\tSalmonella enterica\ttrue\n",
        encoding="utf-8",
    )
    return {
        "dump_path": _write_dump(tmp_path / "biosample_set.xml.gz", _RECORDS),
        "atb_path": atb_path,
        "nodes_dmp": _write_dmp(tmp_path / "nodes.dmp", _NODES),
        "merged_dmp": _write_dmp(tmp_path / "merged.dmp", _MERGED),
    }


def _build(inputs: dict[str, Path], out: Path, taxon_registry: TaxonRegistry) -> None:
    biosample.build(
        **inputs,
        id_lists_dir=out / "id_lists",
        subset_path=out / "biosamples.xml.gz",
        manifest_path=out / "biosample.yaml",
        retrieved_on=date(2026, 1, 2),
        taxon_registry=taxon_registry,
    )


def test_build_writes_id_lists_summary_subset_and_manifest(
    tmp_path: Path, inputs: dict[str, Path], fixture_taxon_registry: TaxonRegistry
) -> None:
    out = tmp_path / "out"

    _build(inputs, out, fixture_taxon_registry)

    records = {record[0]: record for record in _RECORDS}
    id_lists = {
        "abaumannii": ["SAMN_ACINETO"],
        "ecoli": ["SAMN_STRAIN", "SAMN_RETIRED", "SAMN_SECOND_SEED"],
    }
    for key, accessions in id_lists.items():
        assert (out / "id_lists" / f"{key}.tsv").read_text(encoding="utf-8") == (
            biosample.ID_LIST_HEADER + "".join("\t".join(records[a]) + "\n" for a in accessions)
        )

    with (out / "id_lists" / "summary.tsv").open(encoding="utf-8", newline="") as stream:
        summary = list(csv.DictReader(stream, delimiter="\t"))
    assert [row["taxon_key"] for row in summary] == list(id_lists)
    for row in summary:
        assert row["rows"] == str(len(id_lists[row["taxon_key"]]))
        assert row["sha256"] == sha256_file(out / "id_lists" / f"{row['taxon_key']}.tsv")
        assert row["snapshot_file"] == inputs["dump_path"].name

    subset = etree.fromstring(gzip.decompress((out / "biosamples.xml.gz").read_bytes()))
    assert [element.get("accession") for element in subset.iter("BioSample")] == [
        accession for accession in records if accession != "SAMN_OUT"
    ]
    assert SnapshotManifest.load(out / "biosample.yaml") == SnapshotManifest(
        snapshot_id="ncbi-biosample-2026-01-02",
        provider="NCBI BioSample",
        url="https://ftp.ncbi.nlm.nih.gov/biosample/",
        retrieved_on=date(2026, 1, 2),
        snapshot_as_of=None,
        file=SnapshotFile(name="biosamples.xml.gz", sha256=sha256_file(out / "biosamples.xml.gz")),
    )


def test_build_subset_is_byte_identical_across_runs(
    tmp_path: Path, inputs: dict[str, Path], fixture_taxon_registry: TaxonRegistry
) -> None:
    _build(inputs, tmp_path / "first", fixture_taxon_registry)
    _build(inputs, tmp_path / "second", fixture_taxon_registry)

    first = (tmp_path / "first" / "biosamples.xml.gz").read_bytes()
    assert first == (tmp_path / "second" / "biosamples.xml.gz").read_bytes()
    with gzip.open(tmp_path / "first" / "biosamples.xml.gz") as stream:
        stream.read()
        assert stream.mtime == 0


def test_build_keeps_previous_outputs_when_a_later_write_fails(
    tmp_path: Path,
    inputs: dict[str, Path],
    fixture_taxon_registry: TaxonRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "out"
    _build(inputs, out, fixture_taxon_registry)
    before = {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}
    _write_dump(inputs["dump_path"], _RECORDS[:1])

    def fail_write(self: SnapshotManifest, path: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(SnapshotManifest, "write", fail_write)

    with pytest.raises(OSError, match="disk full"):
        _build(inputs, out, fixture_taxon_registry)

    assert {path: path.read_bytes() for path in out.rglob("*") if path.is_file()} == before


def _prepare(inputs: dict[str, Path], out: Path, *extra: str) -> int:
    return main(
        [
            "biosample",
            str(inputs["dump_path"]),
            "--atb",
            str(inputs["atb_path"]),
            "--nodes-dmp",
            str(inputs["nodes_dmp"]),
            "--merged-dmp",
            str(inputs["merged_dmp"]),
            "--id-lists-dir",
            str(out / "id_lists"),
            "--subset",
            str(out / "biosamples.xml.gz"),
            "--manifest-path",
            str(out / "biosample.yaml"),
            *extra,
        ]
    )


@pytest.fixture
def _fixture_registry(
    monkeypatch: pytest.MonkeyPatch, fixture_taxon_registry: TaxonRegistry
) -> None:
    monkeypatch.setattr(biosample, "load_taxon_registry", lambda: fixture_taxon_registry)


@pytest.mark.usefixtures("_fixture_registry")
def test_prepare_biosample_dates_the_snapshot_by_the_dump_modification_time(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    modified = datetime(2025, 5, 31, 23, 30, tzinfo=UTC).timestamp()
    os.utime(inputs["dump_path"], (modified, modified))

    assert _prepare(inputs, tmp_path / "out") == 0

    manifest = SnapshotManifest.load(tmp_path / "out" / "biosample.yaml")
    assert manifest.retrieved_on == date(2025, 5, 31)
    assert (tmp_path / "out" / "prepare_biosample.log").exists()


@pytest.mark.usefixtures("_fixture_registry")
def test_prepare_biosample_logs_and_returns_nonzero_on_missing_atb(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    inputs["atb_path"] = tmp_path / "missing.tsv"
    out = tmp_path / "out"

    assert _prepare(inputs, out) == 1

    assert sorted(path.name for path in out.iterdir()) == ["prepare_biosample.log"]
    assert "missing.tsv" in (out / "prepare_biosample.log").read_text(encoding="utf-8")


@pytest.mark.usefixtures("_fixture_registry")
def test_prepare_biosample_without_subset_writes_neither_subset_nor_manifest(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    inputs["atb_path"] = tmp_path / "missing.tsv"
    out = tmp_path / "out"

    assert _prepare(inputs, out, "--no-subset") == 0

    assert sorted(path.name for path in out.iterdir()) == ["id_lists", "prepare_biosample.log"]
    assert (out / "id_lists" / "summary.tsv").exists()
