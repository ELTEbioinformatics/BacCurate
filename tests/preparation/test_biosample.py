from __future__ import annotations

import csv
import gzip
import os
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from lxml import etree

from baccurate.preparation import ani, biosample, scope
from baccurate.preparation.cli import main
from baccurate.preparation.scope import ScopeInputs
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest
from baccurate.snapshots import SNAPSHOTS, PreparationPaths
from baccurate.taxon_registry.registry import TaxonRegistry

_NODES = [(1, 1), (470, 1), (562, 1), (620, 1), (10, 562), (999, 1)]
_MERGED = [(11, 10), (12, 999)]
_RECORDS = [
    ("SAMN_STRAIN", "10", "Escherichia coli K-12"),
    ("SAMN_RETIRED", "11", "Escherichia coli"),
    ("SAMN_SECOND_SEED", "620", "Shigella"),
    ("SAMN_ATB_ONLY", "999", "Unclassified"),
    ("SAMN_ANI_ONLY", "999", "Unclassified"),
    ("SAMN_OUT", "999", "Unclassified"),
    ("SAMN_ACINETO", "470", "Acinetobacter baumannii"),
]


@pytest.fixture(autouse=True)
def _fixture_registry(
    monkeypatch: pytest.MonkeyPatch, fixture_taxon_registry: TaxonRegistry
) -> None:
    monkeypatch.setattr(scope, "load_taxon_registry", lambda _path: fixture_taxon_registry)


@pytest.fixture
def paths(
    tmp_path: Path,
    write_tsv: Callable[[Path, list[list[str]]], Path],
    write_dmp: Callable[[Path, list[tuple[int, int]]], Path],
    write_biosample_dump: Callable[[Path, list[tuple[str, str, str]]], Path],
) -> PreparationPaths:
    prep_paths = PreparationPaths(
        raw_dir=tmp_path / "raw",
        manifests_dir=tmp_path / "manifests",
        taxonomy_dir=tmp_path / "taxonomy",
    )
    nodes_dmp, _, merged_dmp = prep_paths.snapshot_paths("taxonomy")
    write_biosample_dump(prep_paths.snapshot_path("biosample_dump"), _RECORDS)
    write_tsv(
        prep_paths.ani_species_table,
        [
            list(ani.ANI_SPECIES_COLUMNS),
            ["SAMN_ANI_ONLY", "GCA_1.1", "562", "Escherichia coli", "98"],
        ],
    )
    write_tsv(
        prep_paths.atb_metadata,
        [
            ["accession", "atb_species", "atb_hq"],
            ["SAMN_ATB_ONLY", "Escherichia coli", "true"],
            ["SAMN_OUT", "Salmonella enterica", "true"],
        ],
    )
    write_dmp(nodes_dmp, _NODES)
    write_dmp(merged_dmp, _MERGED)
    return prep_paths


def _build(paths: PreparationPaths, out: Path, *, dump_path: Path | None = None) -> None:
    nodes_dmp, _, merged_dmp = paths.snapshot_paths("taxonomy")
    biosample.build(
        dump_path=paths.snapshot_path("biosample_dump") if dump_path is None else dump_path,
        scope_inputs=ScopeInputs(
            ani_path=paths.ani_species_table,
            atb_path=paths.atb_metadata,
            nodes_dmp=nodes_dmp,
            merged_dmp=merged_dmp,
        ),
        id_lists_dir=out / "id_lists",
        subset_path=out / "biosamples.xml.gz",
        manifest_path=out / "biosample.yaml",
        dump_manifest_path=out / "biosample_dump.yaml",
        retrieved_on=date(2026, 1, 2),
    )


def test_build_writes_id_lists_summary_subset_and_manifests(
    tmp_path: Path, paths: PreparationPaths
) -> None:
    out = tmp_path / "out"
    dump_path = paths.snapshot_path("biosample_dump")

    _build(paths, out)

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
        assert row["snapshot_file"] == dump_path.name

    subset = etree.fromstring(gzip.decompress((out / "biosamples.xml.gz").read_bytes()))
    assert [element.get("accession") for element in subset.iter("BioSample")] == [
        accession for accession in records if accession != "SAMN_OUT"
    ]
    assert SnapshotManifest.load(out / "biosample_dump.yaml") == SnapshotManifest(
        snapshot_id="ncbi-biosample-2026-01-02",
        provider="NCBI BioSample",
        url=SNAPSHOTS["biosample_dump"].url,
        retrieved_on=date(2026, 1, 2),
        file=SnapshotFile(name="biosample_set.xml.gz", sha256=sha256_file(dump_path)),
    )
    assert SnapshotManifest.load(out / "biosample.yaml") == SnapshotManifest(
        snapshot_id="baccurate-biosample-subset-2026-01-02",
        provider="BacCurate",
        url=None,
        retrieved_on=date(2026, 1, 2),
        derived_from="ncbi-biosample-2026-01-02",
        file=SnapshotFile(name="biosamples.xml.gz", sha256=sha256_file(out / "biosamples.xml.gz")),
    )


def test_build_writes_resolved_entities_to_the_subset(
    tmp_path: Path, paths: PreparationPaths
) -> None:
    dump_path = paths.snapshot_path("biosample_dump")
    dump = gzip.decompress(dump_path.read_bytes()).decode("utf-8")
    body = dump[dump.index("<BioSampleSet") :].replace(
        "</BioSample>", "<Title>&source;</Title></BioSample>"
    )
    dump_path.write_bytes(
        gzip.compress(f'<!DOCTYPE BioSampleSet [<!ENTITY source "soil">]>{body}'.encode())
    )

    _build(paths, tmp_path / "out")

    subset = etree.fromstring(gzip.decompress((tmp_path / "out/biosamples.xml.gz").read_bytes()))
    assert {title.text for title in subset.iter("Title")} == {"soil"}


def test_build_records_the_sha256_of_a_plain_xml_dump(
    tmp_path: Path,
    paths: PreparationPaths,
    write_biosample_dump: Callable[[Path, list[tuple[str, str, str]]], Path],
) -> None:
    plain_dump = write_biosample_dump(tmp_path / "biosample_set.xml", _RECORDS)

    _build(paths, tmp_path / "out", dump_path=plain_dump)

    manifest = SnapshotManifest.load(tmp_path / "out" / "biosample_dump.yaml")
    assert manifest.file.sha256 == sha256_file(plain_dump)


def test_build_keeps_previous_outputs_when_a_later_write_fails(
    tmp_path: Path,
    paths: PreparationPaths,
    monkeypatch: pytest.MonkeyPatch,
    write_biosample_dump: Callable[[Path, list[tuple[str, str, str]]], Path],
) -> None:
    out = tmp_path / "out"
    _build(paths, out)
    before = {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}
    write_biosample_dump(paths.snapshot_path("biosample_dump"), _RECORDS[:1])

    write = SnapshotManifest.write

    def fail_derived_manifest_write(self: SnapshotManifest, path: Path) -> None:
        if self.derived_from is not None:
            raise OSError("disk full")
        write(self, path)

    monkeypatch.setattr(SnapshotManifest, "write", fail_derived_manifest_write)

    with pytest.raises(OSError, match="disk full"):
        _build(paths, out)

    assert {path: path.read_bytes() for path in out.rglob("*") if path.is_file()} == before


def test_prepare_biosample_dates_snapshot_from_mtime_and_logs_input_digests(
    paths: PreparationPaths, root_args: Callable[[PreparationPaths], list[str]]
) -> None:
    dump_path = paths.snapshot_path("biosample_dump")
    nodes_dmp, _, merged_dmp = paths.snapshot_paths("taxonomy")
    modified = datetime(2025, 5, 31, 23, 30, tzinfo=UTC).timestamp()
    os.utime(dump_path, (modified, modified))

    assert main(["biosample", *root_args(paths)]) == 0

    manifest = SnapshotManifest.load(paths.manifest_path("biosample_dump"))
    assert manifest.retrieved_on == date(2025, 5, 31)
    log_text = (paths.raw_dir / "prepare_biosample.log").read_text(encoding="utf-8")
    for path in (
        dump_path,
        paths.ani_species_table,
        paths.atb_metadata,
        nodes_dmp,
        merged_dmp,
    ):
        assert sha256_file(path) in log_text


def test_prepare_biosample_reports_missing_prerequisites_together(
    paths: PreparationPaths, root_args: Callable[[PreparationPaths], list[str]]
) -> None:
    nodes_dmp, _, _ = paths.snapshot_paths("taxonomy")
    missing = [
        paths.snapshot_path("biosample_dump"),
        nodes_dmp,
        paths.ani_species_table,
        paths.atb_metadata,
    ]
    for path in missing:
        path.unlink()

    assert main(["biosample", *root_args(paths)]) == 1

    assert not paths.id_lists_dir.exists()
    assert not paths.snapshot_path("biosample").exists()
    assert not paths.manifests_dir.exists()
    log_text = (paths.raw_dir / "prepare_biosample.log").read_text(encoding="utf-8")
    assert f"missing prerequisites: {', '.join(map(str, missing))}" in log_text


def test_prepare_biosample_without_subset_writes_only_id_lists_and_dump_manifest(
    paths: PreparationPaths, root_args: Callable[[PreparationPaths], list[str]]
) -> None:
    paths.ani_species_table.unlink()
    paths.atb_metadata.unlink()

    assert main(["biosample", *root_args(paths), "--no-subset"]) == 0

    assert (paths.id_lists_dir / "summary.tsv").exists()
    assert sorted(path.name for path in paths.manifests_dir.iterdir()) == ["biosample_dump.yaml"]
    assert not paths.snapshot_path("biosample").exists()
    assert (paths.raw_dir / "prepare_biosample.log").is_file()
