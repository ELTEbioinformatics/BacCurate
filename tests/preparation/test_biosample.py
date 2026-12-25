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
from baccurate.snapshots import SNAPSHOTS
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
def inputs(
    tmp_path: Path,
    write_tsv: Callable[[Path, list[list[str]]], Path],
    write_dmp: Callable[[Path, list[tuple[int, int]]], Path],
    write_biosample_dump: Callable[[Path, list[tuple[str, str, str]]], Path],
) -> dict[str, Path]:
    return {
        "dump_path": write_biosample_dump(tmp_path / "biosample_set.xml.gz", _RECORDS),
        "ani_path": write_tsv(
            tmp_path / "ani.tsv.gz",
            [
                list(ani.ANI_SPECIES_COLUMNS),
                ["SAMN_ANI_ONLY", "GCA_1.1", "562", "Escherichia coli", "98"],
            ],
        ),
        "atb_path": write_tsv(
            tmp_path / "atb.tsv",
            [
                ["accession", "atb_species", "atb_hq"],
                ["SAMN_ATB_ONLY", "Escherichia coli", "true"],
                ["SAMN_OUT", "Salmonella enterica", "true"],
            ],
        ),
        "nodes_dmp": write_dmp(tmp_path / "nodes.dmp", _NODES),
        "merged_dmp": write_dmp(tmp_path / "merged.dmp", _MERGED),
    }


def _build(inputs: dict[str, Path], out: Path) -> None:
    biosample.build(
        dump_path=inputs["dump_path"],
        scope_inputs=ScopeInputs(
            **{key: path for key, path in inputs.items() if key != "dump_path"}
        ),
        id_lists_dir=out / "id_lists",
        subset_path=out / "biosamples.xml.gz",
        manifest_path=out / "biosample.yaml",
        dump_manifest_path=out / "biosample_dump.yaml",
        retrieved_on=date(2026, 1, 2),
    )


def test_build_writes_id_lists_summary_subset_and_manifests(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    out = tmp_path / "out"

    _build(inputs, out)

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
    assert SnapshotManifest.load(out / "biosample_dump.yaml") == SnapshotManifest(
        snapshot_id="ncbi-biosample-2026-01-02",
        provider="NCBI BioSample",
        url=SNAPSHOTS["biosample_dump"].url,
        retrieved_on=date(2026, 1, 2),
        file=SnapshotFile(name="biosample_set.xml.gz", sha256=sha256_file(inputs["dump_path"])),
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
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    dump = gzip.decompress(inputs["dump_path"].read_bytes()).decode("utf-8")
    body = dump[dump.index("<BioSampleSet") :].replace(
        "</BioSample>", "<Title>&source;</Title></BioSample>"
    )
    inputs["dump_path"].write_bytes(
        gzip.compress(f'<!DOCTYPE BioSampleSet [<!ENTITY source "soil">]>{body}'.encode())
    )

    _build(inputs, tmp_path / "out")

    subset = etree.fromstring(gzip.decompress((tmp_path / "out/biosamples.xml.gz").read_bytes()))
    assert {title.text for title in subset.iter("Title")} == {"soil"}


def test_build_records_the_sha256_of_a_plain_xml_dump(
    tmp_path: Path,
    inputs: dict[str, Path],
    write_biosample_dump: Callable[[Path, list[tuple[str, str, str]]], Path],
) -> None:
    inputs["dump_path"] = write_biosample_dump(tmp_path / "biosample_set.xml", _RECORDS)

    _build(inputs, tmp_path / "out")

    manifest = SnapshotManifest.load(tmp_path / "out" / "biosample_dump.yaml")
    assert manifest.file.sha256 == sha256_file(inputs["dump_path"])


def test_build_keeps_previous_outputs_when_a_later_write_fails(
    tmp_path: Path,
    inputs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    write_biosample_dump: Callable[[Path, list[tuple[str, str, str]]], Path],
) -> None:
    out = tmp_path / "out"
    _build(inputs, out)
    before = {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}
    write_biosample_dump(inputs["dump_path"], _RECORDS[:1])

    write = SnapshotManifest.write

    def fail_derived_manifest_write(self: SnapshotManifest, path: Path) -> None:
        if self.derived_from is not None:
            raise OSError("disk full")
        write(self, path)

    monkeypatch.setattr(SnapshotManifest, "write", fail_derived_manifest_write)

    with pytest.raises(OSError, match="disk full"):
        _build(inputs, out)

    assert {path: path.read_bytes() for path in out.rglob("*") if path.is_file()} == before


def _prepare(inputs: dict[str, Path], out: Path, *extra: str) -> int:
    return main(
        [
            "biosample",
            str(inputs["dump_path"]),
            "--ani",
            str(inputs["ani_path"]),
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
            "--dump-manifest-path",
            str(out / "biosample_dump.yaml"),
            *extra,
        ]
    )


def test_prepare_biosample_dates_snapshot_from_mtime_and_logs_input_digests(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    modified = datetime(2025, 5, 31, 23, 30, tzinfo=UTC).timestamp()
    os.utime(inputs["dump_path"], (modified, modified))
    out = tmp_path / "out"

    assert _prepare(inputs, out) == 0

    manifest = SnapshotManifest.load(out / "biosample_dump.yaml")
    assert manifest.retrieved_on == date(2025, 5, 31)
    log_text = (out / "prepare_biosample.log").read_text(encoding="utf-8")
    for path in inputs.values():
        assert sha256_file(path) in log_text


def test_prepare_biosample_reports_missing_prerequisites_together(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    missing = [inputs[key] for key in ("dump_path", "nodes_dmp", "ani_path", "atb_path")]
    for path in missing:
        path.unlink()
    out = tmp_path / "out"

    assert _prepare(inputs, out) == 1

    assert [path.name for path in out.iterdir()] == ["prepare_biosample.log"]
    log_text = (out / "prepare_biosample.log").read_text(encoding="utf-8")
    assert f"missing prerequisites: {', '.join(map(str, missing))}" in log_text


def test_prepare_biosample_without_subset_writes_only_id_lists_and_dump_manifest(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    inputs["ani_path"].unlink()
    inputs["atb_path"].unlink()
    out = tmp_path / "out"

    assert _prepare(inputs, out, "--no-subset") == 0

    assert sorted(path.name for path in out.iterdir()) == [
        "biosample_dump.yaml",
        "id_lists",
        "prepare_biosample.log",
    ]
    assert (out / "id_lists" / "summary.tsv").exists()
