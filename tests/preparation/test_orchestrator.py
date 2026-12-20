from __future__ import annotations

import csv
import gzip
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from baccurate.preparation import biosample_index, orchestrator
from baccurate.preparation.cli import main
from baccurate.preparation.orchestrator import PreparationPaths, prepare_all
from baccurate.provenance.snapshot_manifest import MultiFileSnapshotManifest, SnapshotFile

_SPECIES_CALLS_HEADER = ["sample_accession", "scientific_name", "sylph_species", "HQ"]
_SRA_COLUMNS = [
    "Accession",
    "Type",
    "Status",
    "Visibility",
    "Loaded",
    "BioSample",
    "ReplacedBy",
    "BioProject",
]
_ASSEMBLY_HEADER = ["#assembly_accession", "version_status", "biosample", "bioproject"]

_NODES = [(1, 1), (470, 1), (562, 1), (620, 1), (10, 562), (999, 1)]
_MERGED = [(11, 10)]
_BIOSAMPLE_RECORDS = [
    ("SAMN_STRAIN", "10", "Escherichia coli K-12"),
    ("SAMN_RETIRED", "11", "Escherichia coli"),
    ("SAMN_ACINETO", "470", "Acinetobacter baumannii"),
    ("SAMN_ATB_ONLY", "999", "Unclassified"),
    ("SAMN_OUT", "999", "Unclassified"),
]


def _write_tsv(path: Path, rows: list[list[str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join("\t".join(row) + "\n" for row in rows)
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(text.encode("utf-8")))
    else:
        path.write_text(text, encoding="utf-8")
    return path


pytestmark = pytest.mark.usefixtures("fixture_registry")


@pytest.fixture
def fixture_paths(
    tmp_path: Path,
    write_dmp: Callable[[Path, list[tuple[int, int]]], Path],
    write_biosample_dump: Callable[[Path, list[tuple[str, str, str]]], Path],
) -> PreparationPaths:
    raw = tmp_path / "raw"
    manifests = tmp_path / "manifests"
    taxonomy = tmp_path / "taxonomy"
    paths = PreparationPaths(
        atb_snapshot=raw / "atb_2025-05" / "species_calls.tsv.gz",
        atb_metadata=raw / "atb_2025-05.tsv.gz",
        atb_manifest=manifests / "atb.yaml",
        biosample_dump=raw / "biosample_set.xml.gz",
        biosample_subset=raw / "biosamples.xml.gz",
        biosample_manifest=manifests / "biosample.yaml",
        biosample_dump_manifest=manifests / "biosample_dump.yaml",
        taxonomy_manifest=manifests / "taxonomy.yaml",
        nodes_dmp=taxonomy / "nodes.dmp",
        merged_dmp=taxonomy / "merged.dmp",
        id_lists_dir=raw / "id_lists",
        sra_snapshot=raw / "SRA_Accessions.tab",
        sra_manifest=manifests / "sra.yaml",
        genbank_snapshot=raw / "assembly_summary_genbank.txt",
        genbank_manifest=manifests / "genbank_assembly.yaml",
        refseq_snapshot=raw / "assembly_summary_refseq.txt",
        refseq_manifest=manifests / "refseq_assembly.yaml",
        sequence_accessions_dir=raw / "sequence_accessions",
        index_output=raw / "biosample_index.tsv.gz",
    )
    _write_tsv(
        paths.atb_snapshot,
        [
            _SPECIES_CALLS_HEADER,
            ["SAMN_STRAIN", "Escherichia coli", "Escherichia coli", "T"],
            ["SAMN_ATB_ONLY", "Escherichia coli", "Escherichia coli", "F"],
            ["SAMN_OUT", "Salmonella enterica", "Salmonella enterica", "T"],
        ],
    )
    write_biosample_dump(paths.biosample_dump, _BIOSAMPLE_RECORDS)
    write_dmp(paths.nodes_dmp, _NODES)
    write_dmp(paths.merged_dmp, _MERGED)
    manifests.mkdir(parents=True, exist_ok=True)
    MultiFileSnapshotManifest(
        snapshot_id="ncbi-taxonomy-2026-07-09",
        provider="NCBI Taxonomy",
        retrieved_on=date(2026, 7, 9),
        files=(SnapshotFile(name="nodes.dmp", sha256="0" * 64),),
    ).write(paths.taxonomy_manifest)
    _write_tsv(
        paths.sra_snapshot,
        [
            _SRA_COLUMNS,
            ["ERR1", "RUN", "live", "public", "1", "SAMN_STRAIN", "-", "PRJEB1"],
            ["ERR2", "RUN", "live", "public", "1", "SAMN_ATB_ONLY", "-", "PRJEB2"],
            ["ERR3", "RUN", "live", "public", "1", "SAMN_OUT", "-", "PRJEB3"],
        ],
    )
    _write_tsv(
        paths.genbank_snapshot,
        [
            _ASSEMBLY_HEADER,
            ["GCA_000000001.1", "latest", "SAMN_ATB_ONLY", "PRJNA1"],
            ["GCA_000000002.1", "latest", "SAMN_OUT", "PRJNA2"],
        ],
    )
    _write_tsv(
        paths.refseq_snapshot,
        [
            _ASSEMBLY_HEADER,
            ["GCF_000000001.1", "latest", "SAMN_ACINETO", "PRJNA224116"],
        ],
    )
    return paths


def test_prepare_all_runs_all_four_steps_end_to_end(fixture_paths: PreparationPaths) -> None:
    assert prepare_all(paths=fixture_paths) == 0

    with gzip.open(fixture_paths.index_output, "rt", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    columns = biosample_index.COLUMNS
    expected = {
        "SAMN_ACINETO": {
            "taxon_biosample": "abaumannii",
            "in_atb": "false",
            "taxid": "470",
            "organism_value": "Acinetobacter baumannii",
            "refseq_assembly_accessions": "GCF_000000001.1",
        },
        "SAMN_ATB_ONLY": {
            "in_atb": "true",
            "atb_species": "Escherichia coli",
            "atb_hq": "false",
            "sra_run_accessions": "ERR2",
            "genbank_assembly_accessions": "GCA_000000001.1",
            "sra_bioproject_accessions": "PRJEB2",
            "genbank_bioproject_accessions": "PRJNA1",
        },
        "SAMN_RETIRED": {
            "taxon_biosample": "ecoli",
            "in_atb": "false",
            "taxid": "11",
            "organism_value": "Escherichia coli",
        },
        "SAMN_STRAIN": {
            "taxon_biosample": "ecoli",
            "in_atb": "true",
            "atb_species": "Escherichia coli",
            "atb_hq": "true",
            "taxid": "10",
            "organism_value": "Escherichia coli K-12",
            "sra_run_accessions": "ERR1",
            "sra_bioproject_accessions": "PRJEB1",
        },
    }
    assert {row["accession"]: row for row in rows} == {
        accession: dict.fromkeys(columns, "NA") | {"accession": accession} | fields
        for accession, fields in expected.items()
    }


def test_prepare_all_runs_only_the_requested_step_slice(fixture_paths: PreparationPaths) -> None:
    raw = fixture_paths.index_output.parent
    fixture_paths.sra_snapshot.unlink()

    assert prepare_all(paths=fixture_paths, from_step="atb", to_step="biosample") == 0

    assert fixture_paths.atb_metadata.is_file()
    assert fixture_paths.biosample_subset.is_file()
    assert not fixture_paths.index_output.exists()

    atb_log_before = (raw / "prepare_atb.log").read_text(encoding="utf-8")
    _write_tsv(
        fixture_paths.sra_snapshot,
        [_SRA_COLUMNS, ["ERR1", "RUN", "live", "public", "1", "SAMN_STRAIN", "-", "PRJEB1"]],
    )

    assert prepare_all(paths=fixture_paths, from_step="accessions", to_step="index") == 0

    assert fixture_paths.index_output.is_file()
    assert (raw / "prepare_atb.log").read_text(encoding="utf-8") == atb_log_before


def test_prepare_all_reruns_steps_without_skipping_existing_outputs(
    fixture_paths: PreparationPaths,
) -> None:
    fixture_paths.atb_metadata.write_bytes(b"stale")

    assert prepare_all(paths=fixture_paths, from_step="atb", to_step="atb") == 0

    assert fixture_paths.atb_metadata.read_bytes() != b"stale"


@pytest.mark.parametrize(
    ("from_step", "to_step", "match"),
    [("bogus", "index", "unknown step"), ("index", "atb", "after")],
)
def test_prepare_all_rejects_invalid_step_bounds(
    fixture_paths: PreparationPaths, from_step: str, to_step: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        prepare_all(paths=fixture_paths, from_step=from_step, to_step=to_step)


def test_prepare_all_no_subset_skips_subset_xml_and_biosample_manifest(
    fixture_paths: PreparationPaths,
) -> None:
    assert (
        prepare_all(
            paths=fixture_paths,
            from_step="biosample",
            to_step="biosample",
            no_subset=True,
        )
        == 0
    )

    assert (fixture_paths.id_lists_dir / "summary.tsv").is_file()
    assert fixture_paths.biosample_dump_manifest.is_file()
    assert not fixture_paths.biosample_subset.exists()
    assert not fixture_paths.biosample_manifest.exists()


def test_prepare_all_no_subset_keeps_existing_subset_when_running_full_pipeline(
    fixture_paths: PreparationPaths,
) -> None:
    assert prepare_all(paths=fixture_paths) == 0
    fixture_paths.biosample_subset.write_bytes(b"existing-subset")
    manifest_before = fixture_paths.biosample_manifest.read_bytes()

    assert prepare_all(paths=fixture_paths, no_subset=True) == 0

    assert fixture_paths.biosample_subset.read_bytes() == b"existing-subset"
    assert fixture_paths.biosample_manifest.read_bytes() == manifest_before
    assert fixture_paths.index_output.is_file()


def test_prepare_all_fails_fast_when_a_snapshot_prerequisite_is_missing(
    fixture_paths: PreparationPaths, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture_paths.sra_snapshot.unlink()

    assert prepare_all(paths=fixture_paths) == 1

    err = capsys.readouterr().err
    assert "accessions" in err
    assert str(fixture_paths.sra_snapshot) in err
    assert not fixture_paths.atb_metadata.exists()


def test_prepare_all_fails_fast_when_a_sliced_run_misses_upstream_outputs(
    fixture_paths: PreparationPaths, capsys: pytest.CaptureFixture[str]
) -> None:
    assert prepare_all(paths=fixture_paths, from_step="accessions", to_step="index") == 1

    err = capsys.readouterr().err
    assert "accessions" in err
    assert str(fixture_paths.id_lists_dir / "summary.tsv") in err
    assert not fixture_paths.sequence_accessions_dir.exists()


def test_prepare_all_no_subset_fails_fast_when_index_lacks_biosample_manifest(
    fixture_paths: PreparationPaths, capsys: pytest.CaptureFixture[str]
) -> None:
    assert prepare_all(paths=fixture_paths, no_subset=True) == 1

    err = capsys.readouterr().err
    assert "index" in err
    assert str(fixture_paths.biosample_manifest) in err
    assert not fixture_paths.atb_metadata.exists()


def test_prepare_all_stops_without_running_downstream_steps_on_step_failure(
    fixture_paths: PreparationPaths,
) -> None:
    fixture_paths.biosample_dump.write_bytes(gzip.compress(b"<BioSampleSet><broken>"))

    assert prepare_all(paths=fixture_paths) == 1

    assert fixture_paths.atb_metadata.is_file()
    assert not fixture_paths.sequence_accessions_dir.exists()


def test_cli_all_forwards_from_to_and_no_subset(
    fixture_paths: PreparationPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrator, "DEFAULT_PATHS", fixture_paths)

    assert main(["all", "--from", "atb", "--to", "biosample", "--no-subset"]) == 0

    assert (fixture_paths.id_lists_dir / "summary.tsv").is_file()
    assert not fixture_paths.biosample_subset.exists()
    assert not fixture_paths.sequence_accessions_dir.exists()


def test_cli_all_rejects_reversed_bounds_before_running_any_step(
    fixture_paths: PreparationPaths,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(orchestrator, "DEFAULT_PATHS", fixture_paths)

    with pytest.raises(SystemExit) as error:
        main(["all", "--from", "index", "--to", "atb"])

    assert error.value.code == 2
    assert "after" in capsys.readouterr().err


def test_cli_all_rejects_unknown_step_names() -> None:
    with pytest.raises(SystemExit) as error:
        main(["all", "--to", "bogus"])

    assert error.value.code == 2
