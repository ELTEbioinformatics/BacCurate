from __future__ import annotations

import csv
import gzip
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from baccurate.preparation import ani, biosample_index, orchestrator
from baccurate.preparation.cli import main
from baccurate.preparation.orchestrator import PreparationPaths, prepare_all
from baccurate.provenance.biosample_index import BiosampleIndexProvenance, provenance_path_for
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import MultiFileSnapshotManifest, SnapshotManifest

if TYPE_CHECKING:
    from tests.conftest import StandardizationFixtureResources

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


@pytest.fixture
def fixture_paths(
    tmp_path: Path,
    standardization_fixture_resources: StandardizationFixtureResources,
    write_tsv: Callable[[Path, list[list[str]]], Path],
    write_dmp: Callable[[Path, list[tuple[int, int]]], Path],
    write_biosample_dump: Callable[[Path, list[tuple[str, str, str]]], Path],
) -> PreparationPaths:
    raw = tmp_path / "raw"
    manifests = tmp_path / "manifests"
    taxonomy = tmp_path / "taxonomy"
    taxa_yaml = tmp_path / "taxa.yaml"
    shutil.copyfile(standardization_fixture_resources.taxon_registry, taxa_yaml)
    paths = PreparationPaths(
        atb_snapshot=raw / "atb_2025-05" / "species_calls.tsv.gz",
        atb_metadata=raw / "atb_2025-05.tsv.gz",
        atb_manifest=manifests / "atb.yaml",
        ani_report=raw / "ani" / "ANI_report_prokaryotes.txt",
        ani_thresholds=raw / "ani" / "prokaryote_ANI_species_specific_threshold.txt",
        ani_species_table=raw / "ani.tsv.gz",
        ani_manifest=manifests / "ncbi_ani.yaml",
        biosample_dump=raw / "biosample_set.xml.gz",
        biosample_subset=raw / "biosamples.xml.gz",
        biosample_manifest=manifests / "biosample.yaml",
        biosample_dump_manifest=manifests / "biosample_dump.yaml",
        bioproject_snapshot=raw / "bioproject.xml.gz",
        bioproject_manifest=manifests / "bioproject.yaml",
        taxonomy_manifest=manifests / "taxonomy.yaml",
        nodes_dmp=taxonomy / "nodes.dmp",
        names_dmp=taxonomy / "names.dmp",
        merged_dmp=taxonomy / "merged.dmp",
        id_lists_dir=raw / "id_lists",
        sra_snapshot=raw / "SRA_Accessions.tab",
        sra_manifest=manifests / "sra.yaml",
        genbank_snapshot=raw / "assembly_summary_genbank.txt",
        genbank_manifest=manifests / "genbank_assembly.yaml",
        refseq_snapshot=raw / "assembly_summary_refseq.txt",
        refseq_manifest=manifests / "refseq_assembly.yaml",
        sequence_accessions_dir=raw / "sequence_accessions",
        taxa_yaml=taxa_yaml,
        index_output=raw / "biosample_index.tsv.gz",
    )
    write_tsv(
        paths.atb_snapshot,
        [
            _SPECIES_CALLS_HEADER,
            ["SAMN_STRAIN", "Escherichia coli", "Escherichia coli", "T"],
            ["SAMN_ATB_ONLY", "Escherichia coli", "Escherichia coli", "F"],
            ["SAMN_OUT", "Salmonella enterica", "Salmonella enterica", "T"],
        ],
    )
    write_tsv(
        paths.ani_report,
        [list(ani.REPORT_COLUMNS), ["GCA_000000001.1", "562", "Escherichia coli", "98", "na"]],
    )
    write_tsv(paths.ani_thresholds, [list(ani.THRESHOLD_COLUMNS)])
    write_biosample_dump(paths.biosample_dump, _BIOSAMPLE_RECORDS)
    paths.bioproject_snapshot.write_bytes(gzip.compress(b"<PackageSet />\n"))
    write_dmp(paths.nodes_dmp, _NODES)
    paths.names_dmp.write_text(
        "562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n",
        encoding="utf-8",
    )
    write_dmp(paths.merged_dmp, _MERGED)
    write_tsv(
        paths.sra_snapshot,
        [
            _SRA_COLUMNS,
            ["ERR1", "RUN", "live", "public", "1", "SAMN_STRAIN", "-", "PRJEB1"],
            ["ERR2", "RUN", "live", "public", "1", "SAMN_ATB_ONLY", "-", "PRJEB2"],
            ["ERR3", "RUN", "live", "public", "1", "SAMN_OUT", "-", "PRJEB3"],
        ],
    )
    write_tsv(
        paths.genbank_snapshot,
        [
            _ASSEMBLY_HEADER,
            ["GCA_000000001.1", "latest", "SAMN_ATB_ONLY", "PRJNA1"],
            ["GCA_000000002.1", "latest", "SAMN_OUT", "PRJNA2"],
        ],
    )
    write_tsv(
        paths.refseq_snapshot,
        [
            _ASSEMBLY_HEADER,
            ["GCF_000000001.1", "latest", "SAMN_ACINETO", "PRJNA224116"],
        ],
    )
    return paths


def test_prepare_all_runs_every_step_end_to_end(fixture_paths: PreparationPaths) -> None:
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
            "ani_species": "Escherichia coli",
            "ani_taxid": "562",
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

    for manifest_path in (
        *fixture_paths.index_manifests().values(),
        fixture_paths.bioproject_manifest,
    ):
        assert manifest_path.is_file()

    provenance = BiosampleIndexProvenance.load(provenance_path_for(fixture_paths.index_output))
    assert provenance.inputs.taxa_yaml_sha256 == sha256_file(fixture_paths.taxa_yaml)

    raw = fixture_paths.index_output.parent
    for step_name in orchestrator.STEPS:
        assert (raw / f"prepare_{step_name}.log").is_file()


def test_prepare_all_writes_all_step_logs_to_custom_log_dir(
    fixture_paths: PreparationPaths, tmp_path: Path
) -> None:
    custom_log_dir = tmp_path / "logs"
    custom_paths = replace(fixture_paths, log_dir=custom_log_dir)

    assert prepare_all(paths=custom_paths) == 0

    for step_name in orchestrator.STEPS:
        assert (custom_log_dir / f"prepare_{step_name}.log").is_file()
        assert not (fixture_paths.index_output.parent / f"prepare_{step_name}.log").exists()


def test_prepare_all_uses_custom_taxa_yaml_across_all_steps(
    fixture_paths: PreparationPaths, tmp_path: Path
) -> None:
    custom_taxa = tmp_path / "custom_taxa.yaml"
    custom_taxa.write_text(
        "schema_version: 1\n"
        "abaumannii:\n"
        "  scientific_name: Acinetobacter baumannii\n"
        "  ncbi_taxid: 470\n"
        "  rank: species\n",
        encoding="utf-8",
    )
    custom_paths = replace(fixture_paths, taxa_yaml=custom_taxa)

    assert prepare_all(paths=custom_paths) == 0

    assert (custom_paths.id_lists_dir / "abaumannii.tsv").is_file()
    assert not (custom_paths.id_lists_dir / "ecoli.tsv").exists()

    for path, expected_accessions in (
        (custom_paths.sequence_accessions_dir / "sra_runs.tsv.gz", []),
        (custom_paths.sequence_accessions_dir / "genbank_assemblies.tsv.gz", []),
        (custom_paths.sequence_accessions_dir / "refseq_assemblies.tsv.gz", ["SAMN_ACINETO"]),
        (custom_paths.index_output, ["SAMN_ACINETO"]),
    ):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            assert [
                row["accession"] for row in csv.DictReader(stream, delimiter="\t")
            ] == expected_accessions
    provenance = BiosampleIndexProvenance.load(provenance_path_for(custom_paths.index_output))
    assert provenance.inputs.taxa_yaml_sha256 == sha256_file(custom_taxa)


def test_prepare_all_runs_only_the_requested_step_slice(
    fixture_paths: PreparationPaths, write_tsv: Callable[[Path, list[list[str]]], Path]
) -> None:
    raw = fixture_paths.index_output.parent
    fixture_paths.bioproject_snapshot.unlink()
    fixture_paths.sra_snapshot.unlink()

    assert prepare_all(paths=fixture_paths, from_step="taxonomy", to_step="biosample") == 0

    assert fixture_paths.taxonomy_manifest.is_file()
    assert fixture_paths.atb_metadata.is_file()
    assert fixture_paths.biosample_subset.is_file()
    assert fixture_paths.biosample_dump_manifest.is_file()
    assert fixture_paths.biosample_manifest.is_file()
    assert not fixture_paths.bioproject_manifest.exists()
    assert not fixture_paths.index_output.exists()

    taxonomy_log_before = (raw / "prepare_taxonomy.log").read_text(encoding="utf-8")
    atb_log_before = (raw / "prepare_atb.log").read_text(encoding="utf-8")
    fixture_paths.bioproject_snapshot.write_bytes(gzip.compress(b"<PackageSet />\n"))
    write_tsv(
        fixture_paths.sra_snapshot,
        [_SRA_COLUMNS, ["ERR1", "RUN", "live", "public", "1", "SAMN_STRAIN", "-", "PRJEB1"]],
    )

    assert prepare_all(paths=fixture_paths, from_step="bioproject", to_step="index") == 0

    assert fixture_paths.bioproject_manifest.is_file()
    assert fixture_paths.index_output.is_file()
    assert provenance_path_for(fixture_paths.index_output).is_file()
    assert (raw / "prepare_taxonomy.log").read_text(encoding="utf-8") == taxonomy_log_before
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


@pytest.mark.parametrize(
    ("attr", "step_name"),
    [
        ("names_dmp", "taxonomy"),
        ("genbank_snapshot", "ani"),
        ("bioproject_snapshot", "bioproject"),
        ("sra_snapshot", "accessions"),
        ("taxa_yaml", "biosample"),
    ],
)
def test_prepare_all_fails_fast_when_a_snapshot_prerequisite_is_missing(
    fixture_paths: PreparationPaths,
    capsys: pytest.CaptureFixture[str],
    attr: str,
    step_name: str,
) -> None:
    missing_path = getattr(fixture_paths, attr)
    missing_path.unlink()

    assert prepare_all(paths=fixture_paths) == 1

    err = capsys.readouterr().err
    assert step_name in err
    assert str(missing_path) in err
    assert not fixture_paths.taxonomy_manifest.exists()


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
    assert not fixture_paths.taxonomy_manifest.exists()


def test_prepare_all_stops_without_running_downstream_steps_on_step_failure(
    fixture_paths: PreparationPaths,
) -> None:
    fixture_paths.biosample_dump.write_bytes(gzip.compress(b"<BioSampleSet><broken>"))

    assert prepare_all(paths=fixture_paths) == 1

    assert fixture_paths.taxonomy_manifest.is_file()
    assert fixture_paths.atb_metadata.is_file()
    assert not fixture_paths.bioproject_manifest.exists()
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


def test_cli_taxonomy_writes_manifest_and_log(
    fixture_paths: PreparationPaths, tmp_path: Path
) -> None:
    log_dir = tmp_path / "logs"
    manifest_path = tmp_path / "custom_taxonomy.yaml"
    exit_code = main(
        [
            "taxonomy",
            "--nodes-dmp",
            str(fixture_paths.nodes_dmp),
            "--names-dmp",
            str(fixture_paths.names_dmp),
            "--merged-dmp",
            str(fixture_paths.merged_dmp),
            "--manifest-path",
            str(manifest_path),
            "--log-dir",
            str(log_dir),
            "--retrieved-on",
            "2026-07-09",
            "--url",
            "https://example.org/taxonomy/",
        ]
    )

    assert exit_code == 0
    manifest = MultiFileSnapshotManifest.load(manifest_path)
    assert manifest.snapshot_id == "ncbi-taxonomy-2026-07-09"
    assert manifest.url == "https://example.org/taxonomy/"
    assert (log_dir / "prepare_taxonomy.log").is_file()


def test_cli_bioproject_writes_manifest_and_log(
    fixture_paths: PreparationPaths, tmp_path: Path
) -> None:
    log_dir = tmp_path / "logs"
    manifest_path = tmp_path / "custom_bioproject.yaml"
    exit_code = main(
        [
            "bioproject",
            "--input",
            str(fixture_paths.bioproject_snapshot),
            "--manifest-path",
            str(manifest_path),
            "--log-dir",
            str(log_dir),
            "--retrieved-on",
            "2026-07-19",
            "--url",
            "https://example.org/bioproject/",
        ]
    )

    assert exit_code == 0
    manifest = SnapshotManifest.load(manifest_path)
    assert manifest.snapshot_id == "ncbi-bioproject-2026-07-19"
    assert manifest.url == "https://example.org/bioproject/"
    assert (log_dir / "prepare_bioproject.log").is_file()


def test_cli_index_forwards_taxa_yaml_and_provenance_path(
    fixture_paths: PreparationPaths, tmp_path: Path
) -> None:
    assert prepare_all(paths=fixture_paths, from_step="taxonomy", to_step="accessions") == 0
    custom_output = tmp_path / "out" / "biosample_index.tsv.gz"
    custom_provenance = tmp_path / "custom.provenance.yaml"
    index_manifest_args = [
        item
        for key, manifest_path in fixture_paths.index_manifests().items()
        for item in (f"--{key.replace('_', '-')}-manifest-path", str(manifest_path))
    ]
    exit_code = main(
        [
            "index",
            "--id-lists-dir",
            str(fixture_paths.id_lists_dir),
            "--ani-path",
            str(fixture_paths.ani_species_table),
            "--atb-path",
            str(fixture_paths.atb_metadata),
            "--nodes-dmp",
            str(fixture_paths.nodes_dmp),
            "--merged-dmp",
            str(fixture_paths.merged_dmp),
            "--sequence-accessions-dir",
            str(fixture_paths.sequence_accessions_dir),
            "--output",
            str(custom_output),
            "--taxa-yaml",
            str(fixture_paths.taxa_yaml),
            "--provenance-path",
            str(custom_provenance),
            *index_manifest_args,
        ]
    )

    assert exit_code == 0
    assert custom_provenance.is_file()
    assert not provenance_path_for(custom_output).exists()
    provenance = BiosampleIndexProvenance.load(custom_provenance)
    assert provenance.inputs.taxa_yaml_sha256 == sha256_file(fixture_paths.taxa_yaml)


def test_cli_all_help_lists_every_step(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["all", "--help"])

    assert error.value.code == 0
    output = capsys.readouterr().out
    for step_name in orchestrator.STEPS:
        assert step_name in output
