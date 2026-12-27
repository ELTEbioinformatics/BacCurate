from __future__ import annotations

import csv
import gzip
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from baccurate import snapshots
from baccurate.preparation import ani, biosample_index, orchestrator
from baccurate.preparation.cli import main
from baccurate.preparation.orchestrator import prepare_all
from baccurate.provenance.biosample_index import BiosampleIndexProvenance, provenance_path_for
from baccurate.provenance.sha256 import sha256_file
from baccurate.snapshots import PreparationPaths

if TYPE_CHECKING:
    from tests.conftest import StandardizationFixtureResources

_SPECIES_CALLS_HEADER = ["sample_accession", "scientific_name", "sylph_species", "HQ"]
_SRA_COLUMNS = [
    "Accession",
    "Experiment",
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
    write_sra_metadata_archive: Callable[[Path, list[tuple[str, str]]], Path],
) -> PreparationPaths:
    taxa_yaml = tmp_path / "taxa.yaml"
    shutil.copyfile(standardization_fixture_resources.taxon_registry, taxa_yaml)
    paths = PreparationPaths(
        raw_dir=tmp_path / "raw",
        manifests_dir=tmp_path / "manifests",
        taxonomy_dir=tmp_path / "taxonomy",
        taxa_yaml=taxa_yaml,
    )
    ani_report, ani_thresholds = paths.snapshot_paths("ani")
    nodes_dmp, names_dmp, merged_dmp = paths.snapshot_paths("taxonomy")
    write_tsv(
        paths.snapshot_path("atb"),
        [
            _SPECIES_CALLS_HEADER,
            ["SAMN_STRAIN", "Escherichia coli", "Escherichia coli", "T"],
            ["SAMN_ATB_ONLY", "Escherichia coli", "Escherichia coli", "F"],
            ["SAMN_OUT", "Salmonella enterica", "Salmonella enterica", "T"],
        ],
    )
    write_tsv(
        ani_report,
        [
            list(ani.REPORT_COLUMNS),
            ["GCA_000000001.1", "na", "562", "Escherichia coli", "98", "90", "na"],
        ],
    )
    write_tsv(ani_thresholds, [list(ani.THRESHOLD_COLUMNS)])
    write_biosample_dump(paths.snapshot_path("biosample_dump"), _BIOSAMPLE_RECORDS)
    paths.snapshot_path("bioproject").write_bytes(gzip.compress(b"<PackageSet />\n"))
    write_dmp(nodes_dmp, _NODES)
    names_dmp.write_text(
        "562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n",
        encoding="utf-8",
    )
    write_dmp(merged_dmp, _MERGED)
    write_tsv(
        paths.snapshot_path("sra"),
        [
            _SRA_COLUMNS,
            ["ERR1", "ERX1", "RUN", "live", "public", "1", "SAMN_STRAIN", "-", "PRJEB1"],
            ["ERR2", "ERX2", "RUN", "live", "public", "1", "SAMN_ATB_ONLY", "-", "PRJEB2"],
            ["ERR3", "ERX3", "RUN", "live", "public", "1", "SAMN_OUT", "-", "PRJEB3"],
        ],
    )
    write_tsv(
        paths.snapshot_path("genbank"),
        [
            _ASSEMBLY_HEADER,
            ["GCA_000000001.1", "latest", "SAMN_ATB_ONLY", "PRJNA1"],
            ["GCA_000000002.1", "latest", "SAMN_OUT", "PRJNA2"],
        ],
    )
    write_tsv(
        paths.snapshot_path("refseq"),
        [
            _ASSEMBLY_HEADER,
            ["GCF_000000001.1", "latest", "SAMN_ACINETO", "PRJNA224116"],
        ],
    )
    write_sra_metadata_archive(paths.snapshot_path("sra_metadata"), [("ERA1", "")])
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
            "sra_library_strategies": "unknown",
            "sra_platforms": "unknown",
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
            "sra_library_strategies": "unknown",
            "sra_platforms": "unknown",
            "sra_bioproject_accessions": "PRJEB1",
        },
    }
    assert {row["accession"]: row for row in rows} == {
        accession: dict.fromkeys(columns, "NA") | {"accession": accession} | fields
        for accession, fields in expected.items()
    }

    for manifest_path in (
        *fixture_paths.index_manifests().values(),
        fixture_paths.manifest_path("bioproject"),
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

    assert prepare_all(paths=custom_paths, from_step="taxonomy", to_step="atb") == 0

    for step_name in ("taxonomy", "atb"):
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
    fixture_paths.snapshot_path("bioproject").unlink()
    fixture_paths.snapshot_path("sra").unlink()

    assert prepare_all(paths=fixture_paths, from_step="taxonomy", to_step="biosample") == 0

    assert fixture_paths.manifest_path("taxonomy").is_file()
    assert fixture_paths.atb_metadata.is_file()
    assert fixture_paths.snapshot_path("biosample").is_file()
    assert fixture_paths.manifest_path("biosample_dump").is_file()
    assert fixture_paths.manifest_path("biosample").is_file()
    assert not fixture_paths.manifest_path("bioproject").exists()
    assert not fixture_paths.index_output.exists()

    taxonomy_log_before = (raw / "prepare_taxonomy.log").read_text(encoding="utf-8")
    atb_log_before = (raw / "prepare_atb.log").read_text(encoding="utf-8")
    fixture_paths.snapshot_path("bioproject").write_bytes(gzip.compress(b"<PackageSet />\n"))
    write_tsv(
        fixture_paths.snapshot_path("sra"),
        [
            _SRA_COLUMNS,
            ["ERR1", "ERX1", "RUN", "live", "public", "1", "SAMN_STRAIN", "-", "PRJEB1"],
        ],
    )

    assert prepare_all(paths=fixture_paths, from_step="bioproject", to_step="index") == 0

    assert fixture_paths.manifest_path("bioproject").is_file()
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


def test_prepare_all_no_subset_keeps_existing_subset_when_running_full_pipeline(
    fixture_paths: PreparationPaths,
) -> None:
    assert prepare_all(paths=fixture_paths) == 0
    biosample_subset = fixture_paths.snapshot_path("biosample")
    biosample_manifest = fixture_paths.manifest_path("biosample")
    biosample_subset.write_bytes(b"existing-subset")
    manifest_before = biosample_manifest.read_bytes()

    assert prepare_all(paths=fixture_paths, no_subset=True) == 0

    assert biosample_subset.read_bytes() == b"existing-subset"
    assert biosample_manifest.read_bytes() == manifest_before
    assert fixture_paths.index_output.is_file()


def test_prepare_all_fails_fast_when_snapshot_prerequisites_are_missing(
    fixture_paths: PreparationPaths,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, names_dmp, _ = fixture_paths.snapshot_paths("taxonomy")
    expected = [
        ("taxonomy", names_dmp),
        ("ani", fixture_paths.snapshot_path("genbank")),
        ("biosample", fixture_paths.taxa_yaml),
        ("bioproject", fixture_paths.snapshot_path("bioproject")),
        ("accessions", fixture_paths.snapshot_path("sra")),
        ("sra-libraries", fixture_paths.snapshot_path("sra_metadata")),
    ]
    for _, path in expected:
        path.unlink()

    assert prepare_all(paths=fixture_paths) == 1

    assert capsys.readouterr().err.splitlines() == [
        f"error: missing prerequisite for {step_name}: {path}" for step_name, path in expected
    ]
    assert not (fixture_paths.index_output.parent / "prepare_taxonomy.log").exists()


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
    assert str(fixture_paths.manifest_path("biosample")) in err
    assert not fixture_paths.manifest_path("taxonomy").exists()


def test_prepare_all_stops_without_running_downstream_steps_on_step_failure(
    fixture_paths: PreparationPaths,
) -> None:
    fixture_paths.snapshot_path("biosample_dump").write_bytes(
        gzip.compress(b"<BioSampleSet><broken>")
    )

    assert prepare_all(paths=fixture_paths) == 1

    assert fixture_paths.manifest_path("taxonomy").is_file()
    assert fixture_paths.atb_metadata.is_file()
    assert not fixture_paths.manifest_path("bioproject").exists()
    assert not fixture_paths.sequence_accessions_dir.exists()


def test_cli_all_forwards_from_to_and_no_subset(
    fixture_paths: PreparationPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(snapshots, "DEFAULT_PREPARATION_PATHS", fixture_paths)

    assert main(["all", "--from", "biosample", "--to", "biosample", "--no-subset"]) == 0

    assert (fixture_paths.id_lists_dir / "summary.tsv").is_file()
    assert fixture_paths.manifest_path("biosample_dump").is_file()
    assert not fixture_paths.atb_metadata.exists()
    assert not fixture_paths.snapshot_path("biosample").exists()
    assert not fixture_paths.manifest_path("biosample").exists()
    assert not fixture_paths.sequence_accessions_dir.exists()


def test_cli_all_rejects_from_after_to(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["all", "--from", "index", "--to", "atb"])

    assert error.value.code == 2
    assert "after" in capsys.readouterr().err


def test_cli_all_runs_with_root_path_overrides(
    fixture_paths: PreparationPaths, root_args: Callable[[PreparationPaths], list[str]]
) -> None:
    assert main(["all", "--from", "taxonomy", "--to", "atb", *root_args(fixture_paths)]) == 0

    assert fixture_paths.manifest_path("taxonomy").is_file()
    assert fixture_paths.atb_metadata.is_file()
    assert fixture_paths.manifest_path("atb").is_file()
    assert not fixture_paths.ani_species_table.exists()
