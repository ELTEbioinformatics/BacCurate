"""Command-line contract tests for resolving and executing a BacCurate run."""

import csv
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest

import baccurate.run.invocation as invocation_module
import baccurate.run.main as main_module
from baccurate import paths
from baccurate.adapters.config_yaml import ConfigError
from baccurate.extraction import COLUMNS, SelectionConfigError
from baccurate.provenance.extracted_metadata import (
    ExtractedMetadataProvenance,
    provenance_path_for,
)
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotManifest
from baccurate.run.main import main as pipeline_cli
from baccurate.standardization.isolation_source_config import (
    IsolationSourceConfig,
)
from baccurate.taxon_registry.registry import Taxon, TaxonRegistry


def _fail_if_run_resources_started(*_args: object, **_kwargs: object) -> None:
    pytest.fail("invalid selected config reached run resource initialization")


def _guard_run_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(invocation_module.RunOutputs, "initialize", _fail_if_run_resources_started)
    monkeypatch.setattr(main_module, "run_extraction", _fail_if_run_resources_started)
    monkeypatch.setattr(main_module.DatasetBuilder, "build", _fail_if_run_resources_started)


def _example_registry() -> TaxonRegistry:
    return TaxonRegistry(
        schema_version=1,
        included_taxa={
            "zeta": Taxon("zeta", "Zeta example", 30, "species"),
            "alpha": Taxon("alpha", "Alpha", 10, "genus"),
        },
        containers={"examples": ("alpha", "zeta")},
    )


def test_pipeline_cli_without_taxa_requests_every_taxon_in_registry_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extracted_metadata = _prepare_empty_extracted_metadata(tmp_path, monkeypatch)

    pipeline_cli(
        [
            "--standardize",
            "date",
            "--extracted-metadata",
            str(extracted_metadata),
            "--output-dir",
            str(tmp_path / "runs"),
            "--run-name",
            "registry-order",
            "--skip-llm",
            "--quiet",
        ],
        taxon_registry=_example_registry(),
    )

    run_report = json.loads(
        (tmp_path / "runs" / "registry-order" / "run_report.json").read_text(encoding="utf-8")
    )
    assert run_report["request"]["taxa"] == ["zeta", "alpha"]


def test_pipeline_output_label_uses_supplied_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extracted_metadata = _prepare_empty_extracted_metadata(
        tmp_path,
        monkeypatch,
        records=[
            {
                "accession": "SAMN1",
                "taxon_key": "zeta",
                "taxon": "Zeta example",
                "in_atb": "false",
                "taxon_source": "submitted",
                "taxon_match": "not_checked",
                "date_category": "c",
                "date_attr_orig": "collection_date",
                "date_val_orig": "2020",
            }
        ],
    )

    pipeline_cli(
        [
            "zeta",
            "--standardize",
            "date",
            "--extracted-metadata",
            str(extracted_metadata),
            "--output-dir",
            str(tmp_path / "runs"),
            "--run-name",
            "supplied-registry",
            "--skip-llm",
            "--quiet",
        ],
        taxon_registry=_example_registry(),
    )

    output_path = tmp_path / "runs" / "supplied-registry" / "supplied-registry.tsv"
    with output_path.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    assert row["taxon"] == "Zeta example"


def test_pipeline_cli_uses_custom_extracted_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extracted_metadata = _prepare_empty_extracted_metadata(tmp_path, monkeypatch)

    pipeline_cli(
        [
            "ecoli",
            "--standardize",
            "date",
            "--extracted-metadata",
            str(extracted_metadata),
            "--output-dir",
            str(tmp_path / "runs"),
            "--run-name",
            "custom-files",
            "--skip-llm",
            "--quiet",
        ]
    )

    run_dir = tmp_path / "runs" / "custom-files"
    assert (run_dir / "custom-files.tsv").exists()
    run_report = json.loads((run_dir / "run_report.json").read_text(encoding="utf-8"))
    assert run_report["outputs"]["extracted_input"] == str(extracted_metadata)
    options = run_report["runtime"]["options"]
    assert options["standardization_targets"] == ["date"]


def test_pipeline_cli_validates_required_selection_before_output_initialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    selection_path = config_dir / "selection.yaml"
    selection_path.write_text(
        "schema_version: 4\ntargets:\n  host:\n    unexpected: true\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "runs"
    _guard_run_resources(monkeypatch)

    with pytest.raises(SelectionConfigError) as error:
        pipeline_cli(
            [
                "ecoli",
                "--standardize",
                "date",
                "--config-dir",
                str(config_dir),
                "--extracted-metadata",
                str(tmp_path / "missing.tsv"),
                "--output-dir",
                str(output_dir),
                "--run-name",
                "invalid-config",
                "--skip-llm",
                "--quiet",
            ]
        )

    assert str(selection_path) in str(error.value)
    assert "targets.host.unexpected" in str(error.value)
    assert not output_dir.exists()


def test_pipeline_cli_validates_selected_standardization_config_before_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extracted_metadata = _prepare_empty_extracted_metadata(tmp_path, monkeypatch)
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    invalid_path = config_dir / "location.yaml"
    invalid_path.write_text("schema_version: [\n", encoding="utf-8")
    output_dir = tmp_path / "runs"
    _guard_run_resources(monkeypatch)

    with pytest.raises(ConfigError) as error:
        pipeline_cli(
            [
                "ecoli",
                "--standardize",
                "loc",
                "--config-dir",
                str(config_dir),
                "--extracted-metadata",
                str(extracted_metadata),
                "--output-dir",
                str(output_dir),
                "--run-name",
                "invalid-selected-config",
                "--quiet",
            ]
        )

    assert str(invalid_path) in str(error.value)
    assert "<yaml>" in str(error.value)
    assert not output_dir.exists()
    assert not (tmp_path / "isolation-cache.db").exists()


def test_pipeline_cli_reuses_extracted_metadata_without_selection_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extracted_metadata = _prepare_empty_extracted_metadata(tmp_path, monkeypatch)
    config_dir = tmp_path / "missing-config"

    pipeline_cli(
        [
            "ecoli",
            "--standardize",
            "date",
            "--config-dir",
            str(config_dir),
            "--extracted-metadata",
            str(extracted_metadata),
            "--output-dir",
            str(tmp_path / "runs"),
            "--run-name",
            "reuse-without-selection",
            "--skip-llm",
            "--quiet",
        ]
    )

    assert (tmp_path / "runs" / "reuse-without-selection" / "reuse-without-selection.tsv").exists()


def _prepare_fixture_backed_cli_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixture_dataset_builder_factory,
    standardization_fixture_resources,
) -> tuple[Path, Path]:
    monkeypatch.setattr(main_module, "DatasetBuilder", fixture_dataset_builder_factory)
    extracted_metadata = _prepare_empty_extracted_metadata(tmp_path, monkeypatch)
    config_dir = tmp_path / "config"
    shutil.copytree(invocation_module.CONFIG_DIR, config_dir)
    shutil.copyfile(standardization_fixture_resources.host_config, config_dir / "host.yaml")
    with (config_dir / "isolation_source.yaml").open("a", encoding="utf-8") as config:
        config.write(f'cache_db_path: "{(tmp_path / "isolation-source-cache.db").as_posix()}"\n')
    return extracted_metadata, config_dir


def test_isolation_source_run_report_adds_loaded_config_provenance_to_snapshot_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixture_dataset_builder_factory,
    standardization_fixture_resources,
) -> None:
    extracted_metadata, config_dir = _prepare_fixture_backed_cli_run(
        tmp_path,
        monkeypatch,
        fixture_dataset_builder_factory,
        standardization_fixture_resources,
    )

    pipeline_cli(
        [
            "ecoli",
            "--standardize",
            "iso",
            "--config-dir",
            str(config_dir),
            "--extracted-metadata",
            str(extracted_metadata),
            "--output-dir",
            str(tmp_path / "runs"),
            "--run-name",
            "isolation-source-provenance",
            "--skip-llm",
            "--quiet",
        ]
    )

    run_report = json.loads(
        (tmp_path / "runs" / "isolation-source-provenance" / "run_report.json").read_text(
            encoding="utf-8"
        )
    )
    expected = asdict(IsolationSourceConfig.load(config_dir / "isolation_source.yaml").provenance)
    assert set(run_report["provenance"]) == {
        "biosample",
        "bioproject",
        "sra",
        "genbank_assembly",
        "refseq_assembly",
        "ani",
        "atb",
        "taxonomy",
        "isolation_source",
    }
    assert run_report["provenance"]["isolation_source"] == expected


def test_isolation_source_only_run_report_changes_when_borrowed_host_config_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixture_dataset_builder_factory,
    standardization_fixture_resources,
) -> None:
    extracted_metadata, config_dir = _prepare_fixture_backed_cli_run(
        tmp_path,
        monkeypatch,
        fixture_dataset_builder_factory,
        standardization_fixture_resources,
    )
    output_dir = tmp_path / "runs"

    def run_configuration_hashes(run_name: str) -> dict[str, str]:
        pipeline_cli(
            [
                "ecoli",
                "--standardize",
                "iso",
                "--config-dir",
                str(config_dir),
                "--extracted-metadata",
                str(extracted_metadata),
                "--output-dir",
                str(output_dir),
                "--run-name",
                run_name,
                "--skip-llm",
                "--quiet",
            ]
        )
        run_report = json.loads(
            (output_dir / run_name / "run_report.json").read_text(encoding="utf-8")
        )
        return run_report["runtime"]["configuration_sha256"]

    before = run_configuration_hashes("before-host-config-change")
    host_config_path = config_dir / "host.yaml"
    host_config = host_config_path.read_text(encoding="utf-8")
    changed_host_config = host_config.replace("    - meat\n", "    - meat product\n")
    assert changed_host_config != host_config
    host_config_path.write_text(changed_host_config, encoding="utf-8")

    after = run_configuration_hashes("after-host-config-change")

    host_config_key = str(host_config_path)
    assert set(before) == set(after)
    assert before[host_config_key] != after[host_config_key]
    assert {path: sha256 for path, sha256 in before.items() if path != host_config_key} == {
        path: sha256 for path, sha256 in after.items() if path != host_config_key
    }


@pytest.mark.parametrize(
    ("target", "skip_llm", "expects_snapshot", "expected_model_keys"),
    [
        ("loc", False, False, set()),
        ("loc", True, False, set()),
        ("iso", True, False, {"isolation_source"}),
        ("date", False, False, set()),
    ],
)
def test_pipeline_cli_scopes_prompt_snapshot_to_active_llm_standardization_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixture_dataset_builder_factory,
    standardization_fixture_resources,
    target: str,
    skip_llm: bool,
    expects_snapshot: bool,
    expected_model_keys: set[str],
) -> None:
    extracted_metadata, config_dir = _prepare_fixture_backed_cli_run(
        tmp_path,
        monkeypatch,
        fixture_dataset_builder_factory,
        standardization_fixture_resources,
    )
    arguments = [
        "ecoli",
        "--standardize",
        target,
        "--config-dir",
        str(config_dir),
        "--extracted-metadata",
        str(extracted_metadata),
        "--output-dir",
        str(tmp_path / "runs"),
        "--run-name",
        "prompt-scope",
        "--quiet",
    ]
    if skip_llm:
        arguments.append("--skip-llm")

    pipeline_cli(arguments)

    run_dir = tmp_path / "runs" / "prompt-scope"
    run_report = json.loads((run_dir / "run_report.json").read_text(encoding="utf-8"))
    assert (run_dir / "prompts.txt").exists() is expects_snapshot
    assert ("prompt_artifact" in run_report) is expects_snapshot
    assert set(run_report["runtime"]["model_identifiers"]) == expected_model_keys


def test_pipeline_cli_forwards_taxonomy_dumps_to_extraction_and_compares_taxa(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
    write_taxonomy_dumps,
) -> None:
    taxonomy = write_taxonomy_dumps(tmp_path / "cli_taxonomy")
    snapshots = paired_snapshots
    snapshots.replace_contents(
        biosample_xml=b"""\
<BioSampleSet>
  <BioSample accession="SAMN_REFINE">
    <Description><Organism taxonomy_id="1869227" taxonomy_name="bacterium" /></Description>
    <Attributes><Attribute attribute_name="collection_date">2020-01-01</Attribute></Attributes>
  </BioSample>
  <BioSample accession="SAMN_SAME">
    <Description><Organism taxonomy_id="990002" taxonomy_name="Escherichia albertii" /></Description>
    <Attributes><Attribute attribute_name="collection_date">2020-01-01</Attribute></Attributes>
  </BioSample>
</BioSampleSet>
""",
        bioproject_xml=b"<PackageSet />",
    )
    prepared_index = tmp_path / "biosample_index.tsv"
    prepared_index.write_text(
        "accession\ttaxon_biosample\tani_species\tani_taxid\tin_atb\tatb_species\t"
        "sra_bioproject_accessions\tgenbank_bioproject_accessions\n"
        "SAMN_REFINE\tNA\tEscherichia coli\t562\ttrue\tEscherichia coli\tNA\tNA\n"
        "SAMN_SAME\tNA\tNA\tNA\ttrue\tEscherichia coli\tNA\tNA\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(paths, "DEFAULT_BIOSAMPLE_SNAPSHOT_PATH", snapshots.biosample_snapshot_path)
    monkeypatch.setattr(
        paths, "DEFAULT_BIOPROJECT_SNAPSHOT_PATH", snapshots.bioproject_snapshot_path
    )
    monkeypatch.setattr(paths, "DEFAULT_BIOSAMPLE_MANIFEST_PATH", snapshots.biosample_manifest_path)
    monkeypatch.setattr(
        paths, "DEFAULT_BIOPROJECT_MANIFEST_PATH", snapshots.bioproject_manifest_path
    )
    monkeypatch.setattr(paths, "DEFAULT_MERGED_DMP", tmp_path / "missing_default_merged.dmp")
    monkeypatch.setattr(
        invocation_module, "DEFAULT_BIOSAMPLE_SNAPSHOT_PATH", snapshots.biosample_snapshot_path
    )
    monkeypatch.setattr(
        invocation_module, "DEFAULT_BIOSAMPLE_MANIFEST_PATH", snapshots.biosample_manifest_path
    )
    monkeypatch.setattr(
        invocation_module, "DEFAULT_BIOPROJECT_MANIFEST_PATH", snapshots.bioproject_manifest_path
    )
    monkeypatch.setattr(invocation_module, "DEFAULT_INDEX_TSV", prepared_index)
    monkeypatch.setattr(
        main_module, "DEFAULT_BIOPROJECT_SNAPSHOT_PATH", snapshots.bioproject_snapshot_path
    )

    pipeline_cli(
        [
            "--standardize",
            "date",
            "--extracted-metadata",
            str(tmp_path / "extracted.tsv"),
            "--nodes-dmp",
            str(taxonomy.nodes_dmp),
            "--names-dmp",
            str(taxonomy.names_dmp),
            "--output-dir",
            str(tmp_path / "runs"),
            "--run-name",
            "cli-taxonomy",
            "--skip-llm",
            "--quiet",
        ]
    )

    run_dir = tmp_path / "runs" / "cli-taxonomy"
    with (run_dir / "cli-taxonomy.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        rows = {row["accession"]: row for row in reader}
    assert {acc: (row["taxon_source"], row["taxon_match"]) for acc, row in rows.items()} == {
        "SAMN_REFINE": ("ncbi_ani", "refinement"),
        "SAMN_SAME": ("atb", "same_genus_override"),
    }
    run_report = json.loads((run_dir / "run_report.json").read_text(encoding="utf-8"))
    assert run_report["extraction"]["mode"] == "performed"
    assert run_report["extraction"]["taxon_source_counts"] == {
        "ncbi_ani": 1,
        "atb": 1,
        "submitted": 0,
    }


def _prepare_empty_extracted_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: list[dict[str, str]] | None = None,
) -> Path:
    extracted_metadata = tmp_path / "custom_metadata.tsv"
    rows = ["\t".join(record.get(column, "") for column in COLUMNS) for record in records or []]
    extracted_metadata.write_text("\n".join(("\t".join(COLUMNS), *rows)) + "\n", encoding="utf-8")
    biosample_manifest_path = invocation_module.DEFAULT_BIOSAMPLE_MANIFEST_PATH
    bioproject_manifest_path = invocation_module.DEFAULT_BIOPROJECT_MANIFEST_PATH
    biosample_manifest = SnapshotManifest.load(biosample_manifest_path)
    bioproject_manifest = SnapshotManifest.load(bioproject_manifest_path)
    ExtractedMetadataProvenance(
        biosample_snapshot_id=biosample_manifest.snapshot_id,
        biosample_manifest_sha256=sha256_file(biosample_manifest_path),
        bioproject_snapshot_id=bioproject_manifest.snapshot_id,
        bioproject_manifest_sha256=sha256_file(bioproject_manifest_path),
        extracted_metadata_sha256=sha256_file(extracted_metadata),
    ).write(provenance_path_for(extracted_metadata))
    return extracted_metadata
