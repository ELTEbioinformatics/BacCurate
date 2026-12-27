"""Extracted metadata validation at the dataset streaming boundary."""

from pathlib import Path

import pytest

from baccurate.extraction.sra_runs import SRA_RUN_COLUMNS
from baccurate.extraction.tables import COLUMNS
from baccurate.extraction.taxon_assignment import TAXON_COLUMNS
from baccurate.provenance.extracted_metadata import ExtractedMetadataError
from baccurate.run.dataset_builder import DatasetBuilder, DatasetBuildRequest
from baccurate.targets import StandardizationTarget


def _build_date_only(
    builder: DatasetBuilder,
    files,
    taxon_registry,
    tmp_path: Path,
) -> None:
    builder.build(
        DatasetBuildRequest(
            extracted_metadata=files.extracted_metadata_path,
            biosample_manifest_path=files.biosample_manifest_path,
            bioproject_manifest_path=files.bioproject_manifest_path,
            requested_taxa=("ecoli",),
            requested_targets=(StandardizationTarget.DATE,),
            final_destination=tmp_path / "standardized.tsv",
            taxon_registry=taxon_registry,
            disable_progress=True,
        )
    )


def test_dataset_builder_rejects_changed_extracted_metadata_before_streaming(
    tmp_path: Path,
    extracted_metadata_files,
    fixture_dataset_builder: DatasetBuilder,
    fixture_taxon_registry,
) -> None:
    files = extracted_metadata_files
    files.extracted_metadata_path.write_text("invalid extracted metadata\n", encoding="utf-8")

    with pytest.raises(ExtractedMetadataError, match="Extracted metadata checksum mismatch"):
        _build_date_only(fixture_dataset_builder, files, fixture_taxon_registry, tmp_path)


@pytest.mark.parametrize("missing", [("taxon_key", *TAXON_COLUMNS), SRA_RUN_COLUMNS])
def test_dataset_builder_rejects_missing_columns(
    tmp_path: Path,
    extracted_metadata_files,
    fixture_dataset_builder: DatasetBuilder,
    fixture_taxon_registry,
    missing: tuple[str, ...],
) -> None:
    files = extracted_metadata_files
    files.replace_contents("\t".join(c for c in COLUMNS if c not in missing) + "\n")

    with pytest.raises(ValueError, match=f"missing required columns: {', '.join(missing)}$"):
        _build_date_only(fixture_dataset_builder, files, fixture_taxon_registry, tmp_path)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"taxon_key": "retired"}, "invalid taxon_key"),
        ({"taxon": "Renamed taxon"}, "invalid taxon:"),
        ({"taxon": "", "taxon_match": "unlisted_taxon"}, "no taxon"),
        ({"in_atb": "maybe"}, "in_atb"),
        ({"taxon_source": " "}, "taxon_source"),
        ({"taxon_match": "both_agree"}, "taxon_match"),
        ({"taxon_source": "ncbi_ani"}, "species columns give 'atb'"),
        ({"taxon_match": "not_checked"}, "contradictory"),
        ({"sra_platforms": "ILLUMINA"}, "sra_platforms: 1"),
        ({"sra_library_strategies": ""}, "sra_library_strategies: 0"),
    ],
)
def test_dataset_builder_rejects_invalid_values(
    tmp_path: Path,
    make_extracted_metadata_files,
    fixture_dataset_builder: DatasetBuilder,
    fixture_taxon_registry,
    values: dict[str, str],
    message: str,
) -> None:
    record = {
        "accession": "SAMN_INVALID",
        "taxon_key": "ecoli",
        "taxon": "Escherichia coli",
        "in_atb": "true",
        "atb_species": "Escherichia coli",
        "taxon_source": "atb",
        "taxon_match": "agree",
        "sra_run_accessions": "SRR1||SRR2",
        "sra_library_strategies": "WGS||WGS",
        "sra_platforms": "ILLUMINA||ILLUMINA",
        **values,
    }
    files = make_extracted_metadata_files("invalid-values", [record])

    with pytest.raises(ValueError, match=f"SAMN_INVALID.*{message}"):
        _build_date_only(fixture_dataset_builder, files, fixture_taxon_registry, tmp_path)
