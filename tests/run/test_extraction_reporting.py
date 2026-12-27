"""Run-report contracts for performed and reused extraction."""

import json
from collections import Counter
from datetime import date
from pathlib import Path

import pytest
import yaml

from baccurate.extraction.extract import ExtractionReport
from baccurate.extraction.sra_runs import SRA_RUN_COLUMNS, SraRunCounts
from baccurate.extraction.taxon_assignment import TaxonSource
from baccurate.extraction.taxonomy import TaxonMatch
from baccurate.extraction.xml import SelectionCounters
from baccurate.run.outputs import RunOutputs
from baccurate.run.report import (
    INDEX_SNAPSHOT_MANIFESTS,
    RunContext,
    RunReport,
)
from tests.conftest import SUBMITTED_ECOLI


def _expected_index_snapshot_provenance() -> dict[str, dict[str, str]]:
    """Load expected snapshot provenance from raw YAML, bypassing the report code path."""
    expected = {}
    for name, (_, path) in INDEX_SNAPSHOT_MANIFESTS.items():
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        expected[name] = {
            "snapshot_id": manifest["snapshot_id"],
            # Mirror the fallback in SnapshotManifest.metadata_reference_date.
            "metadata_reference_date": str(manifest["snapshot_as_of"] or manifest["retrieved_on"]),
        }
    return expected


def _run_report_for_extraction(
    tmp_path: Path,
    *,
    run_name: str,
    extracted_metadata: Path,
) -> tuple[RunOutputs, RunReport]:
    outputs = RunOutputs.plan(
        output_dir=tmp_path,
        run_name=run_name,
        output_file=None,
        include_isolation_source=False,
    )
    outputs.initialize()
    return outputs, RunReport(
        outputs,
        RunContext(
            requested_taxa=("ecoli",),
            requested_standardization_targets=("date",),
            extracted_metadata=extracted_metadata,
            options={},
            configuration_paths=(),
            skip_llm=True,
            model_identifiers={},
        ),
    )


def test_performed_extraction_report_publishes_mode_paths_and_paired_provenance(
    tmp_path: Path,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    extracted_metadata = tmp_path / "extracted.tsv"
    outputs, run_report = _run_report_for_extraction(
        tmp_path,
        run_name="performed-extraction",
        extracted_metadata=extracted_metadata,
    )
    run_report.begin_performed_extraction(
        biosample_input_path=snapshots.biosample_snapshot_path,
        bioproject_input_path=snapshots.bioproject_snapshot_path,
        extracted_metadata_path=extracted_metadata,
        biosample_manifest_path=snapshots.biosample_manifest_path,
        bioproject_manifest_path=snapshots.bioproject_manifest_path,
    )
    pending = json.loads(outputs.run_report.read_text(encoding="utf-8"))
    assert "dropped_unlisted_count" not in pending["extraction"]
    assert "taxon_source_counts" not in pending["extraction"]
    run_report.record_performed_extraction(
        ExtractionReport(
            snapshot_paths=(
                snapshots.biosample_snapshot_path,
                snapshots.bioproject_snapshot_path,
            ),
            extracted_metadata_path=extracted_metadata,
            extracted_record_count=0,
            counters=SelectionCounters(),
            automatic_rejection_counts={},
            unreviewed_count=0,
            uncertain_count=0,
            review_worklist_paths={},
            biosample_snapshot_id="biosample-test",
            bioproject_snapshot_id="bioproject-test",
            metadata_reference_date=date(2026, 7, 19),
            extracted_metadata_provenance_path=tmp_path / "extracted.provenance.yaml",
            dropped_unlisted_count=3,
            taxon_assignment_counts=Counter(
                {
                    (TaxonSource.NCBI_ANI, TaxonMatch.AGREE): 5,
                    (TaxonSource.ATB, TaxonMatch.AGREE): 2,
                    (TaxonSource.ATB, TaxonMatch.UNLISTED_TAXON): 1,
                    (TaxonSource.SUBMITTED, TaxonMatch.NOT_CHECKED): 4,
                }
            ),
            sra_run_counts=SraRunCounts(
                biosamples_by_strategy=Counter({"AMPLICON": 1, "WGS": 2}),
                biosamples_by_platform=Counter({"ILLUMINA": 2, "unknown": 1}),
                unknown_platform_runs=4,
            ),
        ),
        elapsed_seconds=1.0,
    )

    document = json.loads(outputs.run_report.read_text(encoding="utf-8"))
    extraction = document["extraction"]
    assert extraction["mode"] == "performed"
    assert extraction["snapshot_paths"] == [
        str(snapshots.biosample_snapshot_path),
        str(snapshots.bioproject_snapshot_path),
    ]
    assert extraction["extracted_metadata_provenance_path"] == str(
        tmp_path / "extracted.provenance.yaml"
    )
    assert extraction["dropped_unlisted_count"] == 3
    assert extraction["taxon_source_counts"] == {"ncbi_ani": 5, "atb": 3, "submitted": 4}
    no_matches = dict.fromkeys(TaxonMatch, 0)
    assert extraction["taxon_match_counts"] == no_matches | {
        "agree": 7,
        "unlisted_taxon": 1,
        "not_checked": 4,
    }
    assert extraction["taxon_source_match_counts"] == {
        "ncbi_ani": no_matches | {"agree": 5},
        "atb": no_matches | {"agree": 2, "unlisted_taxon": 1},
        "submitted": no_matches | {"not_checked": 4},
    }
    assert extraction["sra_library_strategy_counts"] == {"AMPLICON": 1, "WGS": 2}
    assert extraction["sra_platform_counts"] == {"ILLUMINA": 2, "unknown": 1}
    assert extraction["sra_runs_with_unknown_value"] == {"library_strategy": 0, "platform": 4}
    assert document["provenance"] == _expected_index_snapshot_provenance() | {
        "biosample": {
            "snapshot_id": "biosample-test",
            "metadata_reference_date": "2026-07-19",
        },
        "bioproject": {"snapshot_id": "bioproject-test"},
    }


def test_reused_extraction_report_publishes_mode_and_acquired_snapshot_files(
    tmp_path: Path,
    extracted_metadata_files,
    fixture_taxon_registry,
) -> None:
    files = extracted_metadata_files
    outputs, run_report = _run_report_for_extraction(
        tmp_path,
        run_name="reused-extraction",
        extracted_metadata=files.extracted_metadata_path,
    )

    run_report.record_reused_extraction(
        extracted_metadata_path=files.extracted_metadata_path,
        taxon_registry=fixture_taxon_registry,
        biosample_manifest_path=files.biosample_manifest_path,
        bioproject_manifest_path=files.bioproject_manifest_path,
    )

    document = json.loads(outputs.run_report.read_text(encoding="utf-8"))
    extraction = document["extraction"]
    assert extraction["mode"] == "reused"
    assert extraction["acquired_snapshot_files"] == ["biosample.xml.gz", "bioproject.xml.gz"]
    assert extraction["extracted_metadata_provenance_path"] == str(files.provenance_path)
    assert "dropped_unlisted_count" not in extraction
    assert extraction["extracted_record_count"] == 1
    assert extraction["taxon_source_match_counts"]["atb"]["agree"] == 1
    assert document["provenance"] == _expected_index_snapshot_provenance() | {
        "biosample": {
            "snapshot_id": "fixture-biosample-2026-01-01",
            "metadata_reference_date": "2026-01-01",
        },
        "bioproject": {"snapshot_id": "fixture-bioproject-2026-01-01"},
    }


def test_reused_extraction_report_counts_each_biosample_once_per_sra_value(
    tmp_path: Path,
    make_extracted_metadata_files,
    fixture_taxon_registry,
) -> None:
    sra_values = {
        "MIXED_PLATFORMS": ("SRR1||SRR2", "WGS||WGS", "ILLUMINA||OXFORD_NANOPORE"),
        "SEVERAL_WGS": ("SRR3||SRR4||SRR5", "WGS||WGS||WGS", "ILLUMINA||ILLUMINA||ILLUMINA"),
        "UNKNOWN": ("SRR6||SRR7", "unknown||RNA-Seq", "unknown||unknown"),
        "NO_RUNS": ("", "", ""),
    }
    files = make_extracted_metadata_files(
        "sra-runs",
        [
            {**SUBMITTED_ECOLI, "accession": accession}
            | dict(zip(SRA_RUN_COLUMNS, values, strict=True))
            for accession, values in sra_values.items()
        ],
    )
    outputs, run_report = _run_report_for_extraction(
        tmp_path, run_name="sra-counts", extracted_metadata=files.extracted_metadata_path
    )

    run_report.record_reused_extraction(
        extracted_metadata_path=files.extracted_metadata_path,
        taxon_registry=fixture_taxon_registry,
        biosample_manifest_path=files.biosample_manifest_path,
        bioproject_manifest_path=files.bioproject_manifest_path,
    )

    extraction = json.loads(outputs.run_report.read_text(encoding="utf-8"))["extraction"]
    assert extraction["sra_library_strategy_counts"] == {"WGS": 2, "RNA-Seq": 1, "unknown": 1}
    assert extraction["sra_platform_counts"] == {
        "ILLUMINA": 2,
        "OXFORD_NANOPORE": 1,
        "unknown": 1,
    }
    assert extraction["sra_runs_with_unknown_value"] == {"library_strategy": 1, "platform": 2}


@pytest.mark.parametrize(
    ("original", "replacement", "error_pattern"),
    [
        ("\tsra_platforms\t", "\trenamed\t", "missing required columns: sra_platforms"),
        ("\ttaxon_source\t", "\trenamed\t", "missing required columns: taxon_source"),
        ("\tatb\tagree\t", "\tunknown\tagree\t", "FIXTURE_HUMAN.*taxon_source"),
    ],
)
def test_reused_extraction_report_rejects_invalid_columns(
    tmp_path: Path,
    extracted_metadata_files,
    fixture_taxon_registry,
    original: str,
    replacement: str,
    error_pattern: str,
) -> None:
    files = extracted_metadata_files
    content = files.extracted_metadata_path.read_text(encoding="utf-8")
    files.replace_contents(content.replace(original, replacement))
    _, run_report = _run_report_for_extraction(
        tmp_path,
        run_name="invalid-columns",
        extracted_metadata=files.extracted_metadata_path,
    )

    with pytest.raises(ValueError, match=error_pattern):
        run_report.record_reused_extraction(
            extracted_metadata_path=files.extracted_metadata_path,
            taxon_registry=fixture_taxon_registry,
            biosample_manifest_path=files.biosample_manifest_path,
            bioproject_manifest_path=files.bioproject_manifest_path,
        )
