from __future__ import annotations

import dataclasses
import gzip
import importlib.util
import sys
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "filter_sequence_accessions.py"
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
_ASSEMBLY_COLUMNS = ["assembly_accession", "version_status", "biosample", "bioproject"]


@pytest.fixture(scope="module")
def filter_sequence_accessions() -> ModuleType:
    spec = importlib.util.spec_from_file_location("filter_sequence_accessions", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Needed so dataclasses in the script can resolve annotations.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_report(path: Path, rows: list[list[str]]) -> Path:
    path.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_sra_filter_keeps_rows_after_a_field_opening_with_a_quote(
    filter_sequence_accessions: ModuleType,
    tmp_path: Path,
) -> None:
    live_run = ["RUN", "live", "public", "1"]
    snapshot_path = _write_report(
        tmp_path / "SRA_Accessions.tab",
        [
            [_SRA_COLUMNS[0], "Center", *_SRA_COLUMNS[1:]],
            ["ERR000001", '"Laboratory of Molecular Medicine', *live_run, "SAMEA1", "-", "-"],
            ["ERR000002", "Center B", *live_run, "SAMEA2", "-", "-"],
        ],
    )

    result = filter_sequence_accessions._filter_sra(snapshot_path, {"SAMEA1", "SAMEA2"}, True)

    assert result.accepted_rows == 2
    assert result.sequence_accessions_by_biosample == {
        "SAMEA1": {"ERR000001"},
        "SAMEA2": {"ERR000002"},
    }


def test_assembly_filter_keeps_rows_after_a_field_opening_with_a_quote(
    filter_sequence_accessions: ModuleType,
    tmp_path: Path,
) -> None:
    snapshot_path = _write_report(
        tmp_path / "assembly_summary_genbank.txt",
        [
            ["# comment line"],
            ["#" + _ASSEMBLY_COLUMNS[0], "submitter", *_ASSEMBLY_COLUMNS[1:]],
            ["GCA_000000001.1", '"Laboratory of Molecular Medicine', "latest", "SAMEA1", "na"],
            ["GCA_000000002.1", "Submitter B", "latest", "SAMEA2", "na"],
        ],
    )

    result = filter_sequence_accessions._filter_assembly(snapshot_path, {"SAMEA1", "SAMEA2"}, True)

    assert result.accepted_rows == 2
    assert result.sequence_accessions_by_biosample == {
        "SAMEA1": {"GCA_000000001.1"},
        "SAMEA2": {"GCA_000000002.1"},
    }


def test_sra_filter_takes_projects_from_run_and_experiment_rows(
    filter_sequence_accessions: ModuleType,
    tmp_path: Path,
) -> None:
    snapshot_path = _write_report(
        tmp_path / "SRA_Accessions.tab",
        [
            _SRA_COLUMNS,
            ["ERR000001", "RUN", "live", "public", "1", "SAMEA1", "-", "PRJEB100"],
            ["ERX000001", "EXPERIMENT", "live", "public", "0", "SAMEA1", "-", "PRJEB200"],
            ["ERX000002", "EXPERIMENT", "suppressed", "public", "0", "SAMEA2", "-", "PRJEB300"],
            ["ERS000001", "SAMPLE", "live", "public", "1", "SAMEA2", "-", "PRJEB400"],
            ["ERR000002", "RUN", "live", "public", "1", "SAMEA2", "-", "-"],
            ["ERR000003", "RUN", "live", "public", "1", "SAMEA2", "-", "PRJEB"],
            ["ERR000004", "RUN", "live", "public", "1", "SAMEA9", "-", "PRJEB500"],
            # truncated row
            ["ERR000005", "RUN", "live", "public", "1", "SAMEA1"],
        ],
    )

    result = filter_sequence_accessions._filter_sra(snapshot_path, {"SAMEA1", "SAMEA2"}, True)

    assert result.bioprojects.accessions_by_biosample == {
        "SAMEA1": {"PRJEB100", "PRJEB200"},
        "SAMEA2": {"PRJEB300"},
    }
    assert result.bioprojects.rows_by_category == {
        "RUN/live": 1,
        "EXPERIMENT/live": 1,
        "EXPERIMENT/suppressed": 1,
    }
    assert result.bioprojects.malformed_values == 1
    assert result.sequence_accessions_by_biosample == {
        "SAMEA1": {"ERR000001"},
        "SAMEA2": {"ERR000002", "ERR000003"},
    }


def test_assembly_filter_takes_projects_only_where_configured(
    filter_sequence_accessions: ModuleType,
    tmp_path: Path,
) -> None:
    snapshot_path = _write_report(
        tmp_path / "assembly_summary_genbank.txt",
        [
            ["#" + _ASSEMBLY_COLUMNS[0], *_ASSEMBLY_COLUMNS[1:]],
            ["GCA_000000001.1", "latest", "SAMEA1", "PRJNA100"],
            ["GCA_000000002.1", "suppressed", "SAMEA1", "PRJNA200"],
            ["GCA_000000003.1", "latest", "SAMEA2", "na"],
        ],
    )

    reports = filter_sequence_accessions.BULK_REPORTS
    genbank = reports["genbank"].filter_report(snapshot_path, {"SAMEA1", "SAMEA2"}, True)
    refseq = reports["refseq"].filter_report(snapshot_path, {"SAMEA1", "SAMEA2"}, False)

    assert genbank.bioprojects.accessions_by_biosample == {"SAMEA1": {"PRJNA100"}}
    assert genbank.bioprojects.rows_by_category == {"latest": 1}
    assert reports["genbank"].bioproject_table == (
        "genbank_bioprojects.tsv.gz",
        "genbank_bioproject_accessions",
    )
    assert reports["refseq"].bioproject_table is None
    assert refseq.bioprojects.accessions_by_biosample == {}
    assert refseq.sequence_accessions_by_biosample == genbank.sequence_accessions_by_biosample


def test_write_outputs_writes_a_project_intermediate_only_where_configured(
    filter_sequence_accessions: ModuleType,
    tmp_path: Path,
) -> None:
    sra_snapshot = _write_report(
        tmp_path / "SRA_Accessions.tab",
        [
            _SRA_COLUMNS,
            ["ERR000001", "RUN", "live", "public", "1", "SAMEA1", "-", "PRJEB2"],
            ["ERX000001", "EXPERIMENT", "live", "public", "-", "SAMEA1", "-", "PRJEB1"],
        ],
    )
    refseq_snapshot = _write_report(
        tmp_path / "assembly_summary_refseq.txt",
        [
            ["#" + _ASSEMBLY_COLUMNS[0], *_ASSEMBLY_COLUMNS[1:]],
            ["GCF_000000001.1", "latest", "SAMEA1", "PRJNA224116"],
        ],
    )

    for key, snapshot_path in (("sra", sra_snapshot), ("refseq", refseq_snapshot)):
        filter_sequence_accessions._write_outputs(
            report=dataclasses.replace(
                filter_sequence_accessions.BULK_REPORTS[key],
                manifest_path=tmp_path / f"{key}.yaml",
            ),
            snapshot_path=snapshot_path,
            output_dir=tmp_path,
            retrieved_on=date(2026, 8, 9),
            biosample_accessions={"SAMEA1"},
        )

    def read(name: str) -> str:
        return gzip.decompress((tmp_path / name).read_bytes()).decode("utf-8")

    assert sorted(path.name for path in tmp_path.glob("*.tsv.gz")) == [
        "refseq_assemblies.tsv.gz",
        "sra_bioprojects.tsv.gz",
        "sra_runs.tsv.gz",
    ]
    assert read("sra_runs.tsv.gz") == "accession\tsra_run_accessions\nSAMEA1\tERR000001\n"
    assert read("sra_bioprojects.tsv.gz") == (
        "accession\tsra_bioproject_accessions\nSAMEA1\tPRJEB1,PRJEB2\n"
    )
