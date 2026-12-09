from __future__ import annotations

import dataclasses
import gzip
from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest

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
def filter_sequence_accessions(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("filter_sequence_accessions")


def _write_report(path: Path, rows: list[list[str]]) -> Path:
    path.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _read_gz(path: Path) -> str:
    return gzip.decompress(path.read_bytes()).decode("utf-8")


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

    assert sorted(path.name for path in tmp_path.glob("*.tsv.gz")) == [
        "refseq_assemblies.tsv.gz",
        "sra_bioprojects.tsv.gz",
        "sra_runs.tsv.gz",
    ]
    assert (
        _read_gz(tmp_path / "sra_runs.tsv.gz")
        == "accession\tsra_run_accessions\nSAMEA1\tERR000001\n"
    )
    assert _read_gz(tmp_path / "sra_bioprojects.tsv.gz") == (
        "accession\tsra_bioproject_accessions\nSAMEA1\tPRJEB1,PRJEB2\n"
    )


def test_main_filters_with_id_lists_union_registered_atb_scope(
    filter_sequence_accessions: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    id_lists_dir = tmp_path / "id_lists"
    id_lists_dir.mkdir()
    _write_report(
        id_lists_dir / "ecoli.tsv",
        [
            ["accession", "taxid", "organism"],
            ["SAMN_NCBI", "562", "Escherichia coli"],
        ],
    )

    atb_path = tmp_path / "atb_2025-05.tsv.gz"
    atb_text = (
        "accession\tatb_species\tatb_hq\n"
        "SAMN_ATB_REG\tEnterococcus_B faecium\tfalse\n"
        "SAMN_ATB_UNREG\tSalmonella enterica\ttrue\n"
    )
    atb_path.write_bytes(gzip.compress(atb_text.encode("utf-8")))

    sra_snapshot = _write_report(
        tmp_path / "SRA_Accessions.tab",
        [
            _SRA_COLUMNS,
            ["ERR1", "RUN", "live", "public", "1", "SAMN_NCBI", "-", "PRJEB1"],
            ["ERR2", "RUN", "live", "public", "1", "SAMN_ATB_REG", "-", "PRJEB2"],
            ["ERR3", "RUN", "live", "public", "1", "SAMN_ATB_UNREG", "-", "PRJEB3"],
        ],
    )
    genbank_snapshot = _write_report(
        tmp_path / "assembly_summary_genbank.txt",
        [
            ["#" + _ASSEMBLY_COLUMNS[0], *_ASSEMBLY_COLUMNS[1:]],
            ["GCA_000000001.1", "latest", "SAMN_ATB_REG", "PRJNA1"],
            ["GCA_000000002.1", "latest", "SAMN_ATB_UNREG", "PRJNA2"],
        ],
    )
    refseq_snapshot = _write_report(
        tmp_path / "assembly_summary_refseq.txt",
        [
            ["#" + _ASSEMBLY_COLUMNS[0], *_ASSEMBLY_COLUMNS[1:]],
            ["GCF_000000001.1", "latest", "SAMN_NCBI", "PRJNA224116"],
        ],
    )

    output_dir = tmp_path / "sequence_accessions"
    manifests_dir = tmp_path / "manifests"
    reports = {
        key: dataclasses.replace(report, manifest_path=manifests_dir / f"{key}.yaml")
        for key, report in filter_sequence_accessions.BULK_REPORTS.items()
    }
    monkeypatch.setattr(filter_sequence_accessions, "DEFAULT_ATB_METADATA", atb_path)
    monkeypatch.setattr(filter_sequence_accessions, "ID_LISTS_DIR", id_lists_dir)
    monkeypatch.setattr(filter_sequence_accessions, "SEQUENCE_ACCESSIONS_DIR", output_dir)
    monkeypatch.setattr(filter_sequence_accessions, "DEFAULT_SRA_SNAPSHOT_PATH", sra_snapshot)
    monkeypatch.setattr(
        filter_sequence_accessions, "DEFAULT_GENBANK_ASSEMBLY_SNAPSHOT_PATH", genbank_snapshot
    )
    monkeypatch.setattr(
        filter_sequence_accessions, "DEFAULT_REFSEQ_ASSEMBLY_SNAPSHOT_PATH", refseq_snapshot
    )
    monkeypatch.setattr(filter_sequence_accessions, "BULK_REPORTS", reports)

    assert filter_sequence_accessions.main() == 0

    assert _read_gz(output_dir / "sra_runs.tsv.gz") == (
        "accession\tsra_run_accessions\nSAMN_ATB_REG\tERR2\nSAMN_NCBI\tERR1\n"
    )
    assert _read_gz(output_dir / "genbank_assemblies.tsv.gz") == (
        "accession\tgenbank_assembly_accessions\nSAMN_ATB_REG\tGCA_000000001.1\n"
    )
    assert _read_gz(output_dir / "refseq_assemblies.tsv.gz") == (
        "accession\trefseq_assembly_accessions\nSAMN_NCBI\tGCF_000000001.1\n"
    )
