from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from baccurate.preparation import sequence_accessions
from baccurate.preparation.cli import main
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotManifest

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


def _write_report(path: Path, rows: list[list[str]]) -> Path:
    path.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _read_gz(path: Path) -> str:
    return gzip.decompress(path.read_bytes()).decode("utf-8")


def test_sra_filter_keeps_rows_after_a_field_opening_with_a_quote(tmp_path: Path) -> None:
    live_run = ["RUN", "live", "public", "1"]
    snapshot_path = _write_report(
        tmp_path / "SRA_Accessions.tab",
        [
            [_SRA_COLUMNS[0], "Center", *_SRA_COLUMNS[1:]],
            ["ERR000001", '"Laboratory of Molecular Medicine', *live_run, "SAMEA1", "-", "-"],
            ["ERR000002", "Center B", *live_run, "SAMEA2", "-", "-"],
        ],
    )

    result = sequence_accessions._filter_sra(snapshot_path, {"SAMEA1", "SAMEA2"}, True)

    assert result.accepted_rows == 2
    assert result.sequence_accessions_by_biosample == {
        "SAMEA1": {"ERR000001"},
        "SAMEA2": {"ERR000002"},
    }


def test_assembly_filter_keeps_rows_after_a_field_opening_with_a_quote(tmp_path: Path) -> None:
    snapshot_path = _write_report(
        tmp_path / "assembly_summary_genbank.txt",
        [
            ["# comment line"],
            [_ASSEMBLY_HEADER[0], "submitter", *_ASSEMBLY_HEADER[1:]],
            ["GCA_000000001.1", '"Laboratory of Molecular Medicine', "latest", "SAMEA1", "na"],
            ["GCA_000000002.1", "Submitter B", "latest", "SAMEA2", "na"],
        ],
    )

    result = sequence_accessions._filter_assembly(snapshot_path, {"SAMEA1", "SAMEA2"}, True)

    assert result.accepted_rows == 2
    assert result.sequence_accessions_by_biosample == {
        "SAMEA1": {"GCA_000000001.1"},
        "SAMEA2": {"GCA_000000002.1"},
    }


def test_sra_filter_takes_projects_from_run_and_experiment_rows(tmp_path: Path) -> None:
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

    result = sequence_accessions._filter_sra(snapshot_path, {"SAMEA1", "SAMEA2"}, True)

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


def test_assembly_filter_takes_projects_only_when_asked(tmp_path: Path) -> None:
    snapshot_path = _write_report(
        tmp_path / "assembly_summary_genbank.txt",
        [
            _ASSEMBLY_HEADER,
            ["GCA_000000001.1", "latest", "SAMEA1", "PRJNA100"],
            ["GCA_000000002.1", "suppressed", "SAMEA1", "PRJNA200"],
            ["GCA_000000003.1", "latest", "SAMEA2", "na"],
        ],
    )

    with_projects = sequence_accessions._filter_assembly(snapshot_path, {"SAMEA1", "SAMEA2"}, True)
    without = sequence_accessions._filter_assembly(snapshot_path, {"SAMEA1", "SAMEA2"}, False)

    assert with_projects.bioprojects.accessions_by_biosample == {"SAMEA1": {"PRJNA100"}}
    assert with_projects.bioprojects.rows_by_category == {"latest": 1}
    assert without.bioprojects.accessions_by_biosample == {}
    assert (
        without.sequence_accessions_by_biosample == with_projects.sequence_accessions_by_biosample
    )


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Path]:
    id_lists_dir = tmp_path / "id_lists"
    id_lists_dir.mkdir()
    _write_report(
        id_lists_dir / "ecoli.tsv",
        [["accession", "taxid", "organism"], ["SAMN_NCBI", "562", "Escherichia coli"]],
    )
    _write_report(id_lists_dir / "summary.tsv", [["taxon_key", "rows"], ["ecoli", "1"]])
    atb_path = tmp_path / "atb.tsv.gz"
    atb_path.write_bytes(
        gzip.compress(
            b"accession\tatb_species\tatb_hq\n"
            b"SAMN_ATB_REG\tEnterococcus_B faecium\tfalse\n"
            b"SAMN_ATB_UNREG\tSalmonella enterica\ttrue\n"
        )
    )
    return {
        "id_lists_dir": id_lists_dir,
        "atb": atb_path,
        "sra": _write_report(
            tmp_path / "SRA_Accessions.tab",
            [
                _SRA_COLUMNS,
                ["ERR1", "RUN", "live", "public", "1", "SAMN_NCBI", "-", "PRJEB1"],
                ["ERX1", "EXPERIMENT", "live", "public", "-", "SAMN_NCBI", "-", "PRJEB0"],
                ["ERR2", "RUN", "live", "public", "1", "SAMN_ATB_REG", "-", "PRJEB2"],
                ["ERR3", "RUN", "live", "public", "1", "SAMN_ATB_UNREG", "-", "PRJEB3"],
            ],
        ),
        "genbank": _write_report(
            tmp_path / "assembly_summary_genbank.txt",
            [
                _ASSEMBLY_HEADER,
                ["GCA_000000001.1", "latest", "SAMN_ATB_REG", "PRJNA1"],
                ["GCA_000000002.1", "latest", "SAMN_ATB_UNREG", "PRJNA2"],
            ],
        ),
        "refseq": _write_report(
            tmp_path / "assembly_summary_refseq.txt",
            [_ASSEMBLY_HEADER, ["GCF_000000001.1", "latest", "SAMN_NCBI", "PRJNA224116"]],
        ),
    }


def _output_names(keys: list[str]) -> list[str]:
    names = []
    for key in keys:
        report = sequence_accessions.BULK_REPORTS[key]
        names.append(report.sequence_table[0])
        if report.bioproject_table:
            names.append(report.bioproject_table[0])
    return sorted(names)


def _cli_args(inputs: dict[str, Path], out: Path) -> list[str]:
    args = [
        "accessions",
        "--id-lists-dir",
        str(inputs["id_lists_dir"]),
        "--atb",
        str(inputs["atb"]),
        "--output-dir",
        str(out / "sequence_accessions"),
    ]
    for key in sequence_accessions.BULK_REPORTS:
        args += [f"--{key}-snapshot", str(inputs[key])]
        args += [f"--{key}-manifest-path", str(out / "manifests" / f"{key}.yaml")]
    return args


def test_cli_filters_every_report_by_id_lists_and_registered_atb_scope(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    out = tmp_path / "out"

    assert main(_cli_args(inputs, out)) == 0

    output_dir = out / "sequence_accessions"
    assert sorted(path.name for path in output_dir.iterdir()) == _output_names(
        list(sequence_accessions.BULK_REPORTS)
    )
    assert _read_gz(output_dir / "sra_runs.tsv.gz") == (
        "accession\tsra_run_accessions\nSAMN_ATB_REG\tERR2\nSAMN_NCBI\tERR1\n"
    )
    assert _read_gz(output_dir / "sra_bioprojects.tsv.gz") == (
        "accession\tsra_bioproject_accessions\nSAMN_ATB_REG\tPRJEB2\nSAMN_NCBI\tPRJEB0,PRJEB1\n"
    )
    assert _read_gz(output_dir / "genbank_assemblies.tsv.gz") == (
        "accession\tgenbank_assembly_accessions\nSAMN_ATB_REG\tGCA_000000001.1\n"
    )
    assert _read_gz(output_dir / "refseq_assemblies.tsv.gz") == (
        "accession\trefseq_assembly_accessions\nSAMN_NCBI\tGCF_000000001.1\n"
    )
    for key in sequence_accessions.BULK_REPORTS:
        manifest = SnapshotManifest.load(out / "manifests" / f"{key}.yaml")
        assert manifest.file.name == inputs[key].name
        assert manifest.file.sha256 == sha256_file(inputs[key])
    assert (out / "prepare_accessions.log").is_file()


def test_cli_reads_and_writes_only_the_selected_reports(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    out = tmp_path / "out"
    inputs["genbank"].unlink()

    assert main([*_cli_args(inputs, out), "--reports", "sra", "refseq"]) == 0

    assert sorted(path.name for path in (out / "sequence_accessions").iterdir()) == _output_names(
        ["sra", "refseq"]
    )
    assert sorted(path.name for path in (out / "manifests").iterdir()) == [
        "refseq.yaml",
        "sra.yaml",
    ]


def test_cli_keeps_the_previous_outputs_of_a_report_that_fails(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    out = tmp_path / "out"
    assert main(_cli_args(inputs, out)) == 0
    genbank_outputs = [
        *(out / "sequence_accessions" / name for name in _output_names(["genbank"])),
        out / "manifests" / "genbank.yaml",
    ]
    previous = [path.read_bytes() for path in genbank_outputs]
    _write_report(inputs["genbank"], [["# no header row"]])

    assert main([*_cli_args(inputs, out), "--reports", "genbank"]) == 1

    assert [path.read_bytes() for path in genbank_outputs] == previous
    assert not any(path.name.endswith(".tmp") for path in out.rglob("*"))
