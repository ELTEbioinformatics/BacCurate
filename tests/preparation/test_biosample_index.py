from __future__ import annotations

import csv
import gzip
from datetime import date, timedelta
from pathlib import Path

import pytest

from baccurate.preparation import biosample_index
from baccurate.preparation.cli import main
from baccurate.provenance.snapshot_manifest import SnapshotManifest

_MANIFEST_DATES = {
    "biosample": date(2026, 7, 9),
    "sra": date(2026, 7, 10),
    "genbank": date(2026, 7, 10),
    "refseq": date(2026, 7, 10),
    "atb": date(2025, 5, 1),
}


def _write_gz_tsv(path: Path, rows: list[list[str]]) -> Path:
    text = "".join("\t".join(row) + "\n" for row in rows)
    path.write_bytes(gzip.compress(text.encode("utf-8")))
    return path


def _cli_args(tmp_path: Path, **manifest_dates: date) -> list[str]:
    id_lists_dir = tmp_path / "id_lists"
    id_lists_dir.mkdir(exist_ok=True)
    (id_lists_dir / "summary.tsv").write_text(
        "taxon_key\trun_date\ttaxids\tsnapshot_file\trows\tstatus\tsha256\n"
        f"ecoli\t2026-07-09\t562 620\tbiosample.xml.gz\t4\tok\t{'0' * 64}\n",
        encoding="utf-8",
    )
    (id_lists_dir / "ecoli.tsv").write_text(
        "accession\ttaxid\torganism\n"
        + "".join(
            f"{accession}\t562\tEscherichia coli\n"
            for accession in (
                "SAMN_NCBI_ONLY",
                "SAMN_BOTH_REG",
                "SAMN_BOTH_OUT",
                "SAMN_BOTH_UNKNOWN",
            )
        ),
        encoding="utf-8",
    )
    atb_path = _write_gz_tsv(
        tmp_path / "atb.tsv.gz",
        [
            ["accession", "atb_species", "atb_hq"],
            ["SAMN_BOTH_REG", "Escherichia coli", "true"],
            ["SAMN_BOTH_OUT", "Salmonella enterica", "false"],
            ["SAMN_BOTH_UNKNOWN", "unknown", "false"],
            ["SAMN_ATB_ONLY_REG", "Klebsiella variicola", "true"],
            ["SAMN_ATB_ONLY_UNREG", "Salmonella enterica", "true"],
        ],
    )

    sequence_accessions_dir = tmp_path / "sequence_accessions"
    sequence_accessions_dir.mkdir(exist_ok=True)
    sequence_rows = {
        "sra_runs.tsv.gz": [["SAMN_BOTH_REG", "SRR1,SRR2"]],
        "sra_bioprojects.tsv.gz": [["SAMN_BOTH_REG", "PRJNA1"]],
    }
    for filename, column in biosample_index.SEQUENCE_ACCESSION_INTERMEDIATES:
        _write_gz_tsv(
            sequence_accessions_dir / filename,
            [["accession", column], *sequence_rows.get(filename, [])],
        )

    args = [
        "index",
        "--id-lists-dir",
        str(id_lists_dir),
        "--atb-path",
        str(atb_path),
        "--sequence-accessions-dir",
        str(sequence_accessions_dir),
        "--output",
        str(tmp_path / "out" / "biosample_index.tsv.gz"),
    ]
    for source, retrieved_on in (_MANIFEST_DATES | manifest_dates).items():
        manifest_path = tmp_path / f"{source}.yaml"
        SnapshotManifest(
            snapshot_id=f"test-{source}",
            provider="test",
            retrieved_on=retrieved_on,
            file={"name": f"{source}.dat", "sha256": "0" * 64},
        ).write(manifest_path)
        args += [f"--{source}-manifest-path", str(manifest_path)]
    return args


def test_cli_unifies_taxonomy_and_registered_atb_scope(tmp_path: Path) -> None:
    assert main(_cli_args(tmp_path)) == 0

    out = tmp_path / "out"
    with gzip.open(out / "biosample_index.tsv.gz", "rt", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    columns = biosample_index.COLUMNS
    assert list(rows[0]) == columns
    ecoli = {"taxon_biosample": "ecoli", "taxid": "562", "organism_value": "Escherichia coli"}
    in_atb = {"in_atb": "true"}
    expected = {
        "SAMN_NCBI_ONLY": ecoli | {"in_atb": "false"},
        "SAMN_BOTH_REG": ecoli
        | in_atb
        | {
            "atb_species": "Escherichia coli",
            "atb_hq": "true",
            "sra_run_accessions": "SRR1,SRR2",
            "sra_bioproject_accessions": "PRJNA1",
        },
        "SAMN_BOTH_OUT": ecoli | in_atb | {"atb_species": "Salmonella enterica", "atb_hq": "false"},
        "SAMN_BOTH_UNKNOWN": ecoli | in_atb | {"atb_hq": "false"},
        "SAMN_ATB_ONLY_REG": in_atb | {"atb_species": "Klebsiella variicola", "atb_hq": "true"},
    }
    assert {row["accession"]: row for row in rows} == {
        accession: dict.fromkeys(columns, "NA") | {"accession": accession} | fields
        for accession, fields in expected.items()
    }
    assert (out / "prepare_index.log").is_file()


def test_cli_replaces_the_previous_index_without_a_backup(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "biosample_index.tsv.gz").write_bytes(b"previous")

    assert main(_cli_args(tmp_path)) == 0

    assert (out / "biosample_index.tsv.gz").read_bytes() != b"previous"
    assert sorted(path.name for path in out.iterdir()) == [
        "biosample_index.tsv.gz",
        "prepare_index.log",
    ]


@pytest.mark.parametrize("source", ["sra", "genbank", "refseq"])
def test_cli_keeps_the_previous_index_when_a_report_predates_biosample(
    tmp_path: Path, source: str
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "biosample_index.tsv.gz").write_bytes(b"previous")
    predating = _MANIFEST_DATES["biosample"] - timedelta(days=1)

    assert main(_cli_args(tmp_path, **{source: predating})) == 1

    assert (out / "biosample_index.tsv.gz").read_bytes() == b"previous"
    assert "predates BioSample" in (out / "prepare_index.log").read_text(encoding="utf-8")
