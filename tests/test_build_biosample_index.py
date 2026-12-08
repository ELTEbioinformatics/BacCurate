from __future__ import annotations

import csv
import gzip
from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest

from baccurate.provenance.snapshot_manifest import SnapshotManifest

_MANIFEST_DATES = {
    "biosample": date(2026, 7, 9),
    "sra": date(2026, 7, 10),
    "genbank": date(2026, 7, 10),
    "refseq": date(2026, 7, 10),
    "atb": date(2025, 5, 1),
}


@pytest.fixture(scope="module")
def build_biosample_index(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("build_biosample_index")


def _write_gz_tsv(path: Path, rows: list[list[str]]) -> Path:
    text = "".join("\t".join(row) + "\n" for row in rows)
    path.write_bytes(gzip.compress(text.encode("utf-8")))
    return path


def _run(
    module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **manifest_dates: date,
) -> Path:
    id_lists_dir = tmp_path / "id_lists"
    id_lists_dir.mkdir()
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

    seq_dir = tmp_path / "sequence_accessions"
    seq_dir.mkdir()
    seq_rows = {
        "sra_runs.tsv.gz": [["SAMN_BOTH_REG", "SRR1,SRR2"]],
        "sra_bioprojects.tsv.gz": [["SAMN_BOTH_REG", "PRJNA1"]],
    }
    for filename, column in module.SEQUENCE_ACCESSION_INTERMEDIATES:
        _write_gz_tsv(seq_dir / filename, [["accession", column], *seq_rows.get(filename, [])])
    monkeypatch.setattr(module, "SEQUENCE_ACCESSIONS_DIR", seq_dir)

    output = tmp_path / "out" / "biosample_index.tsv.gz"
    args = [
        "--id-lists-dir",
        str(id_lists_dir),
        "--atb-path",
        str(atb_path),
        "--output",
        str(output),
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

    assert module.main(args) == 0
    return output


def test_build_biosample_index_unifies_taxonomy_and_registered_atb_scope(
    build_biosample_index: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = _run(build_biosample_index, tmp_path, monkeypatch)

    with gzip.open(output, "rt", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    columns = build_biosample_index.COLUMNS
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


def test_build_biosample_index_rejects_ncbi_bulk_report_predating_biosample(
    build_biosample_index: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match=r"SRA metadata reference date .* predates BioSample"):
        _run(build_biosample_index, tmp_path, monkeypatch, sra=date(2026, 7, 1))
