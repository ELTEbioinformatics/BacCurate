from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from baccurate.taxon_registry.atb_metadata import (
    ATB_METADATA_COLUMNS,
    AtbEntry,
    load_atb_index_data,
)
from baccurate.taxon_registry.registry import load_taxon_registry
from baccurate.taxon_registry.species_label_matching import NA

_HEADER = ["accession", "atb_species", "atb_hq"]


def _write_atb(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    text = "".join("\t".join(row) + "\n" for row in [header, *rows])
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(text.encode("utf-8")))
    else:
        path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("filename", ["atb.tsv", "atb.tsv.gz"])
def test_load_atb_index_data_keeps_metadata_for_registered_and_extra_accessions(
    tmp_path: Path,
    filename: str,
) -> None:
    atb_path = _write_atb(
        tmp_path / filename,
        _HEADER,
        [
            ["SAMN_REG_ONLY", "Klebsiella variicola", "true"],
            ["SAMN_REG_BOTH", "Escherichia coli", "false"],
            ["SAMN_EXTRA_OUT", "Salmonella enterica", "true"],
            ["SAMN_EXTRA_UNKNOWN", "unknown", "true"],
            ["SAMN_EXCLUDED", 'Candidatus "Foo" bar', "true"],
        ],
    )
    extra = {"SAMN_REG_BOTH", "SAMN_EXTRA_OUT", "SAMN_EXTRA_UNKNOWN", "SAMN_NOT_IN_ATB"}

    registered, atb_by_acc = load_atb_index_data(atb_path, load_taxon_registry(), extra)

    assert registered == {"SAMN_REG_ONLY", "SAMN_REG_BOTH"}
    assert atb_by_acc == {
        "SAMN_REG_ONLY": AtbEntry("Klebsiella variicola", "true"),
        "SAMN_REG_BOTH": AtbEntry("Escherichia coli", "false"),
        "SAMN_EXTRA_OUT": AtbEntry("Salmonella enterica", "true"),
        "SAMN_EXTRA_UNKNOWN": AtbEntry(NA, "true"),
    }


@pytest.mark.parametrize("missing", ATB_METADATA_COLUMNS)
def test_atb_metadata_rejects_missing_required_columns(tmp_path: Path, missing: str) -> None:
    header = [column for column in _HEADER if column != missing]
    path = _write_atb(tmp_path / "atb.tsv", header, [])

    with pytest.raises(ValueError, match=rf"missing required columns.*{missing}"):
        load_atb_index_data(path, load_taxon_registry(), ())


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        pytest.param([[" ", "Escherichia coli", "true"]], "blank accession", id="blank"),
        pytest.param(
            [
                ["SAMN1", "Escherichia coli", "true"],
                [" SAMN1 ", "Klebsiella pneumoniae", "false"],
            ],
            "duplicate accession SAMN1",
            id="duplicate",
        ),
        pytest.param([["SAMN1", "   ", "true"]], "empty atb_species", id="blank-species"),
        pytest.param([["SAMN1", "Escherichia coli", "T"]], "atb_hq must be", id="hq"),
        pytest.param([["SAMN1", "Escherichia coli"]], "expected 3 columns, got 2", id="short"),
    ],
)
def test_atb_metadata_rejects_invalid_rows(
    tmp_path: Path,
    rows: list[list[str]],
    match: str,
) -> None:
    path = _write_atb(tmp_path / "invalid.tsv", _HEADER, rows)

    with pytest.raises(ValueError, match=match):
        load_atb_index_data(path, load_taxon_registry(), ())
