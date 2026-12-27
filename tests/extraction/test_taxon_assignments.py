"""Tests for taxon assignment from data/raw/biosample_index.tsv."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from baccurate.extraction.sra_runs import SRA_RUN_COLUMNS
from baccurate.extraction.taxon_assignment import (
    GENOME_RESULT_COLUMNS,
    TaxonAssignment,
    load_taxon_assignments,
)
from baccurate.extraction.taxonomy import RegisteredTaxonomy
from baccurate.taxon_registry.registry import Taxon, TaxonRegistry
from tests.conftest import create_taxonomy_dumps

_ABSENT = {
    "accession": "sample",
    "taxon_biosample": "NA",
    "ani_species": "NA",
    "ani_taxid": "NA",
    "in_atb": "false",
    "atb_species": "NA",
    "sra_run_accessions": "NA",
    "sra_library_strategies": "NA",
    "sra_platforms": "NA",
    "sra_bioproject_accessions": "NA",
    "genbank_bioproject_accessions": "NA",
}


def _load(
    tmp_path: Path,
    rows: Sequence[Mapping[str, str]],
    *,
    names: list[str] | None = None,
    columns: Sequence[str] = tuple(_ABSENT),
) -> tuple[dict[str, TaxonAssignment], frozenset[str]]:
    index = tmp_path / "biosample_index.tsv"
    lines = [columns, *([(_ABSENT | row)[column] for column in columns] for row in rows)]
    index.write_text("".join("\t".join(line) + "\n" for line in lines), encoding="utf-8")
    dumps = create_taxonomy_dumps(tmp_path / "taxonomy")
    registry = TaxonRegistry(
        included_taxa={
            "ecoli": Taxon("ecoli", "Escherichia coli", 562, "species"),
            "efaecium": Taxon("efaecium", "Enterococcus faecium", 1352, "species"),
        },
        containers={},
    )
    taxonomy = RegisteredTaxonomy.load(
        nodes_dmp=dumps.nodes_dmp, names_dmp=dumps.names_dmp, taxon_registry=registry
    )
    return load_taxon_assignments(index, registry, taxonomy, names)


def test_named_taxa_select_their_records_and_unlisted_records_submitted_as_them(
    tmp_path: Path,
) -> None:
    rows = [
        {"accession": "submitted", "taxon_biosample": "ecoli"},
        {
            "accession": "reassigned-in",
            "taxon_biosample": "efaecium",
            "atb_species": "Escherichia coli",
        },
        {
            "accession": "reassigned-out",
            "taxon_biosample": "ecoli",
            "atb_species": "Enterococcus_B faecium",
        },
        {
            "accession": "unlisted",
            "taxon_biosample": "ecoli",
            "atb_species": "Salmonella enterica",
        },
        {"accession": "dropped", "atb_species": "Salmonella enterica"},
    ]

    assignments, dropped = _load(tmp_path, rows, names=["ecoli"])

    assert {accession: found.taxon for accession, found in assignments.items()} == {
        "submitted": "Escherichia coli",
        "reassigned-in": "Escherichia coli",
        "unlisted": "Salmonella enterica",
    }
    assert dropped == {"dropped"}


def test_assignments_carry_the_bulk_report_bioprojects(tmp_path: Path) -> None:
    rows = [
        {
            "accession": "runs-and-assemblies",
            "taxon_biosample": "ecoli",
            "sra_bioproject_accessions": "PRJEB1,PRJEB2",
            "genbank_bioproject_accessions": "PRJNA3",
        },
        {"accession": "no-projects", "taxon_biosample": "ecoli"},
    ]

    assignments, _ = _load(tmp_path, rows)

    assert assignments["runs-and-assemblies"].bioproject_accessions == ("PRJEB1||PRJEB2", "PRJNA3")
    assert assignments["no-projects"].bioproject_accessions == ("", "")


@pytest.mark.parametrize("missing", [GENOME_RESULT_COLUMNS, SRA_RUN_COLUMNS])
def test_index_without_required_columns_is_rejected(
    tmp_path: Path, missing: tuple[str, ...]
) -> None:
    with pytest.raises(ValueError, match=f"missing required columns: {', '.join(missing)}$"):
        _load(tmp_path, [], columns=[c for c in _ABSENT if c not in missing])


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"in_atb": "NA"}, "in_atb"),
        ({"ani_species": "Escherichia coli"}, "ani_taxid"),
    ],
)
def test_index_with_an_invalid_genome_result_is_rejected(
    tmp_path: Path, values: dict[str, str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, [{"taxon_biosample": "ecoli", **values}])
