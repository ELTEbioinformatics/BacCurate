"""Tests for the registered-taxon lookup built from NCBI Taxonomy dumps."""

from pathlib import Path

import pytest

from baccurate.extraction.taxonomy import RegisteredTaxonomy
from baccurate.taxon_registry.registry import Taxon, TaxonRegistry
from tests.conftest import create_taxonomy_dumps

_ESCHERICHIA = Taxon("escherichia", "Escherichia", 561, "genus")
_ECOLI = Taxon("ecoli", "Escherichia coli", 562, "species")
_SALMONELLA = Taxon("salmonella", "Salmonella", 590, "genus")


@pytest.mark.parametrize(
    ("taxa", "nested_taxid"),
    [
        pytest.param((_ESCHERICHIA, _ECOLI), 562, id="descendant"),
        pytest.param((_ECOLI, _ESCHERICHIA), 562, id="descendant-registered-first"),
        pytest.param(
            (_ECOLI, Taxon("other", "Other", 1352, "species", also_taxids=(561,))),
            562,
            id="descendant-of-also-taxid",
        ),
        pytest.param(
            (_SALMONELLA, Taxon("other", "Other", 1352, "species", also_taxids=(990003,))),
            28901,
            id="descendant-through-merged-also-taxid",
        ),
        pytest.param(
            (
                Taxon("senterica", "Salmonella enterica", 28901, "species"),
                Taxon("retired", "Retired", 990003, "species"),
            ),
            28901,
            id="same-taxid-after-merge",
        ),
    ],
)
def test_nested_registered_taxa_are_rejected(
    tmp_path: Path, taxa: tuple[Taxon, Taxon], nested_taxid: int
) -> None:
    dumps = create_taxonomy_dumps(tmp_path)
    registry = TaxonRegistry(1, {taxon.key: taxon for taxon in taxa}, {})

    with pytest.raises(ValueError, match=f"taxid {nested_taxid} is in the subtrees of both"):
        RegisteredTaxonomy.load(
            nodes_dmp=dumps.nodes_dmp, names_dmp=dumps.names_dmp, taxon_registry=registry
        )
