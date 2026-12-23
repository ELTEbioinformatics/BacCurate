import logging
from pathlib import Path

import pytest

from baccurate.preparation.scope import build_closure
from baccurate.taxon_registry.registry import Taxon, TaxonRegistry
from tests.conftest import create_taxonomy_dumps


def test_closure_rejects_a_registered_taxon_nested_in_another(tmp_path: Path) -> None:
    dumps = create_taxonomy_dumps(tmp_path)
    genus = Taxon("escherichia", "Escherichia", 561, "genus")
    species = Taxon("ecoli", "Escherichia coli", 562, "species")
    registry = TaxonRegistry(1, {taxon.key: taxon for taxon in (genus, species)}, {})

    with pytest.raises(ValueError, match="562 is in the subtrees of both escherichia and ecoli"):
        build_closure(dumps.nodes_dmp, dumps.merged_dmp, registry, logging.getLogger(__name__))
