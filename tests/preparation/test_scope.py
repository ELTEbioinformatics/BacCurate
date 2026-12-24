import logging
from pathlib import Path

import pytest

from baccurate.preparation.scope import ScopeInputs, build_closure
from tests.conftest import create_taxonomy_dumps

_RETIRED = ("ealbertii", 990002, "species")


def _scope_inputs(tmp_path: Path, *taxa: tuple[str, int, str]) -> ScopeInputs:
    dumps = create_taxonomy_dumps(tmp_path)
    taxa_yaml_path = tmp_path / "taxa.yaml"
    taxa_yaml_path.write_text(
        "schema_version: 1\n"
        + "".join(
            f"{key}:\n  scientific_name: {key}\n  ncbi_taxid: {taxid}\n  rank: {rank}\n"
            for key, taxid, rank in taxa
        ),
        encoding="utf-8",
    )
    return ScopeInputs(
        ani_path=tmp_path / "ani.tsv.gz",
        atb_path=tmp_path / "atb.tsv.gz",
        nodes_dmp=dumps.nodes_dmp,
        merged_dmp=dumps.merged_dmp,
        taxa_yaml_path=taxa_yaml_path,
    )


def test_closure_covers_the_subtree_that_replaced_a_retired_registered_taxid(
    tmp_path: Path,
) -> None:
    scope_inputs = _scope_inputs(tmp_path, _RETIRED)

    closure = build_closure(scope_inputs, logging.getLogger(__name__))

    assert closure.taxon_key_by_taxid == dict.fromkeys(
        (990002, 208962, 208963, 208964), "ealbertii"
    )


def test_closure_rejects_a_retired_taxid_nested_in_another_registered_taxon(
    tmp_path: Path,
) -> None:
    scope_inputs = _scope_inputs(tmp_path, ("escherichia", 561, "genus"), _RETIRED)

    with pytest.raises(
        ValueError, match="208962 is in the subtrees of both escherichia and ealbertii"
    ):
        build_closure(scope_inputs, logging.getLogger(__name__))
