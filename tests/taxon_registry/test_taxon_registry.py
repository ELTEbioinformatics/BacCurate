"""Public contract tests for the typed target-taxon registry."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from baccurate.taxon_registry.registry import (
    Taxon,
    TaxonRegistry,
    TaxonRegistryError,
    load_taxon_registry,
)
from baccurate.taxon_registry.species_label_matching import (
    NA,
    atb_species_to_taxon_key,
    atb_species_to_taxon_name,
    build_taxon_key_maps,
)


def _write_config(path: Path, config: dict[Any, Any]) -> Path:
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("config", "config_key"),
    [
        ("alpha: {}\n", "schema_version"),
        ("schema_version: 2\n", "schema_version"),
    ],
)
def test_registry_loader_rejects_missing_and_unsupported_versions(
    tmp_path: Path,
    config: str,
    config_key: str,
) -> None:
    path = tmp_path / "taxa.yaml"
    path.write_text(config, encoding="utf-8")

    with pytest.raises(TaxonRegistryError) as error:
        load_taxon_registry(path)

    assert str(path) in str(error.value)
    assert config_key in str(error.value)


@pytest.mark.parametrize(
    ("registry_entries", "config_key"),
    [
        ({"alpha": "not-a-mapping"}, "alpha"),
        ({"alpha": {}}, "alpha"),
        (
            {
                "alpha": {
                    "scientific_name": "Alpha",
                    "ncbi_taxid": 1,
                    "rank": "genus",
                    "unexpected": True,
                }
            },
            "alpha.unexpected",
        ),
        ({"": {"scientific_name": "Alpha", "ncbi_taxid": 1, "rank": "genus"}}, "<key>"),
        (
            {"alpha": {"ncbi_taxid": 1, "rank": "genus"}},
            "alpha.scientific_name",
        ),
        (
            {"alpha": {"scientific_name": "", "ncbi_taxid": 1, "rank": "genus"}},
            "alpha.scientific_name",
        ),
        (
            {"alpha": {"scientific_name": "Alpha", "ncbi_taxid": 1, "rank": "family"}},
            "alpha.rank",
        ),
        (
            {"alpha": {"scientific_name": "Alpha", "ncbi_taxid": 0, "rank": "genus"}},
            "alpha.ncbi_taxid",
        ),
        (
            {
                "alpha": {
                    "scientific_name": "Alpha",
                    "ncbi_taxid": 1,
                    "rank": "genus",
                    "also_taxids": [2, 2],
                }
            },
            "alpha.also_taxids.1",
        ),
        (
            {
                "alpha": {
                    "scientific_name": "Alpha",
                    "ncbi_taxid": 1,
                    "rank": "genus",
                },
                "container": {
                    "alpha": {
                        "scientific_name": "Other alpha",
                        "ncbi_taxid": 2,
                        "rank": "species",
                    }
                },
            },
            "container.alpha",
        ),
        (
            {
                "alpha": {
                    "scientific_name": "Alpha",
                    "ncbi_taxid": 1,
                    "rank": "genus",
                },
                "beta": {
                    "scientific_name": "Beta",
                    "ncbi_taxid": 1,
                    "rank": "species",
                },
            },
            "beta.ncbi_taxid",
        ),
    ],
)
def test_registry_rejects_invalid_taxon_config(
    tmp_path: Path,
    registry_entries: dict[str, object],
    config_key: str,
) -> None:
    path = _write_config(
        tmp_path / "taxa.yaml",
        {"schema_version": 1, **registry_entries},
    )

    with pytest.raises(TaxonRegistryError) as error:
        load_taxon_registry(path)

    assert str(path) in str(error.value)
    assert config_key in str(error.value)


def test_distinct_ancestor_and_descendant_taxa_remain_valid(
    tmp_path: Path,
) -> None:
    path = _write_config(
        tmp_path / "taxa.yaml",
        {
            "schema_version": 1,
            "enterobacter": {
                "scientific_name": "Enterobacter",
                "ncbi_taxid": 547,
                "rank": "genus",
            },
            "ecloacae": {
                "scientific_name": "Enterobacter cloacae",
                "ncbi_taxid": 550,
                "rank": "species",
            },
        },
    )

    registry = load_taxon_registry(path)

    assert registry.taxon_keys == ("enterobacter", "ecloacae")


def test_container_may_contain_a_taxon_key_that_matches_a_config_field(
    tmp_path: Path,
) -> None:
    path = _write_config(
        tmp_path / "taxa.yaml",
        {
            "schema_version": 1,
            "examples": {
                "rank": {
                    "scientific_name": "Example species",
                    "ncbi_taxid": 10,
                    "rank": "species",
                },
            },
        },
    )

    registry = load_taxon_registry(path)

    assert registry.containers == {"examples": ("rank",)}
    assert registry.taxon_keys == ("rank",)


def test_species_label_mappings_use_the_supplied_registry() -> None:
    registry = TaxonRegistry(
        1,
        {
            "zeta": Taxon("zeta", "Zeta example", 30, "species"),
            "alpha": Taxon("alpha", "Alpha", 10, "genus"),
            "pair": Taxon("pair", "Zeta first/second", 31, "species"),
        },
        {},
    )
    genus_map, species_map = build_taxon_key_maps(registry)
    expected = {
        "Zeta example": "zeta",
        "Zeta_A example": "zeta",
        "Zeta example_A": NA,
        "Alpha species": "alpha",
        "Alpha_B species": "alpha",
        "Alpha species_A": "alpha",
        "Zeta first": "pair",
        "Zeta second": "pair",
        "Zeta third": NA,
        "Notatarget species": NA,
        "": NA,
    }

    assert {
        label: atb_species_to_taxon_key(label, genus_map, species_map) for label in expected
    } == expected


def test_atb_taxon_name_drops_only_the_genus_suffix_and_applies_the_ncbi_alias() -> None:
    expected = {
        "Zeta_B example": "Zeta example",
        "Zeta example_A": "Zeta example_A",
        "Pseudomonas aeruginosa_A": "Pseudomonas paraeruginosa",
    }

    assert {label: atb_species_to_taxon_name(label) for label in expected} == expected
