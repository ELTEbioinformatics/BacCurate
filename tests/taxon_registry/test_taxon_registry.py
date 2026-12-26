"""Public contract tests for the taxon registry."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from baccurate.adapters.config_yaml import ConfigError
from baccurate.taxon_registry.registry import (
    Taxon,
    TaxonRegistry,
    load_taxon_registry,
)
from baccurate.taxon_registry.species_label_matching import (
    NA,
    atb_species_to_taxon_key,
    atb_species_to_taxon_name,
    build_taxon_key_maps,
)

_TAXON: dict[str, object] = {
    "scientific_name": "Alpha",
    "ncbi_taxid": 1,
    "rank": "genus",
}


def _write_config(path: Path, config: dict[Any, Any]) -> Path:
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("registry_entries", "config_key"),
    [
        ({"schema_version": 2}, "schema_version"),
        ({"alpha": "not-a-mapping"}, "alpha"),
        ({"alpha": {}}, "alpha"),
        ({"alpha": _TAXON | {"unexpected": True}}, "alpha.unexpected"),
        ({"": _TAXON}, "<key>"),
        ({"alpha": {"ncbi_taxid": 1, "rank": "genus"}}, "alpha.scientific_name"),
        ({"alpha": _TAXON | {"scientific_name": " "}}, "alpha.scientific_name"),
        ({"alpha": _TAXON | {"rank": "family"}}, "alpha.rank"),
        ({"alpha": _TAXON | {"ncbi_taxid": 0}}, "alpha.ncbi_taxid"),
        ({"alpha": _TAXON | {"also_taxids": [2, 2]}}, "alpha.also_taxids.1"),
        (
            {
                "alpha": _TAXON,
                "container": {
                    "alpha": _TAXON | {"scientific_name": "Other alpha", "ncbi_taxid": 2}
                },
            },
            "container.alpha",
        ),
        (
            {
                "alpha": _TAXON,
                "beta": _TAXON | {"scientific_name": "Beta", "rank": "species"},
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

    with pytest.raises(ConfigError) as error:
        load_taxon_registry(path)

    assert str(path) in str(error.value)
    assert config_key in str(error.value)


def test_container_may_contain_a_taxon_key_that_matches_a_config_field(
    tmp_path: Path,
) -> None:
    path = _write_config(
        tmp_path / "taxa.yaml",
        {
            "schema_version": 1,
            "alpha": _TAXON,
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
    assert registry.taxon_keys == ("alpha", "rank")


def test_species_label_mappings_use_the_supplied_registry() -> None:
    registry = TaxonRegistry(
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
