"""Map GTDB atb_species labels to taxon keys.

Strip GTDB _A/_B suffixes from genera (polyphyletic splits absent in NCBI), but
match species tokens verbatim since species suffixes mark distinct species.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from baccurate.taxon_registry.registry import TaxonRegistry

NA = "NA"

_GTDB_SUFFIX = re.compile(r"_[A-Z]+$")
_NCBI_NAME_BY_GTDB_NAME = {"Pseudomonas aeruginosa_A": "Pseudomonas paraeruginosa"}


def _norm_genus(token: str) -> str:
    return _GTDB_SUFFIX.sub("", token).lower()


def build_taxon_key_maps(
    taxon_registry: TaxonRegistry,
) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    """Build (genus -> taxon key) and ((genus, species) -> taxon key) lookups.

    A name such as "Genus first/second" registers both species under one taxon key.
    """
    genus_map: dict[str, str] = {}
    species_map: dict[tuple[str, str], str] = {}
    for p in taxon_registry.included_taxa.values():
        tokens = p.scientific_name.lower().split()
        genus = tokens[0]
        if p.rank == "genus":
            genus_map[genus] = p.key
        else:
            for species in tokens[1].split("/"):
                species_map[(genus, species)] = p.key
    return genus_map, species_map


def atb_species_to_taxon_key(
    atb_species: str,
    genus_map: Mapping[str, str],
    species_map: Mapping[tuple[str, str], str],
) -> str:
    parts = atb_species.split()
    if atb_species == NA or not parts:
        return NA
    genus = _norm_genus(parts[0])
    species = parts[1].lower() if len(parts) > 1 else ""
    return species_map.get((genus, species)) or genus_map.get(genus, NA)


def atb_species_to_taxon_name(atb_species: str) -> str:
    genus, separator, species = atb_species.partition(" ")
    name = f"{_GTDB_SUFFIX.sub('', genus)}{separator}{species}"
    return _NCBI_NAME_BY_GTDB_NAME.get(name, name)
