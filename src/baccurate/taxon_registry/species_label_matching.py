"""Map GTDB atb_species labels to taxon keys.

Strip GTDB _A/_B suffixes from genera (polyphyletic splits absent in NCBI), but
match species tokens verbatim since species suffixes mark distinct species.
"""

from __future__ import annotations

import re

from baccurate.taxon_registry.registry import TaxonRegistry

NA = "NA"

_GTDB_SUFFIX = re.compile(r"_[A-Z]+$")

# GTDB r214 merges Kp6 (K. quasivariicola) and Kp7 (K. africana) under Klebsiella africana.
_AMBIGUOUS_GTDB_SPECIES = frozenset({("klebsiella", "africana")})


def _norm_genus(token: str) -> str:
    return _GTDB_SUFFIX.sub("", token).lower()


def build_taxon_key_maps(
    taxon_registry: TaxonRegistry,
) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    """Build (genus -> taxon key) and ((genus, species) -> taxon key) lookups."""
    genus_map: dict[str, str] = {}
    species_map: dict[tuple[str, str], str] = {}
    for p in taxon_registry.included_taxa.values():
        tokens = p.scientific_name.lower().split()
        genus = tokens[0]
        if p.rank == "genus":
            genus_map[genus] = p.key
        else:
            species_map[(genus, tokens[1])] = p.key
    return genus_map, species_map


def atb_species_to_taxon_key(
    atb_species: str,
    genus_map: dict[str, str],
    species_map: dict[tuple[str, str], str],
) -> str:
    parts = atb_species.split()
    if not parts:
        return NA
    genus = _norm_genus(parts[0])
    species = parts[1].lower() if len(parts) > 1 else None
    if species is not None:
        if (genus, species) in _AMBIGUOUS_GTDB_SPECIES:
            return NA
        if (genus, species) in species_map:
            return species_map[(genus, species)]
    return genus_map.get(genus, NA)
