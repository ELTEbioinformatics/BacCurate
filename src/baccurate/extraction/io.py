"""IO helpers specific to the extraction stage."""

import csv
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from baccurate.adapters.compressed_io import open_text
from baccurate.taxon_registry.registry import TaxonRegistry
from baccurate.taxon_registry.species_label_matching import (
    NA,
    atb_species_to_taxon_key,
    build_taxon_key_maps,
)

InclusionRoute = Literal["biosample_taxonomy", "allthebacteria"]

SEQUENCE_ACCESSION_COLUMNS = (
    "sra_run_accessions",
    "genbank_assembly_accessions",
    "refseq_assembly_accessions",
)
BIOPROJECT_ACCESSION_COLUMNS = (
    "sra_bioproject_accessions",
    "genbank_bioproject_accessions",
)
ATB_COLUMNS = ("in_atb", "atb_species")
_IN_ATB_VALUES = {"true": True, "false": False}


@dataclass(frozen=True, slots=True)
class TaxonAssignment:
    """
    A taxon key, the route that included it, and the classification each route gave.
    """

    taxon_key: str
    inclusion_route: InclusionRoute
    sequence_accessions: tuple[str, ...] = ("",) * len(SEQUENCE_ACCESSION_COLUMNS)
    in_atb: bool = False
    atb_species: str = NA
    bioproject_accessions: tuple[str, ...] = ("",) * len(BIOPROJECT_ACCESSION_COLUMNS)


def resolve_taxon_assignment(
    row: Mapping[str, str | None],
    registered_taxon_keys: Collection[str],
    genus_map: dict[str, str],
    species_map: dict[tuple[str, str], str],
) -> TaxonAssignment | None:
    """
    Return the taxon assignment for a prepared-index row.

    Prefers the atb_species classification over the BioSample NCBI taxonomy key.
    Falls back to biosample_taxonomy when atb_species does not name a registered taxon.
    """
    raw_in_atb = (row.get("in_atb") or "").strip()
    if raw_in_atb not in _IN_ATB_VALUES:
        raise ValueError(f"in_atb must be 'true' or 'false', got {raw_in_atb!r}")
    atb_species = (row.get("atb_species") or "").strip() or NA
    atb_taxon_key = atb_species_to_taxon_key(atb_species, genus_map, species_map)
    biosample_taxon_key = (row.get("taxon_biosample") or "").strip()
    taxon_key = atb_taxon_key if atb_taxon_key in registered_taxon_keys else biosample_taxon_key
    if taxon_key not in registered_taxon_keys:
        return None
    route: InclusionRoute = (
        "biosample_taxonomy" if taxon_key == biosample_taxon_key else "allthebacteria"
    )
    return TaxonAssignment(
        taxon_key,
        route,
        _joined_accessions(row, SEQUENCE_ACCESSION_COLUMNS),
        _IN_ATB_VALUES[raw_in_atb],
        atb_species,
        _joined_accessions(row, BIOPROJECT_ACCESSION_COLUMNS),
    )


def _joined_accessions(row: Mapping[str, str | None], columns: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        "" if (cell := (row.get(column) or "").strip()) in ("", NA) else cell.replace(",", "||")
        for column in columns
    )


def require_index_columns(
    index_path: Path, fieldnames: Sequence[str] | None, columns: Sequence[str]
) -> None:
    """Raise ValueError naming the columns the prepared index lacks."""
    missing = [column for column in columns if column not in (fieldnames or ())]
    if missing:
        raise ValueError(f"{index_path}: index is missing column(s) {missing}")


def load_taxon_map(
    index_path: Path,
    taxon_registry: TaxonRegistry,
    names: list[str] | None = None,
) -> dict[str, TaxonAssignment]:
    """Load taxon assignments for BioSample accessions in a prepared index."""
    selected = set(names) if names else None
    registered_taxon_keys = frozenset(taxon_registry.taxon_keys)
    genus_map, species_map = build_taxon_key_maps(taxon_registry)
    assignment_by_biosample_accession: dict[str, TaxonAssignment] = {}
    with open_text(index_path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        require_index_columns(
            index_path, reader.fieldnames, (*ATB_COLUMNS, *BIOPROJECT_ACCESSION_COLUMNS)
        )
        for row in reader:
            accession = (row.get("accession") or "").strip()
            assignment = resolve_taxon_assignment(
                row, registered_taxon_keys, genus_map, species_map
            )
            if not accession or assignment is None:
                continue
            if selected is not None and assignment.taxon_key not in selected:
                continue
            assignment_by_biosample_accession[accession] = assignment
    return assignment_by_biosample_accession
