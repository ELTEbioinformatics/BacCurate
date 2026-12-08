"""Streaming readers for the normalized AllTheBacteria metadata table."""

from __future__ import annotations

import csv
from collections.abc import Collection
from pathlib import Path
from typing import NamedTuple

from baccurate.adapters.compressed_io import open_text
from baccurate.taxon_registry.registry import TaxonRegistry
from baccurate.taxon_registry.species_label_matching import (
    NA,
    atb_species_to_taxon_key,
    build_taxon_key_maps,
)

ATB_METADATA_COLUMNS = ("accession", "atb_species", "atb_hq")
VALID_ATB_HQ = frozenset({"true", "false"})


class AtbEntry(NamedTuple):
    atb_species: str
    atb_hq: str


def _scan_atb_metadata(
    atb_path: Path,
    taxon_registry: TaxonRegistry,
    extra_accessions: Collection[str],
    *,
    collect_metadata: bool,
) -> tuple[set[str], dict[str, AtbEntry]]:
    genus_map, species_map = build_taxon_key_maps(taxon_registry)
    taxon_key_of: dict[str, str] = {}
    extra_set = (
        extra_accessions
        if isinstance(extra_accessions, (set, frozenset))
        else set(extra_accessions)
    )
    seen_accessions: set[str] = set()
    registered_accessions: set[str] = set()
    metadata_by_accession: dict[str, AtbEntry] = {}

    with open_text(atb_path, newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, None) or []
        missing_columns = [column for column in ATB_METADATA_COLUMNS if column not in header]
        if missing_columns:
            raise ValueError(f"{atb_path}: missing required columns {missing_columns}")
        column_count = len(header)
        accession_index = header.index("accession")
        species_index = header.index("atb_species")
        hq_index = header.index("atb_hq")

        for row in reader:
            if len(row) != column_count:
                raise ValueError(
                    f"{atb_path}:{reader.line_num}: expected {column_count} columns, got {len(row)}"
                )
            accession = row[accession_index].strip()
            if not accession:
                raise ValueError(f"{atb_path}:{reader.line_num}: blank accession")
            if accession in seen_accessions:
                raise ValueError(f"{atb_path}:{reader.line_num}: duplicate accession {accession}")
            seen_accessions.add(accession)

            hq = row[hq_index]
            if hq not in VALID_ATB_HQ:
                raise ValueError(
                    f"{atb_path}:{reader.line_num}: atb_hq must be 'true' or 'false', got {hq!r}"
                )

            raw_species = row[species_index].strip()
            if not raw_species:
                raise ValueError(f"{atb_path}:{reader.line_num}: empty atb_species")
            atb_species = NA if raw_species == "unknown" else raw_species
            taxon_key = taxon_key_of.get(atb_species)
            if taxon_key is None:
                taxon_key = atb_species_to_taxon_key(atb_species, genus_map, species_map)
                taxon_key_of[atb_species] = taxon_key

            is_registered = taxon_key != NA
            if is_registered:
                registered_accessions.add(accession)
            if collect_metadata and (is_registered or accession in extra_set):
                metadata_by_accession[accession] = AtbEntry(atb_species, hq)

    return registered_accessions, metadata_by_accession


def load_registered_atb_accessions(
    atb_path: Path,
    taxon_registry: TaxonRegistry,
) -> set[str]:
    registered_accessions, _ = _scan_atb_metadata(
        atb_path,
        taxon_registry,
        (),
        collect_metadata=False,
    )
    return registered_accessions


def load_atb_index_data(
    atb_path: Path,
    taxon_registry: TaxonRegistry,
    extra_accessions: Collection[str],
) -> tuple[set[str], dict[str, AtbEntry]]:
    """Return registered ATB accessions, plus metadata for both those and extra_accessions."""
    return _scan_atb_metadata(
        atb_path,
        taxon_registry,
        extra_accessions,
        collect_metadata=True,
    )
