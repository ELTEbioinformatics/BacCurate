"""Assign a taxon to each BioSample from its genome results and submitted organism."""

import csv
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

from baccurate.adapters.compressed_io import open_text
from baccurate.extraction.sra_runs import SRA_RUN_COLUMNS
from baccurate.extraction.taxonomy import RegisteredTaxonomy, TaxonMatch
from baccurate.taxon_registry.registry import TaxonRegistry
from baccurate.taxon_registry.species_label_matching import (
    NA,
    atb_species_to_taxon_key,
    atb_species_to_taxon_name,
    build_taxon_key_maps,
)


class TaxonSource(StrEnum):
    NCBI_ANI = "ncbi_ani"
    ATB = "atb"
    SUBMITTED = "submitted"


SEQUENCE_COLUMNS = (
    *SRA_RUN_COLUMNS,
    "genbank_assembly_accessions",
    "refseq_assembly_accessions",
)
BIOPROJECT_ACCESSION_COLUMNS = (
    "sra_bioproject_accessions",
    "genbank_bioproject_accessions",
)
GENOME_RESULT_COLUMNS = ("ani_species", "ani_taxid", "in_atb", "atb_species")
TAXON_COLUMNS = (
    "taxon",
    "ncbi_organism",
    "ani_species",
    "in_atb",
    "atb_species",
    "taxon_source",
    "taxon_match",
)
_IN_ATB_VALUES = {"true": True, "false": False}


def require_columns(
    table: str | Path, fieldnames: Sequence[str] | None, columns: Iterable[str]
) -> None:
    missing = [column for column in columns if column not in (fieldnames or ())]
    if missing:
        raise ValueError(f"{table} is missing required columns: {', '.join(missing)}")


def validate_taxon_values(
    extracted_record: Mapping[str, str | None], taxon_registry: TaxonRegistry, *, record_id: str
) -> tuple[TaxonSource, TaxonMatch]:

    def require_known(column: str, known_values: Container[str | None]) -> str:
        value = extracted_record[column]
        if value is None or value not in known_values:
            raise ValueError(f"Record {record_id} has invalid {column}: {value!r}")
        return value

    taxon_key = require_known("taxon_key", taxon_registry.included_taxa)
    require_known("in_atb", _IN_ATB_VALUES)
    source = TaxonSource(require_known("taxon_source", tuple(TaxonSource)))
    match = TaxonMatch(require_known("taxon_match", tuple(TaxonMatch)))

    if (extracted_record["ani_species"] or NA) != NA:
        expected_source = TaxonSource.NCBI_ANI
    elif (extracted_record["atb_species"] or NA) != NA:
        expected_source = TaxonSource.ATB
    else:
        expected_source = TaxonSource.SUBMITTED
    if source is not expected_source:
        raise ValueError(
            f"Record {record_id} has taxon_source {source.value!r}, but its species columns give "
            f"{expected_source.value!r}"
        )
    if (source is TaxonSource.SUBMITTED) != (match is TaxonMatch.NOT_CHECKED):
        raise ValueError(
            f"Record {record_id} has contradictory taxon_source and taxon_match: "
            f"{source.value!r}, {match.value!r}"
        )
    if match is not TaxonMatch.UNLISTED_TAXON:
        require_known("taxon", (taxon_registry.scientific_name(taxon_key),))
    elif not (extracted_record["taxon"] or "").strip():
        raise ValueError(f"Record {record_id} has no taxon")
    return source, match


@dataclass(frozen=True, slots=True)
class TaxonAssignment:
    """``taxon_key`` is the key of ``taxon``, or of the submitted taxon when ``taxon`` is unlisted.

    ``taxon_match`` is None until resolved against the BioSample XML organism taxid.
    """

    taxon_key: str
    taxon: str
    taxon_source: TaxonSource
    taxon_match: TaxonMatch | None
    ani_species: str = NA
    in_atb: bool = False
    atb_species: str = NA
    sequence_values: tuple[str, ...] = ("",) * len(SEQUENCE_COLUMNS)
    bioproject_accessions: tuple[str, ...] = ("",) * len(BIOPROJECT_ACCESSION_COLUMNS)


class _GenomeResult(NamedTuple):
    """``taxon_key`` is None or ``NA`` when the species is outside the registry."""

    source: TaxonSource
    taxon_key: str | None
    species_name: str


class TaxonAssignmentResolver:
    def __init__(self, taxon_registry: TaxonRegistry, taxonomy: RegisteredTaxonomy) -> None:
        self._registry = taxon_registry
        self._taxonomy = taxonomy
        self._genus_map, self._species_map = build_taxon_key_maps(taxon_registry)

    def resolve(self, row: Mapping[str, str | None]) -> TaxonAssignment | None:
        raw_in_atb = (row.get("in_atb") or "").strip()
        if raw_in_atb not in _IN_ATB_VALUES:
            raise ValueError(f"in_atb must be 'true' or 'false', got {raw_in_atb!r}")
        ani_species = (row.get("ani_species") or "").strip() or NA
        atb_species = (row.get("atb_species") or "").strip() or NA
        submitted_key = (row.get("taxon_biosample") or "").strip()
        registered = self._registry.included_taxa
        genome = self._genome_result(ani_species, (row.get("ani_taxid") or "").strip(), atb_species)

        match: TaxonMatch | None
        if genome is not None and genome.taxon_key in registered:
            taxon_key = genome.taxon_key
            taxon = registered[taxon_key].scientific_name
            match = (
                self._taxonomy.compare_registered_taxa(submitted_key, taxon_key)
                if submitted_key in registered
                else None
            )
        elif submitted_key not in registered:
            return None
        elif genome is not None:
            taxon_key = submitted_key
            taxon = genome.species_name
            match = TaxonMatch.UNLISTED_TAXON
        else:
            taxon_key = submitted_key
            taxon = registered[submitted_key].scientific_name
            match = TaxonMatch.NOT_CHECKED
        return TaxonAssignment(
            taxon_key=taxon_key,
            taxon=taxon,
            taxon_source=TaxonSource.SUBMITTED if genome is None else genome.source,
            taxon_match=match,
            ani_species=ani_species,
            in_atb=_IN_ATB_VALUES[raw_in_atb],
            atb_species=atb_species,
            sequence_values=_joined_values(row, SEQUENCE_COLUMNS),
            bioproject_accessions=_joined_values(row, BIOPROJECT_ACCESSION_COLUMNS),
        )

    def _genome_result(
        self, ani_species: str, ani_taxid: str, atb_species: str
    ) -> _GenomeResult | None:
        if ani_species != NA:
            if not ani_taxid.isdecimal():
                raise ValueError(f"ani_species {ani_species!r} has invalid ani_taxid {ani_taxid!r}")
            return _GenomeResult(
                TaxonSource.NCBI_ANI,
                self._taxonomy.registered_taxon_key(int(ani_taxid)),
                ani_species,
            )
        if atb_species != NA:
            return _GenomeResult(
                TaxonSource.ATB,
                atb_species_to_taxon_key(atb_species, self._genus_map, self._species_map),
                atb_species_to_taxon_name(atb_species),
            )
        return None


def _joined_values(row: Mapping[str, str | None], columns: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        "" if (cell := (row.get(column) or "").strip()) in ("", NA) else cell.replace(",", "||")
        for column in columns
    )


def load_taxon_assignments(
    index_path: Path,
    taxon_registry: TaxonRegistry,
    taxonomy: RegisteredTaxonomy,
    names: Sequence[str] | None = None,
) -> tuple[dict[str, TaxonAssignment], frozenset[str]]:
    """Return ``(assignments, dropped)``; ``dropped`` is unfiltered by ``names``."""
    selected = set(names) if names else None
    resolver = TaxonAssignmentResolver(taxon_registry, taxonomy)
    assignment_by_accession: dict[str, TaxonAssignment] = {}
    dropped_accessions: set[str] = set()
    with open_text(index_path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        require_columns(
            index_path,
            reader.fieldnames,
            (*GENOME_RESULT_COLUMNS, *SRA_RUN_COLUMNS, *BIOPROJECT_ACCESSION_COLUMNS),
        )
        for row in reader:
            accession = (row.get("accession") or "").strip()
            if not accession:
                continue
            assignment = resolver.resolve(row)
            if assignment is None:
                dropped_accessions.add(accession)
            elif selected is None or assignment.taxon_key in selected:
                assignment_by_accession[accession] = assignment
    return assignment_by_accession, frozenset(dropped_accessions)
