"""Build rows for extracted_metadata.tsv."""

from collections.abc import Iterable

from baccurate.extraction.io import (
    SEQUENCE_ACCESSION_COLUMNS,
    TAXON_COLUMNS,
    TaxonAssignment,
)
from baccurate.extraction.metadata_types import EXTRACTION_TARGET_ORDER
from baccurate.extraction.selection import SelectionDecision
from baccurate.extraction.taxonomy import TaxonMatch
from baccurate.targets import (
    LOCATION_NAME_MATCH,
    LOCATION_VALUE_MATCH,
)

COLUMNS = [
    "accession",
    "bioproject_accession",
    *SEQUENCE_ACCESSION_COLUMNS,
    "taxon_key",
    *TAXON_COLUMNS,
    "strain",
    "biosample_last_update",
    "date_category",
    "loc_matched_by",
] + [f"{target}_{kind}_orig" for target in EXTRACTION_TARGET_ORDER for kind in ("attr", "val")]

# Spool-only; dropped from final output.
INTERMEDIATE_COLUMNS = ["bioproject_links", *COLUMNS]


def extracted_metadata_row(
    *,
    accession: str,
    assignment: TaxonAssignment,
    ncbi_organism: str,
    taxon_match: TaxonMatch,
    bioproject_links: str,
    bioproject_accession: str,
    decisions: Iterable[SelectionDecision],
) -> list[str] | None:
    """Return one intermediate extracted-metadata row for a BioSample record, or None."""
    raw_pairs: dict[str, tuple[list[str], list[str]]] = {
        target: ([], []) for target in EXTRACTION_TARGET_ORDER
    }
    date_categories: list[str] = []
    location_match_flags: list[str] = []
    biosample_last_update = ""
    strain = ""
    found = False

    for decision in decisions:
        if decision.xml_element == "biosample_root" and decision.attribute == "last_update":
            biosample_last_update = decision.value
        if decision.attribute == "strain" and not strain:
            strain = decision.value
        for match in decision.matches:
            found = True
            attributes, values = raw_pairs[match.target]
            attributes.append(decision.attribute or "")
            values.append(decision.value)
            if match.target == "date":
                date_categories.append(match.category)
            if match.target == "loc":
                flag = LOCATION_VALUE_MATCH if match.matched_by_value else LOCATION_NAME_MATCH
                location_match_flags.append(flag)

    if not found:
        return None

    extracted_metadata_values = [
        bioproject_links,
        accession,
        bioproject_accession,
        *assignment.sequence_accessions,
        assignment.taxon_key,
        assignment.taxon,
        ncbi_organism,
        assignment.ani_species,
        "true" if assignment.in_atb else "false",
        assignment.atb_species,
        assignment.taxon_source,
        taxon_match,
        strain,
        biosample_last_update,
        "||".join(date_categories),
        "||".join(location_match_flags),
    ]
    for target in EXTRACTION_TARGET_ORDER:
        attributes, values = raw_pairs[target]
        extracted_metadata_values.extend(("||".join(attributes), "||".join(values)))
    return extracted_metadata_values
