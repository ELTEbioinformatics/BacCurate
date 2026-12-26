"""Build rows for extracted_metadata.tsv."""

from collections.abc import Iterable

from baccurate.extraction.selection import EXTRACTION_TARGET_ORDER, SelectionDecision
from baccurate.extraction.taxon_assignment import (
    SEQUENCE_ACCESSION_COLUMNS,
    TAXON_COLUMNS,
    TaxonAssignment,
)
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


def extracted_metadata_row(
    *,
    accession: str,
    assignment: TaxonAssignment,
    ncbi_organism: str,
    taxon_match: TaxonMatch,
    bioproject_accession: str,
    decisions: Iterable[SelectionDecision],
) -> list[str]:
    """Return the extracted-metadata row of one BioSample record, in COLUMNS order."""
    selected_by_target: dict[str, tuple[list[str], list[str]]] = {
        target: ([], []) for target in EXTRACTION_TARGET_ORDER
    }
    date_categories: list[str] = []
    location_match_flags: list[str] = []
    biosample_last_update = ""
    strain = ""

    for decision in decisions:
        if decision.xml_element == "biosample_root" and decision.attribute == "last_update":
            biosample_last_update = decision.value
        if decision.attribute == "strain" and not strain:
            strain = decision.value
        for match in decision.matches:
            attributes, values = selected_by_target[match.target]
            attributes.append(decision.attribute or "")
            values.append(decision.value)
            if match.target == "date":
                date_categories.append(match.category)
            if match.target == "loc":
                flag = LOCATION_VALUE_MATCH if match.matched_by_value else LOCATION_NAME_MATCH
                location_match_flags.append(flag)

    extracted_metadata_values = [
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
        attributes, values = selected_by_target[target]
        extracted_metadata_values.extend(("||".join(attributes), "||".join(values)))
    return extracted_metadata_values
