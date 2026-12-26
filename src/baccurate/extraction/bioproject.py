"""Resolve and count the BioProject accessions extracted for each BioSample record."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

from baccurate.adapters.compressed_io import open_binary
from baccurate.adapters.xml_elements import iter_xml_elements
from baccurate.bioproject_accession import well_formed_bioproject_accession
from baccurate.extraction.taxon_assignment import TaxonAssignment
from baccurate.extraction.xml import BioProjectLink, BioSampleRecord

BIOSAMPLE_ACCESSION_PREFIXES = ("SAMN", "SAMEA", "SAMD")
UNKNOWN_ACCESSION_PREFIX = "other"
PROJECT_ROUTES = ("xml only", "xml plus runs", "runs only", "genbank fallback", "empty")


def load_bioproject_accessions(snapshot_path: str | Path) -> dict[str, str]:
    """Return the accession of each project ID in the BioProject snapshot."""
    accession_by_id: dict[str, str] = {}
    with open_binary(snapshot_path) as stream:
        for bioproject_record in iter_xml_elements(
            stream, "Package", resolve_entities=False, collect_ids=False
        ):
            archive_id = bioproject_record.find(".//ArchiveID")
            if archive_id is None:
                continue
            if accession := well_formed_bioproject_accession(archive_id.get("accession")):
                accession_by_id[(archive_id.get("id") or "").strip()] = accession
    return accession_by_id


class BioProjectResolver:
    """Resolve the BioProjects of each extracted record and count how they were found."""

    def __init__(self, accession_by_id: dict[str, str]) -> None:
        self._accession_by_id = accession_by_id
        self._snapshot_accessions = frozenset(accession_by_id.values())
        self._link_outcomes: Counter[str] = Counter()
        self._routes: Counter[tuple[str, str]] = Counter()
        self._absent_projects: set[str] = set()
        self._records_with_absent_projects = 0

    def resolve(self, record: BioSampleRecord, assignment: TaxonAssignment) -> str:
        """Return the joined BioProject accessions of a record and add it to the summary counts."""
        linked_projects: set[str] = set()
        for link in record.bioproject_links:
            accession, outcome = self._resolve_link(link)
            self._link_outcomes[outcome] += 1
            if accession:
                linked_projects.add(accession)
        sra_projects, genbank_projects = map(_split_projects, assignment.bioproject_accessions)
        resolved_projects = linked_projects | sra_projects or genbank_projects
        if linked_projects:
            route = "xml plus runs" if sra_projects - linked_projects else "xml only"
        elif sra_projects:
            route = "runs only"
        else:
            route = "genbank fallback" if genbank_projects else "empty"
        self._routes[route, _accession_prefix(record.accession)] += 1
        if absent := resolved_projects - self._snapshot_accessions:
            self._absent_projects.update(absent)
            self._records_with_absent_projects += 1
        return "||".join(sorted(resolved_projects))

    def log_summary(self, logger: logging.Logger) -> None:
        logger.info(
            "Linked BioProjects resolved by ID: %d, by label: %d, by submission_id: %d, "
            "dropped: %d",
            self._link_outcomes["id"],
            self._link_outcomes["label"],
            self._link_outcomes["submission_id"],
            self._link_outcomes["dropped"],
        )
        for route in PROJECT_ROUTES:
            logger.info(
                "BioProject route %s: %s",
                route,
                ", ".join(
                    f"{prefix}: {self._routes[route, prefix]}"
                    for prefix in (*BIOSAMPLE_ACCESSION_PREFIXES, UNKNOWN_ACCESSION_PREFIX)
                ),
            )
        logger.info(
            "Extracted BioProjects absent from the BioProject snapshot: %d, on %d records",
            len(self._absent_projects),
            self._records_with_absent_projects,
        )

    def _resolve_link(self, link: BioProjectLink) -> tuple[str, str]:
        if accession := self._accession_by_id.get(link.project_id):
            return accession, "id"
        if link.label:
            return link.label, "label"
        if link.submission_id:
            return link.submission_id, "submission_id"
        return "", "dropped"


def _split_projects(cell: str) -> set[str]:
    return {project for project in cell.split("||") if project}


def _accession_prefix(accession: str) -> str:
    return next(
        (prefix for prefix in BIOSAMPLE_ACCESSION_PREFIXES if accession.startswith(prefix)),
        UNKNOWN_ACCESSION_PREFIX,
    )
