"""Find the accession for each linked BioProject ID."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from lxml import etree

from baccurate.adapters.compressed_io import open_binary

BIOPROJECT_ACCESSION_PATTERN = re.compile(r"PRJ[DEN][A-Z][0-9]+")


def well_formed_bioproject_accession(value: str | None) -> str:
    candidate = (value or "").strip()
    return candidate if BIOPROJECT_ACCESSION_PATTERN.fullmatch(candidate) else ""


def resolve_bioproject_accessions(
    input_file: str | Path,
    linked_ids: Iterable[str],
    expected_accessions: Iterable[str],
) -> tuple[dict[str, str], frozenset[str]]:
    """Map linked_ids to accessions and return expected_accessions missing from the XML."""
    wanted = frozenset(linked_ids)
    absent = set(expected_accessions)
    if not wanted and not absent:
        return {}, frozenset()

    accession_by_id: dict[str, str] = {}
    with open_binary(input_file) as stream:
        context = etree.iterparse(
            stream,
            tag="Package",
            resolve_entities=False,
            collect_ids=False,
        )
        for _event, bioproject_record in context:
            try:
                archive_id = bioproject_record.find(".//ArchiveID")
                if archive_id is None:
                    continue
                if accession := well_formed_bioproject_accession(archive_id.get("accession")):
                    absent.discard(accession)
                    if (project_id := (archive_id.get("id") or "").strip()) in wanted:
                        accession_by_id[project_id] = accession
            finally:
                _clear_bioproject_record(bioproject_record)
    return accession_by_id, frozenset(absent)


def _clear_bioproject_record(bioproject_record: etree._Element) -> None:
    bioproject_record.clear()
    parent = bioproject_record.getparent()
    if parent is not None:
        while bioproject_record.getprevious() is not None:
            del parent[0]
