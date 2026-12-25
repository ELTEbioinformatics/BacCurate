"""Find the accession for each linked BioProject ID."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from baccurate.adapters.compressed_io import open_binary
from baccurate.adapters.xml_elements import iter_xml_elements
from baccurate.bioproject_accession import well_formed_bioproject_accession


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
        for bioproject_record in iter_xml_elements(
            stream, "Package", resolve_entities=False, collect_ids=False
        ):
            archive_id = bioproject_record.find(".//ArchiveID")
            if archive_id is None:
                continue
            if accession := well_formed_bioproject_accession(archive_id.get("accession")):
                absent.discard(accession)
                if (project_id := (archive_id.get("id") or "").strip()) in wanted:
                    accession_by_id[project_id] = accession
    return accession_by_id, frozenset(absent)
