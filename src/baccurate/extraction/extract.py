"""Extraction of BacCurate-specific BioSample metadata from the NCBI snapshots."""

import csv
import json
import logging
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from baccurate import paths
from baccurate.extraction.bioproject import resolve_bioproject_accessions
from baccurate.extraction.manual_review import ReviewWorklists
from baccurate.extraction.selection import SelectionConfig
from baccurate.extraction.tables import COLUMNS, INTERMEDIATE_COLUMNS, extracted_metadata_row
from baccurate.extraction.taxon_assignment import (
    TaxonAssignment,
    TaxonSource,
    load_taxon_assignments,
)
from baccurate.extraction.taxonomy import RegisteredTaxonomy, TaxonMatch
from baccurate.extraction.xml import BioProjectLink, SelectionCounters, process_biosample_xml
from baccurate.provenance.extracted_metadata import (
    ExtractedMetadataProvenance,
    provenance_path_for,
)
from baccurate.provenance.snapshot_manifest import validate_snapshot_pair
from baccurate.taxon_registry.registry import TaxonRegistry, load_taxon_registry

logger = logging.getLogger(__name__)

BIOSAMPLE_ACCESSION_PREFIXES = ("SAMN", "SAMEA", "SAMD")
UNKNOWN_ACCESSION_PREFIX = "other"
PROJECT_ROUTES = ("xml only", "xml plus runs", "runs only", "genbank fallback", "empty")


@dataclass(frozen=True, slots=True)
class ExtractionReport:
    """``dropped_unlisted_count`` spans the snapshot; dropped records have no registered taxon."""

    prepared_input_paths: tuple[Path, ...]
    extracted_metadata_path: Path
    extracted_record_count: int
    counters: SelectionCounters
    automatic_rejection_counts: dict[str, dict[str, int]]
    unreviewed_count: int
    uncertain_count: int
    review_worklist_paths: dict[str, Path]
    biosample_snapshot_id: str
    bioproject_snapshot_id: str
    metadata_reference_date: date
    extracted_metadata_provenance_path: Path
    dropped_unlisted_count: int = 0
    taxon_assignment_counts: Counter[tuple[TaxonSource, TaxonMatch]] = field(
        default_factory=Counter
    )


def run_extraction(
    output_path: Path,
    index_path: Path = paths.DEFAULT_INDEX_TSV,
    names: list[str] | None = None,
    *,
    selection_config: SelectionConfig,
    taxon_registry: TaxonRegistry | None = None,
    nodes_dmp: Path | None = None,
    names_dmp: Path | None = None,
    merged_dmp: Path | None = None,
) -> ExtractionReport:
    snapshot_pair = validate_snapshot_pair(
        biosample_snapshot_path=paths.DEFAULT_BIOSAMPLE_SNAPSHOT_PATH,
        bioproject_snapshot_path=paths.DEFAULT_BIOPROJECT_SNAPSHOT_PATH,
        biosample_manifest_path=paths.DEFAULT_BIOSAMPLE_MANIFEST_PATH,
        bioproject_manifest_path=paths.DEFAULT_BIOPROJECT_MANIFEST_PATH,
    )

    counters = SelectionCounters()
    review_worklists = ReviewWorklists()

    registry = taxon_registry or load_taxon_registry()
    taxonomy = RegisteredTaxonomy.load(
        nodes_dmp=nodes_dmp or paths.DEFAULT_NODES_DMP,
        names_dmp=names_dmp or paths.DEFAULT_NAMES_DMP,
        merged_dmp=merged_dmp,
        taxon_registry=registry,
    )
    taxon_assignment_by_accession, dropped_accessions = load_taxon_assignments(
        index_path, registry, taxonomy, names
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path = provenance_path_for(output_path)
    extracted_record_count = 0
    dropped_unlisted_count = 0
    taxon_assignment_counts: Counter[tuple[TaxonSource, TaxonMatch]] = Counter()
    linked_project_ids: set[str] = set()
    expected_project_accessions: set[str] = set()

    def _count_skipped(accession: str) -> None:
        nonlocal dropped_unlisted_count
        if accession in dropped_accessions:
            dropped_unlisted_count += 1

    with tempfile.TemporaryDirectory(
        prefix=f".{output_path.stem}-", dir=output_path.parent
    ) as temporary_dir:
        temporary_dir_path = Path(temporary_dir)
        spool_path = temporary_dir_path / "biosample_rows.tsv"
        temporary_output_path = temporary_dir_path / output_path.name
        temporary_provenance_path = temporary_dir_path / provenance_path.name

        with spool_path.open("w", newline="", encoding="utf-8") as spool_stream:
            writer = csv.writer(spool_stream, delimiter="\t")
            writer.writerow(INTERMEDIATE_COLUMNS)
            logger.info("Parsing %s...", paths.DEFAULT_BIOSAMPLE_SNAPSHOT_PATH)
            records = process_biosample_xml(
                str(paths.DEFAULT_BIOSAMPLE_SNAPSHOT_PATH),
                selection_config.evaluate,
                counters,
                included_accessions=taxon_assignment_by_accession,
                on_skipped_accession=_count_skipped,
            )
            for record in records:
                for decision in record.decisions:
                    review_worklists.observe(decision, accession=record.accession)
                assignment = taxon_assignment_by_accession[record.accession]
                taxon_match = assignment.taxon_match or taxonomy.compare_unregistered_organism(
                    record.organism_taxid, assignment.taxon_key
                )
                extracted_metadata_values = extracted_metadata_row(
                    accession=record.accession,
                    assignment=assignment,
                    ncbi_organism=record.organism_name,
                    taxon_match=taxon_match,
                    bioproject_links=_encode_bioproject_links(record.bioproject_links),
                    bioproject_accession="",
                    decisions=record.decisions,
                )
                if extracted_metadata_values is not None:
                    writer.writerow(extracted_metadata_values)
                    extracted_record_count += 1
                    taxon_assignment_counts[assignment.taxon_source, taxon_match] += 1
                    linked_project_ids.update(link.project_id for link in record.bioproject_links)
                    expected_project_accessions.update(
                        accession
                        for link in record.bioproject_links
                        for accession in (link.label, link.submission_id)
                        if accession
                    )
                    for cell in assignment.bioproject_accessions:
                        expected_project_accessions.update(_split_projects(cell))

        accession_by_bioproject_id, absent_project_accessions = resolve_bioproject_accessions(
            paths.DEFAULT_BIOPROJECT_SNAPSHOT_PATH,
            linked_project_ids,
            expected_project_accessions,
        )
        _write_resolved_rows(
            spool_path,
            temporary_output_path,
            taxon_assignment_by_accession,
            accession_by_bioproject_id,
            absent_project_accessions,
        )

        provenance = ExtractedMetadataProvenance.create(
            biosample_manifest_path=paths.DEFAULT_BIOSAMPLE_MANIFEST_PATH,
            bioproject_manifest_path=paths.DEFAULT_BIOPROJECT_MANIFEST_PATH,
            extracted_metadata_path=temporary_output_path,
        )
        provenance.write(temporary_provenance_path)

        review_worklist_paths = review_worklists.write(output_path.parent)
        if review_worklists.unreviewed_count:
            logger.warning(
                "Unreviewed metadata attributes were excluded. See unreviewed_attributes.tsv"
            )
        review_worklists.log_automatic_rejections(logger)
        logger.info(
            "Dropped with an unlisted genome result and an unregistered submission: %d",
            dropped_unlisted_count,
        )
        logger.info("Selection summary: %s", counters.summary())

        os.replace(temporary_output_path, output_path)
        os.replace(temporary_provenance_path, provenance_path)
    return ExtractionReport(
        prepared_input_paths=(
            paths.DEFAULT_BIOSAMPLE_SNAPSHOT_PATH,
            paths.DEFAULT_BIOPROJECT_SNAPSHOT_PATH,
        ),
        extracted_metadata_path=output_path,
        extracted_record_count=extracted_record_count,
        counters=counters,
        automatic_rejection_counts=review_worklists.automatic_rejection_counts,
        unreviewed_count=review_worklists.unreviewed_count,
        uncertain_count=review_worklists.uncertain_count,
        review_worklist_paths=review_worklist_paths,
        biosample_snapshot_id=snapshot_pair.biosample.snapshot_id,
        bioproject_snapshot_id=snapshot_pair.bioproject.snapshot_id,
        metadata_reference_date=snapshot_pair.metadata_reference_date,
        extracted_metadata_provenance_path=provenance_path,
        dropped_unlisted_count=dropped_unlisted_count,
        taxon_assignment_counts=taxon_assignment_counts,
    )


def _encode_bioproject_links(links: tuple[BioProjectLink, ...]) -> str:
    return json.dumps([list(link) for link in links], separators=(",", ":"))


def _decode_bioproject_links(column: str) -> list[BioProjectLink]:
    if not column:
        return []
    return [BioProjectLink(*fields) for fields in json.loads(column)]


def _resolve_bioproject_link(
    link: BioProjectLink, accession_by_bioproject_id: dict[str, str]
) -> tuple[str, str]:
    resolved = accession_by_bioproject_id.get(link.project_id, "")
    if resolved:
        return resolved, "id"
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


def _write_resolved_rows(
    spool_path: Path,
    output_path: Path,
    assignments: dict[str, TaxonAssignment],
    accession_by_bioproject_id: dict[str, str],
    absent_project_accessions: frozenset[str],
) -> None:
    with (
        spool_path.open(newline="", encoding="utf-8") as input_stream,
        output_path.open("w", newline="", encoding="utf-8") as output_stream,
    ):
        reader = csv.DictReader(input_stream, delimiter="\t")
        writer = csv.DictWriter(
            output_stream,
            fieldnames=COLUMNS,
            delimiter="\t",
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        link_outcomes: Counter[str] = Counter()
        routes: Counter[tuple[str, str]] = Counter()
        absent_projects: set[str] = set()
        records_with_absent_projects = 0
        for row in reader:
            linked_projects: set[str] = set()
            for link in _decode_bioproject_links(row["bioproject_links"]):
                accession, outcome = _resolve_bioproject_link(link, accession_by_bioproject_id)
                link_outcomes[outcome] += 1
                if accession:
                    linked_projects.add(accession)
            run_projects, assembly_projects = map(
                _split_projects, assignments[row["accession"]].bioproject_accessions
            )
            submission_projects = linked_projects | run_projects or assembly_projects
            if linked_projects:
                route = "xml plus runs" if run_projects - linked_projects else "xml only"
            elif run_projects:
                route = "runs only"
            else:
                route = "genbank fallback" if assembly_projects else "empty"
            routes[route, _accession_prefix(row["accession"])] += 1
            if absent := submission_projects & absent_project_accessions:
                absent_projects.update(absent)
                records_with_absent_projects += 1
            row["bioproject_accession"] = "||".join(sorted(submission_projects))
            writer.writerow(row)
    logger.info(
        "Linked BioProjects resolved by ID: %d, by label: %d, by submission_id: %d, dropped: %d",
        link_outcomes["id"],
        link_outcomes["label"],
        link_outcomes["submission_id"],
        link_outcomes["dropped"],
    )
    for route in PROJECT_ROUTES:
        logger.info(
            "BioProject route %s: %s",
            route,
            ", ".join(
                f"{prefix}: {routes[route, prefix]}"
                for prefix in (*BIOSAMPLE_ACCESSION_PREFIXES, UNKNOWN_ACCESSION_PREFIX)
            ),
        )
    logger.info(
        "Published BioProjects absent from the BioProject snapshot: %d, on %d records",
        len(absent_projects),
        records_with_absent_projects,
    )
