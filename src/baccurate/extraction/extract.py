"""Extraction of BacCurate-specific BioSample metadata from the NCBI snapshots."""

import csv
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from baccurate import paths, snapshots
from baccurate.adapters.staging import staged_outputs
from baccurate.extraction.bioproject import BioProjectResolver, load_bioproject_accessions
from baccurate.extraction.manual_review import ReviewWorklists
from baccurate.extraction.selection import SelectionConfig
from baccurate.extraction.sra_runs import SraRunCounts
from baccurate.extraction.tables import COLUMNS, extracted_metadata_row
from baccurate.extraction.taxon_assignment import (
    SEQUENCE_COLUMNS,
    TaxonSource,
    load_taxon_assignments,
)
from baccurate.extraction.taxonomy import RegisteredTaxonomy, TaxonMatch
from baccurate.extraction.xml import SelectionCounters, process_biosample_xml
from baccurate.provenance.extracted_metadata import (
    ExtractedMetadataProvenance,
    provenance_path_for,
)
from baccurate.provenance.snapshot_manifest import validate_snapshot_pair
from baccurate.taxon_registry.registry import TaxonRegistry, load_taxon_registry

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ExtractionReport:
    """``dropped_unlisted_count`` spans the snapshot; dropped records have no registered taxon."""

    snapshot_paths: tuple[Path, ...]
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
    sra_run_counts: SraRunCounts = field(default_factory=SraRunCounts)


def run_extraction(
    output_path: Path,
    index_path: Path = paths.DEFAULT_INDEX_TSV,
    taxon_keys: list[str] | None = None,
    *,
    selection_config: SelectionConfig,
    taxon_registry: TaxonRegistry | None = None,
    nodes_dmp: Path | None = None,
    names_dmp: Path | None = None,
) -> ExtractionReport:
    snapshot_pair = validate_snapshot_pair(
        biosample_snapshot_path=paths.DEFAULT_BIOSAMPLE_SNAPSHOT_PATH,
        bioproject_snapshot_path=paths.DEFAULT_BIOPROJECT_SNAPSHOT_PATH,
        biosample_manifest_path=snapshots.manifest_path("biosample"),
        bioproject_manifest_path=snapshots.manifest_path("bioproject"),
    )

    counters = SelectionCounters()
    review_worklists = ReviewWorklists()

    registry = taxon_registry or load_taxon_registry()
    taxonomy = RegisteredTaxonomy.load(
        nodes_dmp=nodes_dmp or paths.DEFAULT_NODES_DMP,
        names_dmp=names_dmp or paths.DEFAULT_NAMES_DMP,
        taxon_registry=registry,
    )
    taxon_assignment_by_accession, dropped_accessions = load_taxon_assignments(
        index_path, registry, taxonomy, taxon_keys
    )

    provenance_path = provenance_path_for(output_path)
    extracted_record_count = 0
    dropped_unlisted_count = 0
    taxon_assignment_counts: Counter[tuple[TaxonSource, TaxonMatch]] = Counter()
    sra_run_counts = SraRunCounts()

    def _count_skipped(accession: str) -> None:
        nonlocal dropped_unlisted_count
        if accession in dropped_accessions:
            dropped_unlisted_count += 1

    logger.info("Loading BioProject accessions from %s", paths.DEFAULT_BIOPROJECT_SNAPSHOT_PATH)
    bioproject_resolver = BioProjectResolver(
        load_bioproject_accessions(paths.DEFAULT_BIOPROJECT_SNAPSHOT_PATH)
    )

    with staged_outputs() as stage:
        staged_output_path = stage(output_path)
        with staged_output_path.open("w", newline="", encoding="utf-8") as output_stream:
            writer = csv.writer(output_stream, delimiter="\t", lineterminator="\n")
            writer.writerow(COLUMNS)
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
                if not any(decision.matches for decision in record.decisions):
                    continue
                assignment = taxon_assignment_by_accession[record.accession]
                taxon_match = assignment.taxon_match or taxonomy.compare_unregistered_organism(
                    record.organism_taxid, assignment.taxon_key
                )
                writer.writerow(
                    extracted_metadata_row(
                        accession=record.accession,
                        assignment=assignment,
                        ncbi_organism=record.organism_name,
                        taxon_match=taxon_match,
                        bioproject_accession=bioproject_resolver.resolve(record, assignment),
                        decisions=record.decisions,
                    )
                )
                sra_run_counts.observe(
                    dict(zip(SEQUENCE_COLUMNS, assignment.sequence_values, strict=True)),
                    record_id=record.accession,
                )
                extracted_record_count += 1
                taxon_assignment_counts[assignment.taxon_source, taxon_match] += 1
        bioproject_resolver.log_summary(logger)

        ExtractedMetadataProvenance.create(
            biosample_manifest_path=snapshots.manifest_path("biosample"),
            bioproject_manifest_path=snapshots.manifest_path("bioproject"),
            extracted_metadata_path=staged_output_path,
        ).write(stage(provenance_path))

        review_worklist_paths = review_worklists.write(output_path.parent)
        if review_worklists.unreviewed_count:
            logger.warning(
                "Unreviewed metadata attributes were excluded. See unreviewed_attributes.tsv"
            )
        review_worklists.log_automatic_rejections(logger)
        logger.info(
            "Dropped with an unregistered genome result and no registered BioSample taxon: %d",
            dropped_unlisted_count,
        )
        logger.info("Selection summary: %s", counters.summary())

    return ExtractionReport(
        snapshot_paths=(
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
        sra_run_counts=sra_run_counts,
    )
