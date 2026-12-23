"""Filter SRA, GenBank, and RefSeq bulk reports to in-scope BioSamples."""

from __future__ import annotations

import csv
import hashlib
import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from baccurate.adapters.compressed_io import open_deterministic_gzip_text
from baccurate.adapters.script_logging import script_logging
from baccurate.extraction.bioproject import well_formed_bioproject_accession
from baccurate.paths import TAXA_YAML
from baccurate.preparation.ani import MISSING_REPORT_VALUES
from baccurate.preparation.prerequisites import require_files
from baccurate.preparation.scope import build_closure, find_id_lists, load_scope
from baccurate.preparation.staging import staged_outputs
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest
from baccurate.taxon_registry.registry import TaxonRegistry, load_taxon_registry

log = logging.getLogger(__name__)

SRA_SUBMISSION_PROJECT_TYPES = frozenset({"RUN", "EXPERIMENT"})


@dataclass(slots=True)
class _BioProjectAccessions:
    accessions_by_biosample: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    rows_by_category: Counter[str] = field(default_factory=Counter)
    malformed_values: int = 0

    def observe(self, biosample_accession: str, value: str | None, row_category: str) -> None:
        accession = well_formed_bioproject_accession(value)
        if accession:
            self.accessions_by_biosample[biosample_accession].add(accession)
            self.rows_by_category[row_category] += 1
        elif (value or "").strip().casefold() not in MISSING_REPORT_VALUES:
            self.malformed_values += 1


@dataclass(frozen=True, slots=True)
class _FilterResult:
    sequence_accessions_by_biosample: dict[str, set[str]]
    bioprojects: _BioProjectAccessions
    exclusions: Counter[str]
    accepted_rows: int
    snapshot_sha256: str


@dataclass(frozen=True, slots=True)
class _BulkReport:
    label: str
    sequence_table: tuple[str, str]
    snapshot_id_prefix: str
    provider: str
    url: str
    filter_report: Callable[[Path, set[str], bool], _FilterResult]
    bioproject_table: tuple[str, str] | None = None


def _hashed_lines(path: Path, snapshot_digest) -> Iterator[str]:
    with path.open("rb") as stream:
        for line in stream:
            snapshot_digest.update(line)
            yield line.decode("utf-8")


def _load_taxon_key_biosample_accessions(tsv_paths: Iterable[Path]) -> set[str]:
    biosample_accessions: set[str] = set()
    for tsv_path in tsv_paths:
        with tsv_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            biosample_accessions.update(row["accession"] for row in reader)
    return biosample_accessions


def _filter_sra(
    snapshot_path: Path,
    biosample_accessions: set[str],
    collect_bioprojects: bool,
) -> _FilterResult:
    # NCBI free-text fields can exceed Python's 128 KiB default.
    csv.field_size_limit(2**31 - 1)
    snapshot_digest = hashlib.sha256()
    reader = csv.DictReader(
        _hashed_lines(snapshot_path, snapshot_digest),
        delimiter="\t",
        quoting=csv.QUOTE_NONE,
    )

    inclusion_checks = (
        ("Type != RUN", lambda row: row["Type"] == "RUN"),
        ("Status != live", lambda row: row["Status"] == "live"),
        ("Visibility != public", lambda row: row["Visibility"] == "public"),
        ("Loaded != 1", lambda row: row["Loaded"] == "1"),
        ("BioSample == -", lambda row: row["BioSample"] != "-"),
        ("ReplacedBy != -", lambda row: row["ReplacedBy"] == "-"),
        (
            "BioSample outside filter set",
            lambda row: row["BioSample"] in biosample_accessions,
        ),
    )
    exclusions: Counter[str] = Counter(dict.fromkeys((reason for reason, _ in inclusion_checks), 0))
    accepted_rows = 0
    sequence_accessions_by_biosample: dict[str, set[str]] = defaultdict(set)
    bioprojects = _BioProjectAccessions()
    for row in reader:
        if (
            collect_bioprojects
            and row["Type"] in SRA_SUBMISSION_PROJECT_TYPES
            and row["BioSample"] in biosample_accessions
        ):
            bioprojects.observe(
                row["BioSample"], row["BioProject"], f"{row['Type']}/{row['Status']}"
            )
        for exclusion_reason, is_included in inclusion_checks:
            if not is_included(row):
                exclusions[exclusion_reason] += 1
                break
        else:
            sequence_accessions_by_biosample[row["BioSample"]].add(row["Accession"])
            accepted_rows += 1
    return _FilterResult(
        sequence_accessions_by_biosample=sequence_accessions_by_biosample,
        bioprojects=bioprojects,
        exclusions=exclusions,
        accepted_rows=accepted_rows,
        snapshot_sha256=snapshot_digest.hexdigest(),
    )


def _filter_assembly(
    snapshot_path: Path,
    biosample_accessions: set[str],
    collect_bioprojects: bool,
) -> _FilterResult:
    snapshot_digest = hashlib.sha256()
    lines = _hashed_lines(snapshot_path, snapshot_digest)
    for line in lines:
        header = line.removeprefix("#").lstrip()
        if header.startswith("assembly_accession\t"):
            fieldnames = header.rstrip("\r\n").split("\t")
            break
    else:
        raise ValueError(f"{snapshot_path}: no assembly_accession header row")

    inclusion_checks = (
        ("version_status != latest", lambda row: row["version_status"] == "latest"),
        ("biosample == na", lambda row: row["biosample"] != "na"),
        (
            "biosample outside filter set",
            lambda row: row["biosample"] in biosample_accessions,
        ),
    )
    exclusions: Counter[str] = Counter(dict.fromkeys((reason for reason, _ in inclusion_checks), 0))
    accepted_rows = 0
    sequence_accessions_by_biosample: dict[str, set[str]] = defaultdict(set)
    bioprojects = _BioProjectAccessions()
    for row in csv.DictReader(lines, fieldnames=fieldnames, delimiter="\t", quoting=csv.QUOTE_NONE):
        for exclusion_reason, is_included in inclusion_checks:
            if not is_included(row):
                exclusions[exclusion_reason] += 1
                break
        else:
            sequence_accessions_by_biosample[row["biosample"]].add(row["assembly_accession"])
            accepted_rows += 1
            if collect_bioprojects:
                bioprojects.observe(row["biosample"], row["bioproject"], row["version_status"])
    return _FilterResult(
        sequence_accessions_by_biosample=sequence_accessions_by_biosample,
        bioprojects=bioprojects,
        exclusions=exclusions,
        accepted_rows=accepted_rows,
        snapshot_sha256=snapshot_digest.hexdigest(),
    )


BULK_REPORTS = {
    "sra": _BulkReport(
        label="SRA",
        sequence_table=("sra_runs.tsv.gz", "sra_run_accessions"),
        snapshot_id_prefix="ncbi-sra-accessions",
        provider="NCBI SRA",
        url="https://ftp.ncbi.nlm.nih.gov/sra/reports/Metadata/SRA_Accessions.tab",
        filter_report=_filter_sra,
        bioproject_table=("sra_bioprojects.tsv.gz", "sra_bioproject_accessions"),
    ),
    "genbank": _BulkReport(
        label="GenBank",
        sequence_table=("genbank_assemblies.tsv.gz", "genbank_assembly_accessions"),
        snapshot_id_prefix="ncbi-assembly-summary-genbank",
        provider="NCBI Assembly",
        url="https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/assembly_summary_genbank.txt",
        filter_report=_filter_assembly,
        bioproject_table=("genbank_bioprojects.tsv.gz", "genbank_bioproject_accessions"),
    ),
    "refseq": _BulkReport(
        label="RefSeq",
        sequence_table=("refseq_assemblies.tsv.gz", "refseq_assembly_accessions"),
        snapshot_id_prefix="ncbi-assembly-summary-refseq",
        provider="NCBI Assembly",
        url="https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/assembly_summary_refseq.txt",
        # Skip bioprojects: RefSeq uses annotation project PRJNA224116.
        filter_report=_filter_assembly,
    ),
}


def _write_intermediate(
    path: Path,
    sequence_accession_column: str,
    sequence_accessions_by_biosample: dict[str, set[str]],
) -> None:
    with open_deterministic_gzip_text(path) as text_stream:
        writer = csv.writer(text_stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("accession", sequence_accession_column))
        for biosample_accession in sorted(sequence_accessions_by_biosample):
            writer.writerow(
                (
                    biosample_accession,
                    ",".join(sorted(sequence_accessions_by_biosample[biosample_accession])),
                )
            )


def _log_result(report: _BulkReport, snapshot_path: Path, result: _FilterResult) -> None:
    log.info("%s snapshot: %s | sha256: %s", report.label, snapshot_path, result.snapshot_sha256)
    log.info(
        "%s exclusions: %s",
        report.label,
        " | ".join(f"{key}: {value}" for key, value in result.exclusions.items()),
    )
    log.info("%s accepted rows: %d", report.label, result.accepted_rows)
    log.info(
        "%s emitted BioSample accessions: %d",
        report.label,
        len(result.sequence_accessions_by_biosample),
    )
    if report.bioproject_table:
        log.info(
            "%s rows with a BioProject: %s",
            report.label,
            " | ".join(
                f"{key}: {value}"
                for key, value in sorted(result.bioprojects.rows_by_category.items())
            ),
        )
        log.info(
            "%s malformed BioProject values: %d", report.label, result.bioprojects.malformed_values
        )
        log.info(
            "%s emitted BioProject BioSample accessions: %d",
            report.label,
            len(result.bioprojects.accessions_by_biosample),
        )


def _load_biosample_scope(
    *,
    id_lists_dir: Path,
    ani_path: Path,
    atb_path: Path,
    nodes_dmp: Path,
    merged_dmp: Path,
    taxon_registry: TaxonRegistry,
) -> set[str]:
    if not id_lists_dir.is_dir():
        raise FileNotFoundError(f"required input directory not found: {id_lists_dir}")
    taxon_key_tsv_paths = find_id_lists(id_lists_dir, taxon_registry, log).values()
    for tsv_path in taxon_key_tsv_paths:
        log.info("taxon-key TSV: %s | sha256: %s", tsv_path, sha256_file(tsv_path))
    return load_scope(
        _load_taxon_key_biosample_accessions(taxon_key_tsv_paths),
        ani_path=ani_path,
        atb_path=atb_path,
        closure=build_closure(nodes_dmp, merged_dmp, taxon_registry, log),
        taxon_registry=taxon_registry,
        log=log,
    ).accessions


def _write_report_outputs(
    report: _BulkReport,
    snapshot_path: Path,
    manifest_path: Path,
    output_dir: Path,
    biosample_accessions: set[str],
) -> None:
    retrieved_on = datetime.fromtimestamp(snapshot_path.stat().st_mtime, UTC).date()
    log.info("%s retrieved_on: %s", report.label, retrieved_on)
    result = report.filter_report(
        snapshot_path, biosample_accessions, report.bioproject_table is not None
    )
    _log_result(report, snapshot_path, result)
    tables = [(*report.sequence_table, result.sequence_accessions_by_biosample)]
    if report.bioproject_table:
        tables.append((*report.bioproject_table, result.bioprojects.accessions_by_biosample))
    with staged_outputs() as stage:
        for output_name, column, accessions_by_biosample in tables:
            staged_path = stage(output_dir / output_name)
            _write_intermediate(staged_path, column, accessions_by_biosample)
            log.info(
                "%s intermediate: %s | sha256: %s",
                report.label,
                output_dir / output_name,
                sha256_file(staged_path),
            )
        SnapshotManifest(
            snapshot_id=f"{report.snapshot_id_prefix}-{retrieved_on.isoformat()}",
            provider=report.provider,
            url=report.url,
            retrieved_on=retrieved_on,
            snapshot_as_of=None,
            file=SnapshotFile(name=snapshot_path.name, sha256=result.snapshot_sha256),
        ).write(stage(manifest_path))
    log.info("%s manifest: %s", report.label, manifest_path)


def build(
    *,
    snapshot_paths: Mapping[str, Path],
    manifest_paths: Mapping[str, Path],
    id_lists_dir: Path,
    ani_path: Path,
    atb_path: Path,
    nodes_dmp: Path,
    merged_dmp: Path,
    output_dir: Path,
    taxon_registry: TaxonRegistry,
) -> None:
    """Write the intermediates and snapshot manifest of each report in snapshot_paths.

    retrieved_on is each snapshot's UTC mtime date.
    """
    require_files(ani_path, atb_path, nodes_dmp, *snapshot_paths.values())
    biosample_accessions = _load_biosample_scope(
        id_lists_dir=id_lists_dir,
        ani_path=ani_path,
        atb_path=atb_path,
        nodes_dmp=nodes_dmp,
        merged_dmp=merged_dmp,
        taxon_registry=taxon_registry,
    )
    for key, snapshot_path in snapshot_paths.items():
        _write_report_outputs(
            BULK_REPORTS[key], snapshot_path, manifest_paths[key], output_dir, biosample_accessions
        )


def prepare(
    *,
    snapshot_paths: Mapping[str, Path],
    manifest_paths: Mapping[str, Path],
    id_lists_dir: Path,
    ani_path: Path,
    atb_path: Path,
    nodes_dmp: Path,
    merged_dmp: Path,
    output_dir: Path,
    log_dir: Path | None = None,
    taxa_yaml_path: Path = TAXA_YAML,
) -> int:
    """Run build with a log beside output_dir and return the exit status."""
    log_dir = log_dir or output_dir.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    with script_logging(log, log_dir / "prepare_accessions.log"):
        try:
            build(
                snapshot_paths=snapshot_paths,
                manifest_paths=manifest_paths,
                id_lists_dir=id_lists_dir,
                ani_path=ani_path,
                atb_path=atb_path,
                nodes_dmp=nodes_dmp,
                merged_dmp=merged_dmp,
                output_dir=output_dir,
                taxon_registry=load_taxon_registry(taxa_yaml_path),
            )
        except (OSError, ValueError) as error:
            log.error("build failed: %s", error)
            return 1
    return 0
