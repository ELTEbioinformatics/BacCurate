"""Filter SRA, GenBank, and RefSeq bulk reports to in-scope BioSamples."""

from __future__ import annotations

import csv
import hashlib
import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from baccurate.adapters.compressed_io import open_deterministic_gzip_text
from baccurate.adapters.staging import staged_outputs
from baccurate.bioproject_accession import well_formed_bioproject_accession
from baccurate.preparation.ani import MISSING_REPORT_VALUES
from baccurate.preparation.inputs import latest_mtime_date, require_files
from baccurate.preparation.scope import ScopeInputs, build_closure, find_id_lists, load_scope
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest
from baccurate.snapshots import SNAPSHOTS, SRA_RUN_EXPERIMENTS_FILE

log = logging.getLogger(__name__)

SRA_SUBMISSION_PROJECT_TYPES = frozenset({"RUN", "EXPERIMENT"})
RUN_EXPERIMENT_COLUMNS = ("sra_run_accession", "sra_experiment_accession")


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
    experiment_by_run: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _BulkReport:
    label: str
    sequence_table: tuple[str, str]
    filter_report: Callable[[Path, set[str], bool], _FilterResult]
    bioproject_table: tuple[str, str] | None = None
    run_experiments_file: str | None = None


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
    experiment_by_run: dict[str, str] = {}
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
            experiment_by_run[row["Accession"]] = row["Experiment"]
            accepted_rows += 1
    return _FilterResult(
        sequence_accessions_by_biosample=sequence_accessions_by_biosample,
        bioprojects=bioprojects,
        exclusions=exclusions,
        accepted_rows=accepted_rows,
        snapshot_sha256=snapshot_digest.hexdigest(),
        experiment_by_run=experiment_by_run,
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
        filter_report=_filter_sra,
        bioproject_table=("sra_bioprojects.tsv.gz", "sra_bioproject_accessions"),
        run_experiments_file=SRA_RUN_EXPERIMENTS_FILE,
    ),
    "genbank": _BulkReport(
        label="GenBank",
        sequence_table=("genbank_assemblies.tsv.gz", "genbank_assembly_accessions"),
        filter_report=_filter_assembly,
        bioproject_table=("genbank_bioprojects.tsv.gz", "genbank_bioproject_accessions"),
    ),
    "refseq": _BulkReport(
        label="RefSeq",
        sequence_table=("refseq_assemblies.tsv.gz", "refseq_assembly_accessions"),
        # Skip bioprojects: RefSeq uses annotation project PRJNA224116.
        filter_report=_filter_assembly,
    ),
}


def _write_intermediate(
    path: Path, columns: tuple[str, str], value_by_key: Mapping[str, str]
) -> None:
    with open_deterministic_gzip_text(path) as text_stream:
        writer = csv.writer(text_stream, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(sorted(value_by_key.items()))


def _join_accessions(accessions_by_biosample: Mapping[str, set[str]]) -> dict[str, str]:
    return {
        biosample_accession: ",".join(sorted(accessions))
        for biosample_accession, accessions in accessions_by_biosample.items()
    }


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


def _load_biosample_scope(id_lists_dir: Path, scope_inputs: ScopeInputs) -> set[str]:
    if not id_lists_dir.is_dir():
        raise FileNotFoundError(f"required input directory not found: {id_lists_dir}")
    taxon_key_tsv_paths = find_id_lists(id_lists_dir, scope_inputs.taxon_registry, log).values()
    for tsv_path in taxon_key_tsv_paths:
        log.info("taxon-key TSV: %s | sha256: %s", tsv_path, sha256_file(tsv_path))
    return load_scope(
        _load_taxon_key_biosample_accessions(taxon_key_tsv_paths),
        scope_inputs=scope_inputs,
        closure=build_closure(scope_inputs, log).taxon_key_by_taxid,
        log=log,
    ).accessions


def _write_report_outputs(
    key: str,
    report: _BulkReport,
    snapshot_path: Path,
    manifest_path: Path,
    output_dir: Path,
    biosample_accessions: set[str],
) -> None:
    spec = SNAPSHOTS[key]
    retrieved_on = latest_mtime_date(snapshot_path)
    log.info("%s retrieved_on: %s", report.label, retrieved_on)
    result = report.filter_report(
        snapshot_path, biosample_accessions, report.bioproject_table is not None
    )
    _log_result(report, snapshot_path, result)
    name, column = report.sequence_table
    tables = [
        (name, ("accession", column), _join_accessions(result.sequence_accessions_by_biosample))
    ]
    if report.bioproject_table:
        name, column = report.bioproject_table
        projects = _join_accessions(result.bioprojects.accessions_by_biosample)
        tables.append((name, ("accession", column), projects))
    if report.run_experiments_file:
        tables.append(
            (report.run_experiments_file, RUN_EXPERIMENT_COLUMNS, result.experiment_by_run)
        )
    with staged_outputs() as stage:
        for output_name, columns, value_by_key in tables:
            staged_path = stage(output_dir / output_name)
            _write_intermediate(staged_path, columns, value_by_key)
            log.info(
                "%s intermediate: %s | sha256: %s",
                report.label,
                output_dir / output_name,
                sha256_file(staged_path),
            )
        SnapshotManifest(
            snapshot_id=f"{spec.snapshot_id_prefix}-{retrieved_on.isoformat()}",
            provider=spec.provider,
            url=spec.url,
            retrieved_on=retrieved_on,
            snapshot_as_of=spec.snapshot_as_of,
            file=SnapshotFile(name=snapshot_path.name, sha256=result.snapshot_sha256),
        ).write(stage(manifest_path))
    log.info("%s manifest: %s", report.label, manifest_path)


def build(
    *,
    snapshot_paths: Mapping[str, Path],
    manifest_paths: Mapping[str, Path],
    id_lists_dir: Path,
    scope_inputs: ScopeInputs,
    output_dir: Path,
) -> None:
    """Write the intermediates and snapshot manifest of each report in snapshot_paths.

    retrieved_on is each snapshot's UTC mtime date.
    """
    require_files(
        scope_inputs.ani_path,
        scope_inputs.atb_path,
        scope_inputs.nodes_dmp,
        *snapshot_paths.values(),
    )
    biosample_accessions = _load_biosample_scope(id_lists_dir, scope_inputs)
    for key, snapshot_path in snapshot_paths.items():
        _write_report_outputs(
            key,
            BULK_REPORTS[key],
            snapshot_path,
            manifest_paths[key],
            output_dir,
            biosample_accessions,
        )
