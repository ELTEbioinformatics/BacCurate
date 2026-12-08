"""Create sequence-accession tables from retained NCBI reports.

Combines BioSample accessions from taxon-key TSVs and AllTheBacteria metadata. It then filters retained SRA,
GenBank Assembly, and RefSeq Assembly reports for records linked to those BioSample accessions.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import logging
import os
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

from baccurate.extraction.bioproject import well_formed_bioproject_accession
from baccurate.paths import (
    DEFAULT_ATB_METADATA,
    DEFAULT_GENBANK_ASSEMBLY_MANIFEST_PATH,
    DEFAULT_REFSEQ_ASSEMBLY_MANIFEST_PATH,
    DEFAULT_SRA_MANIFEST_PATH,
    ID_LISTS_DIR,
    RAW_DIR,
    SEQUENCE_ACCESSIONS_DIR,
)
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest

log = logging.getLogger("filter_sequence_accessions")

# --- Constants ---

SRA_SNAPSHOT_PATH = RAW_DIR / "SRA_Accessions.tab"
GENBANK_SNAPSHOT_PATH = RAW_DIR / "assembly_summary_genbank.txt"
REFSEQ_SNAPSHOT_PATH = RAW_DIR / "assembly_summary_refseq.txt"
SRA_SUBMISSION_PROJECT_TYPES = frozenset({"RUN", "EXPERIMENT"})
MISSING_REPORT_VALUES = frozenset({"", "-", "na"})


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
    """Configuration for filtering and writing one NCBI bulk report."""

    label: str
    sequence_table: tuple[str, str]
    manifest_path: Path
    snapshot_id_prefix: str
    provider: str
    url: str
    filter_report: Callable[[Path, set[str], bool], _FilterResult]
    bioproject_table: tuple[str, str] | None = None


# --- Input loading ---


def _hashed_lines(path: Path, snapshot_digest) -> Iterator[str]:
    with path.open("rb") as stream:
        for line in stream:
            snapshot_digest.update(line)
            yield line.decode("utf-8")


def _load_taxon_key_biosample_accessions(directory: Path) -> tuple[set[str], list[Path]]:
    biosample_accessions: set[str] = set()
    taxon_key_tsv_paths: list[Path] = []
    for tsv_path in sorted(directory.glob("*.tsv")):
        with tsv_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if reader.fieldnames is None or "accession" not in reader.fieldnames:
                continue
            biosample_accessions.update(row["accession"] for row in reader)
            taxon_key_tsv_paths.append(tsv_path)
    return biosample_accessions, taxon_key_tsv_paths


def _load_atb_biosample_accessions(metadata_path: Path) -> set[str]:
    with metadata_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        return {row["accession"] for row in reader}


# --- Bulk report filtering ---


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


# --- Output writing ---


def _write_intermediate(
    path: Path,
    sequence_accession_column: str,
    sequence_accessions_by_biosample: dict[str, set[str]],
) -> None:
    with (
        path.open("wb") as raw_stream,
        gzip.GzipFile(fileobj=raw_stream, mode="wb", filename="", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text_stream,
    ):
        writer = csv.writer(text_stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("accession", sequence_accession_column))
        for biosample_accession in sorted(sequence_accessions_by_biosample):
            writer.writerow(
                (
                    biosample_accession,
                    ",".join(sorted(sequence_accessions_by_biosample[biosample_accession])),
                )
            )


def _write_manifest(
    path: Path,
    report: _BulkReport,
    *,
    retrieved_on: date,
    snapshot_path: Path,
    snapshot_sha256: str,
) -> None:
    SnapshotManifest(
        snapshot_id=f"{report.snapshot_id_prefix}-{retrieved_on.isoformat()}",
        provider=report.provider,
        url=report.url,
        retrieved_on=retrieved_on,
        snapshot_as_of=None,
        file=SnapshotFile(name=snapshot_path.name, sha256=snapshot_sha256),
    ).write(path)


def _temporary_path(directory: Path, name: str) -> Path:
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix=f".{name}.", suffix=".tmp", delete=False
    ) as handle:
        return Path(handle.name)


def _write_outputs(
    *,
    report: _BulkReport,
    snapshot_path: Path,
    output_dir: Path,
    retrieved_on: date,
    biosample_accessions: set[str],
) -> None:
    report.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[Path, Path]] = []
    try:
        result = report.filter_report(
            snapshot_path, biosample_accessions, bool(report.bioproject_table)
        )
        log.info(
            "%s snapshot: %s | sha256: %s", report.label, snapshot_path, result.snapshot_sha256
        )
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
        tables = [(*report.sequence_table, result.sequence_accessions_by_biosample)]
        if report.bioproject_table:
            tables.append((*report.bioproject_table, result.bioprojects.accessions_by_biosample))
            log.info(
                "%s rows with a BioProject: %s",
                report.label,
                " | ".join(
                    f"{key}: {value}"
                    for key, value in sorted(result.bioprojects.rows_by_category.items())
                ),
            )
            log.info(
                "%s malformed BioProject values: %d",
                report.label,
                result.bioprojects.malformed_values,
            )
            log.info(
                "%s emitted BioProject BioSample accessions: %d",
                report.label,
                len(result.bioprojects.accessions_by_biosample),
            )
        for output_name, column, accessions_by_biosample in tables:
            temporary_intermediate = _temporary_path(output_dir, output_name)
            staged.append((temporary_intermediate, output_dir / output_name))
            _write_intermediate(temporary_intermediate, column, accessions_by_biosample)
            log.info(
                "%s intermediate: %s | sha256: %s",
                report.label,
                output_dir / output_name,
                sha256_file(temporary_intermediate),
            )
        temporary_manifest_path = _temporary_path(
            report.manifest_path.parent, report.manifest_path.name
        )
        staged.append((temporary_manifest_path, report.manifest_path))
        _write_manifest(
            temporary_manifest_path,
            report,
            retrieved_on=retrieved_on,
            snapshot_path=snapshot_path,
            snapshot_sha256=result.snapshot_sha256,
        )
        for temporary_path, output_path in staged:
            os.replace(temporary_path, output_path)
    finally:
        for temporary_path, _ in staged:
            temporary_path.unlink(missing_ok=True)


BULK_REPORTS = {
    "sra": _BulkReport(
        label="SRA",
        sequence_table=("sra_runs.tsv.gz", "sra_run_accessions"),
        manifest_path=DEFAULT_SRA_MANIFEST_PATH,
        snapshot_id_prefix="ncbi-sra-accessions",
        provider="NCBI SRA",
        url="https://ftp.ncbi.nlm.nih.gov/sra/reports/Metadata/SRA_Accessions.tab",
        filter_report=_filter_sra,
        bioproject_table=("sra_bioprojects.tsv.gz", "sra_bioproject_accessions"),
    ),
    "genbank": _BulkReport(
        label="GenBank",
        sequence_table=("genbank_assemblies.tsv.gz", "genbank_assembly_accessions"),
        manifest_path=DEFAULT_GENBANK_ASSEMBLY_MANIFEST_PATH,
        snapshot_id_prefix="ncbi-assembly-summary-genbank",
        provider="NCBI Assembly",
        url="https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/assembly_summary_genbank.txt",
        filter_report=_filter_assembly,
        bioproject_table=("genbank_bioprojects.tsv.gz", "genbank_bioproject_accessions"),
    ),
    "refseq": _BulkReport(
        label="RefSeq",
        sequence_table=("refseq_assemblies.tsv.gz", "refseq_assembly_accessions"),
        manifest_path=DEFAULT_REFSEQ_ASSEMBLY_MANIFEST_PATH,
        snapshot_id_prefix="ncbi-assembly-summary-refseq",
        provider="NCBI Assembly",
        url="https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/assembly_summary_refseq.txt",
        # Skip bioprojects: RefSeq uses annotation project PRJNA224116.
        filter_report=_filter_assembly,
    ),
}


# --- Execution ---


def _setup_logging() -> None:
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(
        SEQUENCE_ACCESSIONS_DIR.parent / "filter_sequence_accessions.log",
        encoding="utf-8",
    )
    stream_handler = logging.StreamHandler(sys.stdout)
    for handler in (file_handler, stream_handler):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def _close_logging() -> None:
    for handler in log.handlers[:]:
        handler.close()
        log.removeHandler(handler)


def main() -> int:
    """Filter all reports and write intermediate tables and snapshot manifests."""
    report_paths = {
        "sra": SRA_SNAPSHOT_PATH,
        "genbank": GENBANK_SNAPSHOT_PATH,
        "refseq": REFSEQ_SNAPSHOT_PATH,
    }
    SEQUENCE_ACCESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    _setup_logging()
    try:
        for input_path in (
            DEFAULT_ATB_METADATA,
            *report_paths.values(),
        ):
            if not input_path.is_file():
                raise FileNotFoundError(f"required input not found: {input_path}")
        if not ID_LISTS_DIR.is_dir():
            raise FileNotFoundError(f"required input directory not found: {ID_LISTS_DIR}")
        taxon_key_biosample_accessions, taxon_key_tsv_paths = _load_taxon_key_biosample_accessions(
            ID_LISTS_DIR
        )
        atb_biosample_accessions = _load_atb_biosample_accessions(DEFAULT_ATB_METADATA)
        biosample_accessions = taxon_key_biosample_accessions | atb_biosample_accessions
        log.info(
            "ATB metadata: %s | sha256: %s", DEFAULT_ATB_METADATA, sha256_file(DEFAULT_ATB_METADATA)
        )
        for taxon_key_tsv_path in taxon_key_tsv_paths:
            log.info(
                "taxon-key TSV: %s | sha256: %s",
                taxon_key_tsv_path,
                sha256_file(taxon_key_tsv_path),
            )
        log.info("BioSample accession filter set: %d", len(biosample_accessions))
        for report_key, snapshot_path in report_paths.items():
            retrieved_on = datetime.fromtimestamp(snapshot_path.stat().st_mtime, UTC).date()
            log.info("%s retrieved_on: %s", BULK_REPORTS[report_key].label, retrieved_on)
            _write_outputs(
                report=BULK_REPORTS[report_key],
                snapshot_path=snapshot_path,
                output_dir=SEQUENCE_ACCESSIONS_DIR,
                retrieved_on=retrieved_on,
                biosample_accessions=biosample_accessions,
            )
    except (OSError, ValueError) as error:
        log.error("filter failed: %s", error)
        return 1
    finally:
        _close_logging()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
