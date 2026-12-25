"""Build the accepted ANI species table from NCBI's ANI report."""

from __future__ import annotations

import csv
import logging
import math
from collections.abc import Iterator, Mapping
from datetime import UTC, date, datetime
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import NamedTuple

from baccurate.adapters.compressed_io import open_deterministic_gzip_text, open_text
from baccurate.adapters.script_logging import script_logging
from baccurate.preparation.prerequisites import require_files
from baccurate.preparation.staging import staged_outputs
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import MultiFileSnapshotManifest, SnapshotFile

log = logging.getLogger(__name__)

DEFAULT_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/"
DEFAULT_SNAPSHOT_ID_PREFIX = "ncbi-ani"
DEFAULT_ANI_THRESHOLD = 96.0
MIN_QUERY_COVERAGE = 50.0
MISSING_REPORT_VALUES = frozenset({"", "-", "na"})
REPORT_COLUMNS = (
    "genbank-accession",
    "excluded-from-refseq",
    "best-match-species-taxid",
    "best-match-species-name",
    "best-match-type-ANI",
    "best-match-type-qcoverage",
    "best-match-status",
)
THRESHOLD_COLUMNS = ("species-taxid", "ani-threshold")
ASSEMBLY_SUMMARY_COLUMNS = ("assembly_accession", "biosample")
ANI_SPECIES_COLUMNS = ("accession", "assembly_accession", "species_taxid", "ani_species", "ani")


class _Match(NamedTuple):
    species_taxid: str
    species_name: str
    ani: str


class AniSpecies(NamedTuple):
    name: str
    taxid: int


def _read_rows(path: Path, columns: tuple[str, ...]) -> Iterator[tuple[str, list[str]]]:
    with open_text(path, newline="\n") as stream:
        header: list[str] | None = None
        for line_num, line in enumerate(stream, start=1):
            location = f"{path}:{line_num}"
            fields = line.rstrip("\r\n").split("\t")
            if header is None:
                if line.startswith("##"):
                    continue
                header = [fields[0].lstrip("# "), *fields[1:]]
                missing_columns = [column for column in columns if column not in header]
                if missing_columns:
                    raise ValueError(f"{location}: missing required columns {missing_columns}")
                indexes = [header.index(column) for column in columns]
                continue
            if len(fields) != len(header):
                raise ValueError(f"{location}: expected {len(header)} columns, got {len(fields)}")
            yield location, [fields[index] for index in indexes]
        if header is None:
            raise ValueError(f"{path}:1: missing header row")


def _parse_percent(value: str, location: str) -> float:
    try:
        percent = float(value)
    except ValueError:
        percent = math.nan
    if not math.isfinite(percent):
        raise ValueError(f"{location}: expected a percentage, got {value!r}")
    return percent


def _read_accepted_matches(report_path: Path, thresholds_path: Path) -> dict[str, _Match]:
    thresholds = {
        taxid: _parse_percent(threshold, location)
        for location, (taxid, threshold) in _read_rows(thresholds_path, THRESHOLD_COLUMNS)
    }
    matches: dict[str, _Match] = {}
    report_rows = contaminated = low_query_coverage = 0
    for location, row in _read_rows(report_path, REPORT_COLUMNS):
        assembly, exclusions, taxid, name, ani, query_coverage, status = row
        report_rows += 1
        if ani == "na" or status == "low-coverage":
            continue
        if _parse_percent(ani, location) < thresholds.get(taxid, DEFAULT_ANI_THRESHOLD):
            continue
        if "contaminated" in exclusions.split("; "):
            contaminated += 1
            continue
        if _parse_percent(query_coverage, location) < MIN_QUERY_COVERAGE:
            low_query_coverage += 1
            continue
        if not taxid.isdecimal() or name.casefold() in MISSING_REPORT_VALUES:
            raise ValueError(f"{location}: accepted match without a species taxid and name")
        if assembly in matches:
            raise ValueError(f"{location}: duplicate genbank-accession {assembly}")
        matches[assembly] = _Match(taxid, name, ani)
    log.info(
        "report rows: %d | rejected as contaminated: %d | rejected by query coverage: %d | "
        "accepted matches: %d",
        report_rows,
        contaminated,
        low_query_coverage,
        len(matches),
    )
    return matches


def _without_version(assembly: str) -> str:
    return assembly.partition(".")[0]


def _join_biosamples(
    matches: dict[str, _Match], assembly_summary_path: Path
) -> list[tuple[str, ...]]:
    unversioned_matches = {_without_version(assembly) for assembly in matches}
    biosample_by_assembly: dict[str, str] = {}
    biosample_by_unversioned: dict[str, str] = {}
    for _, (assembly, biosample) in _read_rows(assembly_summary_path, ASSEMBLY_SUMMARY_COLUMNS):
        if assembly in matches:
            biosample_by_assembly[assembly] = biosample
        unversioned = _without_version(assembly)
        if unversioned in unversioned_matches:
            biosample_by_unversioned[unversioned] = biosample

    rows: list[tuple[str, ...]] = []
    joined_without_version = not_found = without_biosample = 0
    for assembly, match in matches.items():
        biosample = biosample_by_assembly.get(assembly)
        if biosample is None:
            biosample = biosample_by_unversioned.get(_without_version(assembly))
            if biosample is None:
                not_found += 1
                continue
            joined_without_version += 1
        if biosample.casefold() in MISSING_REPORT_VALUES:
            without_biosample += 1
            continue
        rows.append((biosample, assembly, *match))
    log.info(
        "assemblies joined on full accession: %d | joined without version: %d | not found: %d",
        len(biosample_by_assembly),
        joined_without_version,
        not_found,
    )
    log.info("joined assemblies without a BioSample: %d", without_biosample)
    rows.sort()
    return rows


def build(
    *,
    report_path: Path,
    thresholds_path: Path,
    assembly_summary_path: Path,
    output_path: Path,
    manifest_path: Path,
    retrieved_on: date,
) -> None:
    """Write the ANI species table and snapshot manifest, or neither."""
    if output_path.suffix != ".gz":
        raise ValueError(f"{output_path}: output path must end with .gz")
    sha256_by_path = {
        path: sha256_file(path) for path in (report_path, thresholds_path, assembly_summary_path)
    }
    for path, sha256 in sha256_by_path.items():
        log.info("input: %s | sha256: %s", path, sha256)
    log.info("retrieved_on: %s", retrieved_on)
    rows = _join_biosamples(
        _read_accepted_matches(report_path, thresholds_path), assembly_summary_path
    )
    log.info("rows: %d | BioSamples: %d", len(rows), len({row[0] for row in rows}))

    with staged_outputs() as stage:
        staged_output_path = stage(output_path)
        with open_deterministic_gzip_text(staged_output_path) as text_stream:
            writer = csv.writer(
                text_stream,
                delimiter="\t",
                lineterminator="\n",
                quoting=csv.QUOTE_NONE,
                quotechar=None,
            )
            writer.writerow(ANI_SPECIES_COLUMNS)
            writer.writerows(rows)
        output_sha256 = sha256_file(staged_output_path)
        MultiFileSnapshotManifest(
            snapshot_id=f"{DEFAULT_SNAPSHOT_ID_PREFIX}-{retrieved_on.isoformat()}",
            provider="NCBI Assembly",
            url=DEFAULT_URL,
            retrieved_on=retrieved_on,
            snapshot_as_of=None,
            files=tuple(
                SnapshotFile(name=path.name, sha256=sha256_by_path[path])
                for path in (report_path, thresholds_path)
            ),
        ).write(stage(manifest_path))
    log.info("output: %s | sha256: %s", output_path, output_sha256)
    log.info("manifest: %s", manifest_path)


def prepare(
    *,
    report_path: Path,
    thresholds_path: Path,
    assembly_summary_path: Path,
    output_path: Path,
    manifest_path: Path,
    log_dir: Path | None = None,
    retrieved_on: date | None = None,
) -> int:
    """Run build with file logging. Defaults retrieved_on to the latest ANI file mtime (UTC)."""
    log_dir = log_dir or output_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    with script_logging(log, log_dir / "prepare_ani.log"):
        try:
            require_files(report_path, thresholds_path, assembly_summary_path)
            build(
                report_path=report_path,
                thresholds_path=thresholds_path,
                assembly_summary_path=assembly_summary_path,
                output_path=output_path,
                manifest_path=manifest_path,
                retrieved_on=retrieved_on
                or max(
                    datetime.fromtimestamp(path.stat().st_mtime, UTC).date()
                    for path in (report_path, thresholds_path)
                ),
            )
        except (OSError, ValueError) as error:
            log.error("build failed: %s", error)
            return 1
    return 0


def load_ani_species(
    path: Path, taxon_key_by_taxid: Mapping[int, str]
) -> tuple[dict[str, AniSpecies], int]:
    """Return each BioSample's highest-ANI species and the count skipped for disagreeing assemblies.

    Assemblies agree when they map to one registered taxon or share one unlisted taxid.
    """
    species_by_accession: dict[str, AniSpecies] = {}
    interned_species: dict[AniSpecies, AniSpecies] = {}
    disagreeing = 0
    previous = ""
    rows = _read_rows(path, ("accession", "species_taxid", "ani_species", "ani"))
    for accession, assemblies in groupby(rows, key=lambda row: row[1][0]):
        if accession <= previous:
            raise ValueError(f"{path}: accession {accession!r} is blank or out of order")
        previous = accession
        matches = [
            (_parse_percent(ani, location), AniSpecies(name, int(taxid)))
            for location, (_, taxid, name, ani) in assemblies
        ]
        taxa = {taxon_key_by_taxid.get(species.taxid, species.taxid) for _, species in matches}
        if len(taxa) > 1:
            disagreeing += 1
            continue
        _, best = max(matches, key=itemgetter(0))
        species_by_accession[accession] = interned_species.setdefault(best, best)
    return species_by_accession, disagreeing
