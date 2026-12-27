"""Extract the library strategy, source, and platform of SRA runs from NCBI's metadata archive."""

from __future__ import annotations

import csv
import gzip
import logging
import tarfile
from collections import Counter
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import IO, NamedTuple

from lxml import etree

from baccurate.adapters.compressed_io import open_deterministic_gzip_text
from baccurate.adapters.staging import staged_outputs
from baccurate.adapters.tsv import iter_tsv_rows
from baccurate.adapters.xml_elements import iter_xml_elements
from baccurate.preparation.inputs import latest_mtime_date, require_files
from baccurate.preparation.sequence_accessions import RUN_EXPERIMENT_COLUMNS
from baccurate.provenance.sha256 import Sha256Reader, sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest
from baccurate.snapshots import SNAPSHOTS

log = logging.getLogger(__name__)

UNKNOWN = "unknown"
EXPERIMENT_FILE_SUFFIX = ".experiment.xml"
PROGRESS_EVERY = 2_000_000


class Library(NamedTuple):
    library_strategy: str = UNKNOWN
    library_source: str = UNKNOWN
    platform: str = UNKNOWN


SRA_LIBRARY_COLUMNS = ("sra_run_accession", *Library._fields)


def _read_library(experiment: etree._Element) -> Library:
    descriptor = "DESIGN/LIBRARY_DESCRIPTOR"
    platform = experiment.find("PLATFORM/*")
    return Library(
        experiment.findtext(f"{descriptor}/LIBRARY_STRATEGY", "").strip() or UNKNOWN,
        experiment.findtext(f"{descriptor}/LIBRARY_SOURCE", "").strip() or UNKNOWN,
        UNKNOWN if platform is None else platform.tag,
    )


def _check_archive_end(stream: IO[bytes]) -> None:
    """Verify only zero-byte tar padding remains and drain stream to EOF.

    TarFile stops without error on an unreadable header; draining to EOF also triggers
    gzip checksum verification and completes outer SHA-256 hashing.
    """
    has_end_marker = False
    while block := stream.read(1 << 20):
        if block.strip(b"\0"):
            raise ValueError("unreadable tar header before the end of the archive")
        has_end_marker = True
    if not has_end_marker:
        log.warning("the archive has no end-of-archive marker and may be incomplete")


def _iter_experiments(stream: IO[bytes]) -> Iterator[etree._Element]:
    """Yield each experiment of an uncompressed SRA metadata archive."""
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        seen = 0
        while (member := archive.next()) is not None:
            # TarFile keeps every member it has read, which exhausts memory on the full archive.
            archive.members.clear()
            if not member.name.endswith(EXPERIMENT_FILE_SUFFIX):
                continue
            for experiment in iter_xml_elements(
                archive.extractfile(member), "EXPERIMENT", huge_tree=True
            ):
                seen += 1
                if seen % PROGRESS_EVERY == 0:
                    log.info("… %d experiments scanned", seen)
                yield experiment
        _check_archive_end(archive.fileobj)
    log.info("experiments scanned: %d", seen)


def _read_archive(
    archive_path: Path, experiments_in_scope: set[str]
) -> tuple[dict[str, Library], str]:
    """Return (library by in-scope experiment, archive sha256)."""
    library_by_experiment: dict[str, Library] = {}
    conflicting = 0
    with archive_path.open("rb") as raw_stream:
        hashed_stream = Sha256Reader(raw_stream)
        with gzip.GzipFile(fileobj=hashed_stream) as stream:
            for element in _iter_experiments(stream):
                accession = element.get("accession")
                if accession in experiments_in_scope:
                    library = _read_library(element)
                    if library_by_experiment.setdefault(accession, library) != library:
                        conflicting += 1
    log.info(
        "experiments in scope: %d | found: %d | repeated with different values: %d",
        len(experiments_in_scope),
        len(library_by_experiment),
        conflicting,
    )
    return library_by_experiment, hashed_stream.digest.hexdigest()


def _log_counts(libraries: list[Library]) -> None:
    counts = {
        name: Counter(library[index] for library in libraries)
        for index, name in enumerate(Library._fields)
    }
    log.info("SRA runs: %d", len(libraries))
    log.info(
        "unknown %s", " | ".join(f"{name}: {values[UNKNOWN]}" for name, values in counts.items())
    )
    for name, values in counts.items():
        log.info(
            "%s counts: %s",
            name,
            " | ".join(f"{value}: {count}" for value, count in values.most_common()),
        )


def build(
    *,
    archive_path: Path,
    run_experiments_path: Path,
    output_path: Path,
    manifest_path: Path,
    retrieved_on: date | None = None,
) -> None:
    """Write the SRA library table and the archive's snapshot manifest.

    Defaults retrieved_on to the archive's UTC modification date.
    """
    require_files(archive_path, run_experiments_path)
    retrieved_on = retrieved_on or latest_mtime_date(archive_path)
    log.info(
        "run experiments: %s | sha256: %s", run_experiments_path, sha256_file(run_experiments_path)
    )
    experiment_by_run = {
        run: experiment
        for _, (run, experiment) in iter_tsv_rows(run_experiments_path, RUN_EXPERIMENT_COLUMNS)
    }
    log.info("archive: %s (%d bytes)", archive_path, archive_path.stat().st_size)
    library_by_experiment, archive_sha256 = _read_archive(
        archive_path, set(experiment_by_run.values())
    )
    log.info("archive sha256: %s", archive_sha256)
    log.info("retrieved_on: %s", retrieved_on)
    library_by_run = {
        run: library_by_experiment.get(experiment, Library())
        for run, experiment in sorted(experiment_by_run.items())
    }
    _log_counts(list(library_by_run.values()))

    with staged_outputs() as stage:
        staged_output_path = stage(output_path)
        with open_deterministic_gzip_text(staged_output_path) as text_stream:
            writer = csv.writer(text_stream, delimiter="\t", lineterminator="\n")
            writer.writerow(SRA_LIBRARY_COLUMNS)
            writer.writerows((run, *library) for run, library in library_by_run.items())
        output_sha256 = sha256_file(staged_output_path)
        spec = SNAPSHOTS["sra_metadata"]
        SnapshotManifest(
            snapshot_id=f"{spec.snapshot_id_prefix}-{spec.snapshot_as_of}",
            provider=spec.provider,
            url=spec.url,
            retrieved_on=retrieved_on,
            snapshot_as_of=spec.snapshot_as_of,
            file=SnapshotFile(name=archive_path.name, sha256=archive_sha256),
        ).write(stage(manifest_path))
    log.info("output: %s | sha256: %s", output_path, output_sha256)
    log.info("manifest: %s", manifest_path)
