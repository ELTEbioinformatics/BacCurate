"""Build and read the normalized AllTheBacteria metadata table."""

from __future__ import annotations

import logging
import zlib
from collections.abc import Collection
from datetime import UTC, date, datetime
from pathlib import Path
from typing import NamedTuple

from baccurate.adapters.compressed_io import open_deterministic_gzip_text
from baccurate.adapters.script_logging import script_logging
from baccurate.adapters.staging import staged_outputs
from baccurate.adapters.tsv import iter_tsv_rows
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest
from baccurate.taxon_registry.registry import TaxonRegistry
from baccurate.taxon_registry.species_label_matching import (
    NA,
    atb_species_to_taxon_key,
    build_taxon_key_maps,
)

log = logging.getLogger(__name__)

DEFAULT_SNAPSHOT_ID = "allthebacteria-species-calls-2025-05"
DEFAULT_URL = "https://osf.io/download/699f15825f818865268accd2/"
SPECIES_CALLS_COLUMNS = ("sample_accession", "sylph_species", "HQ")
ATB_METADATA_COLUMNS = ("accession", "atb_species", "atb_hq")
ATB_HQ_BY_FLAG = {"T": "true", "F": "false"}
VALID_ATB_HQ = frozenset(ATB_HQ_BY_FLAG.values())


class AtbEntry(NamedTuple):
    atb_species: str
    atb_hq: str


def _validated_accession(
    value: str, seen_accessions: Collection[str], column: str, location: str
) -> str:
    accession = value.strip()
    if not accession:
        raise ValueError(f"{location}: blank {column}")
    if accession in seen_accessions:
        raise ValueError(f"{location}: duplicate {column} {accession}")
    return accession


def _normalize_species_calls(path: Path) -> tuple[dict[str, str], int, int, int]:
    rows_by_accession: dict[str, str] = {}
    unknown_rows = 0
    rows_with_species = 0
    hq_rows = 0
    for location, (accession, sylph_species, flag) in iter_tsv_rows(path, SPECIES_CALLS_COLUMNS):
        accession = _validated_accession(
            accession, rows_by_accession, SPECIES_CALLS_COLUMNS[0], location
        )
        if not sylph_species.strip():
            raise ValueError(f"{location}: empty sylph_species")
        hq = ATB_HQ_BY_FLAG.get(flag)
        if hq is None:
            raise ValueError(f"{location}: HQ must be T or F, got {flag!r}")
        if sylph_species == "unknown":
            atb_species = NA
            unknown_rows += 1
        else:
            atb_species = sylph_species
            if atb_species != NA:
                rows_with_species += 1
        if hq == "true":
            hq_rows += 1
        rows_by_accession[accession] = f"{accession}\t{atb_species}\t{hq}\n"
    return rows_by_accession, unknown_rows, rows_with_species, hq_rows


def _write_table(path: Path, rows_by_accession: dict[str, str]) -> None:
    with open_deterministic_gzip_text(path) as text_stream:
        text_stream.write("\t".join(ATB_METADATA_COLUMNS) + "\n")
        text_stream.writelines(rows_by_accession[acc] for acc in sorted(rows_by_accession))


def build(
    *,
    input_path: Path,
    output_path: Path,
    manifest_path: Path,
    retrieved_on: date,
    snapshot_id: str = DEFAULT_SNAPSHOT_ID,
    url: str = DEFAULT_URL,
) -> None:
    """Write the ATB metadata table and snapshot manifest, or neither."""
    if output_path.suffix != ".gz":
        raise ValueError(f"{output_path}: output path must end with .gz")
    input_sha256 = sha256_file(input_path)
    log.info("input: %s | sha256: %s", input_path, input_sha256)
    log.info("retrieved_on: %s", retrieved_on)
    rows_by_accession, unknown_rows, rows_with_species, hq_rows = _normalize_species_calls(
        input_path
    )
    total_rows = len(rows_by_accession)
    log.info("rows: %d | normalized from unknown to NA: %d", total_rows, unknown_rows)
    log.info("atb_species != NA: %d", rows_with_species)
    log.info("atb_hq = true: %d | atb_hq = false: %d", hq_rows, total_rows - hq_rows)

    with staged_outputs() as stage:
        staged_output_path = stage(output_path)
        _write_table(staged_output_path, rows_by_accession)
        output_sha256 = sha256_file(staged_output_path)
        SnapshotManifest(
            snapshot_id=snapshot_id,
            provider="AllTheBacteria",
            url=url,
            retrieved_on=retrieved_on,
            snapshot_as_of=None,
            file=SnapshotFile(name=input_path.name, sha256=input_sha256),
        ).write(stage(manifest_path))
    log.info("output: %s | sha256: %s", output_path, output_sha256)
    log.info("manifest: %s", manifest_path)


def prepare(
    *,
    input_path: Path,
    output_path: Path,
    manifest_path: Path,
    log_dir: Path | None = None,
    retrieved_on: date | None = None,
    snapshot_id: str = DEFAULT_SNAPSHOT_ID,
    url: str = DEFAULT_URL,
) -> int:
    """Run build with a log next to the output and return the exit status.

    retrieved_on defaults to the UTC date of the input's modification time.
    """
    log_dir = log_dir or output_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    with script_logging(log, log_dir / "prepare_atb.log"):
        try:
            build(
                input_path=input_path,
                output_path=output_path,
                manifest_path=manifest_path,
                retrieved_on=retrieved_on
                or datetime.fromtimestamp(input_path.stat().st_mtime, UTC).date(),
                snapshot_id=snapshot_id,
                url=url,
            )
        except (OSError, ValueError, EOFError, zlib.error) as error:
            log.error("build failed: %s", error)
            return 1
    return 0


def load_atb_index_data(
    atb_path: Path,
    taxon_registry: TaxonRegistry,
    extra_accessions: set[str],
) -> tuple[set[str], dict[str, AtbEntry]]:
    """Return registered ATB accessions, plus metadata for both those and extra_accessions."""
    genus_map, species_map = build_taxon_key_maps(taxon_registry)
    taxon_key_of: dict[str, str] = {}
    seen_accessions: set[str] = set()
    registered_accessions: set[str] = set()
    metadata_by_accession: dict[str, AtbEntry] = {}

    for location, (accession, atb_species, hq) in iter_tsv_rows(atb_path, ATB_METADATA_COLUMNS):
        accession = _validated_accession(
            accession, seen_accessions, ATB_METADATA_COLUMNS[0], location
        )
        seen_accessions.add(accession)
        if hq not in VALID_ATB_HQ:
            raise ValueError(f"{location}: atb_hq must be 'true' or 'false', got {hq!r}")
        atb_species = atb_species.strip()
        if not atb_species:
            raise ValueError(f"{location}: empty atb_species")
        taxon_key = taxon_key_of.get(atb_species)
        if taxon_key is None:
            taxon_key = atb_species_to_taxon_key(atb_species, genus_map, species_map)
            taxon_key_of[atb_species] = taxon_key

        is_registered = taxon_key != NA
        if is_registered:
            registered_accessions.add(accession)
        if is_registered or accession in extra_accessions:
            metadata_by_accession[accession] = AtbEntry(atb_species, hq)

    return registered_accessions, metadata_by_accession
