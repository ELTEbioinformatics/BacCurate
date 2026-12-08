"""Build the AllTheBacteria metadata table and its snapshot manifest.

Normalizes every row of the AllTheBacteria 2025-05 species_calls.tsv.gz snapshot into the columns
accession, atb_species, and atb_hq, sorted by accession.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import tempfile
import zlib
from datetime import UTC, date, datetime
from pathlib import Path

from baccurate.adapters.compressed_io import open_deterministic_gzip_text, open_text
from baccurate.paths import DEFAULT_ATB_MANIFEST_PATH, DEFAULT_ATB_SNAPSHOT_PATH, RAW_DIR
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest
from baccurate.run.logging import script_logging
from baccurate.taxon_registry.species_label_matching import NA

log = logging.getLogger("build_atb_metadata")

DEFAULT_OUTPUT_PATH = RAW_DIR / "atb_2025-05.tsv.gz"
DEFAULT_SNAPSHOT_ID = "allthebacteria-species-calls-2025-05"
DEFAULT_URL = "https://osf.io/download/699f15825f818865268accd2/"
REQUIRED_COLUMNS = ("sample_accession", "sylph_species", "HQ")
OUTPUT_COLUMNS = ("accession", "atb_species", "atb_hq")
ATB_HQ_BY_FLAG = {"T": "true", "F": "false"}


def normalize_species_calls(path: Path) -> tuple[dict[str, str], int, int, int]:
    """Return ({accession: tsv_line}, unknown_rows, rows_with_species, hq_rows)."""
    with open_text(path, newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, None) or []
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in header]
        if missing_columns:
            raise ValueError(f"{path}: missing required columns {missing_columns}")
        column_count = len(header)
        accession_index = header.index("sample_accession")
        species_index = header.index("sylph_species")
        hq_index = header.index("HQ")

        rows_by_accession: dict[str, str] = {}
        unknown_rows = 0
        rows_with_species = 0
        hq_rows = 0
        for row in reader:
            if len(row) != column_count:
                raise ValueError(
                    f"{path}:{reader.line_num}: expected {column_count} columns, got {len(row)}"
                )
            accession = row[accession_index].strip()
            if not accession:
                raise ValueError(f"{path}:{reader.line_num}: blank sample_accession")
            if accession in rows_by_accession:
                raise ValueError(
                    f"{path}:{reader.line_num}: duplicate sample_accession {accession}"
                )
            raw_species = row[species_index]
            if not raw_species.strip():
                raise ValueError(f"{path}:{reader.line_num}: empty sylph_species")
            hq = ATB_HQ_BY_FLAG.get(row[hq_index])
            if hq is None:
                raise ValueError(
                    f"{path}:{reader.line_num}: HQ must be T or F, got {row[hq_index]!r}"
                )
            if raw_species == "unknown":
                unknown_rows += 1
                atb_species = NA
            else:
                atb_species = raw_species
                if atb_species != NA:
                    rows_with_species += 1
            if hq == "true":
                hq_rows += 1
            rows_by_accession[accession] = f"{accession}\t{atb_species}\t{hq}\n"
    return rows_by_accession, unknown_rows, rows_with_species, hq_rows


def _write_table(path: Path, rows_by_accession: dict[str, str]) -> None:
    with open_deterministic_gzip_text(path) as text_stream:
        text_stream.write("\t".join(OUTPUT_COLUMNS) + "\n")
        text_stream.writelines(rows_by_accession[acc] for acc in sorted(rows_by_accession))


def _temporary_path(path: Path) -> Path:
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        return Path(handle.name)


def build(
    *,
    input_path: Path,
    output_path: Path,
    manifest_path: Path,
    retrieved_on: date,
    snapshot_id: str = DEFAULT_SNAPSHOT_ID,
    url: str = DEFAULT_URL,
) -> None:
    """Write the normalized table and the snapshot manifest, or neither."""
    if output_path.suffix != ".gz":
        raise ValueError(f"{output_path}: output path must end with .gz")
    input_sha256 = sha256_file(input_path)
    log.info("input: %s | sha256: %s", input_path, input_sha256)
    log.info("retrieved_on: %s", retrieved_on)
    rows_by_accession, unknown_rows, rows_with_species, hq_rows = normalize_species_calls(
        input_path
    )
    total_rows = len(rows_by_accession)
    log.info("rows: %d | normalized from unknown to NA: %d", total_rows, unknown_rows)
    log.info("atb_species != NA: %d", rows_with_species)
    log.info("atb_hq = true: %d | atb_hq = false: %d", hq_rows, total_rows - hq_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[Path, Path]] = []
    try:
        staged_output_path = _temporary_path(output_path)
        staged.append((staged_output_path, output_path))
        _write_table(staged_output_path, rows_by_accession)
        output_sha256 = sha256_file(staged_output_path)
        staged_manifest_path = _temporary_path(manifest_path)
        staged.append((staged_manifest_path, manifest_path))
        SnapshotManifest(
            snapshot_id=snapshot_id,
            provider="AllTheBacteria",
            url=url,
            retrieved_on=retrieved_on,
            snapshot_as_of=None,
            file=SnapshotFile(name=input_path.name, sha256=input_sha256),
        ).write(staged_manifest_path)
        for staged_path, path in staged:
            os.replace(staged_path, path)
    finally:
        for staged_path, _ in staged:
            staged_path.unlink(missing_ok=True)
    log.info("output: %s | sha256: %s", output_path, output_sha256)
    log.info("manifest: %s", manifest_path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input", type=Path, default=DEFAULT_ATB_SNAPSHOT_PATH, help="species_calls.tsv.gz"
    )
    ap.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="output gzipped table (.tsv.gz)"
    )
    ap.add_argument(
        "--manifest-path", type=Path, default=DEFAULT_ATB_MANIFEST_PATH, help="snapshot manifest"
    )
    ap.add_argument(
        "--retrieved-on",
        type=date.fromisoformat,
        help="YYYY-MM-DD; defaults to the UTC date of the input's modification time",
    )
    ap.add_argument("--snapshot-id", default=DEFAULT_SNAPSHOT_ID)
    ap.add_argument("--url", default=DEFAULT_URL)
    args = ap.parse_args(argv)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with script_logging(log, args.output.parent / "build_atb_metadata.log"):
        try:
            retrieved_on = (
                args.retrieved_on or datetime.fromtimestamp(args.input.stat().st_mtime, UTC).date()
            )
            build(
                input_path=args.input,
                output_path=args.output,
                manifest_path=args.manifest_path,
                retrieved_on=retrieved_on,
                snapshot_id=args.snapshot_id,
                url=args.url,
            )
        except (OSError, ValueError, EOFError, zlib.error) as error:
            log.error("build failed: %s", error)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
