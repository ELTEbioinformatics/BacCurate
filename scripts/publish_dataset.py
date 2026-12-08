"""Write the files to be published on BacCurate.

1. Takes a run directory under output/ and writes 3 files named
baccurate_metadata_v<version>.<format>: gzip TSV, gzip JSONL, and Parquet.
2. Copies data/reference/ontology/terms.tsv, which the site
reads to nest the terms, to the same run directory.

Usage:
    uv run python scripts/publish_dataset.py output/<run_dir>
"""

from __future__ import annotations

import gzip
import logging
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path

import duckdb

from baccurate.extraction import SEQUENCE_ACCESSION_COLUMNS
from baccurate.paths import DEFAULT_ISOLATION_SOURCE_ONTOLOGY_DIRECTORY, REPO_ROOT
from baccurate.provenance.sha256 import sha256_file
from baccurate.standardization.isolation_source_ontology import TERMS_FILENAME

log = logging.getLogger("publish_dataset")

# --- Dataset conventions ---

LIST_COLUMNS = frozenset(
    {
        *SEQUENCE_ACCESSION_COLUMNS,
        "bioproject",
        "date_diagnostics",
        "date_attr_orig",
        "date_val_orig",
        "loc_attr_orig",
        "loc_val_orig",
        "loc_diagnostics",
        "host_attr_orig",
        "host_val_orig",
        "host_common_names",
        "host_lineage_names",
        "host_lineage_taxids",
        "host_lineage_ranks",
        "host_diagnostics",
    }
)

SCALAR_TYPES = {
    "date_start": "DATE",
    "date_end": "DATE",
    "date_record": "DATE",
    "loc_latitude": "DOUBLE",
    "loc_longitude": "DOUBLE",
    "host_taxid": "INTEGER",
    "in_atb": "BOOLEAN",
}

PUBLISHED_NAMES = {
    "accession": "biosample_accession",
    "bioproject": "bioproject_accessions",
}


SCALAR_ISOLATION_COLUMNS = frozenset({"iso_match_route"})

# Keep in sync with baccurate-site (useSearchFilters.js and scripts/release.py).
SHUFFLE_ORDER = "hash(biosample_accession || 'baccurate123'), biosample_accession"
PREVIEW_RECORDS = 16_384


def _is_list(column: str) -> bool:
    # The other isolation-source columns are lists, including the facet columns
    # between iso_val_orig and iso_term_ids, which the ontology names at runtime.
    if column in SCALAR_ISOLATION_COLUMNS:
        return False
    return column in LIST_COLUMNS or column.startswith("iso_")


def _column_expression(column: str) -> str:
    quoted = f'"{column}"'
    alias = f'"{PUBLISHED_NAMES.get(column, column)}"'
    if _is_list(column):
        # A record with no standardized outcome writes "". An outcome that holds
        # no value for this field writes "NA". The published lists keep the two
        # apart as NULL against an empty list.
        return (
            f"CASE {quoted} WHEN '' THEN NULL WHEN 'NA' THEN []::VARCHAR[] "
            f"ELSE str_split({quoted}, '||') END AS {alias}"
        )
    # A scalar column cannot hold an empty list, so both absence markers become NULL.
    value = f"NULLIF(NULLIF({quoted}, ''), 'NA')"
    cast = SCALAR_TYPES.get(column)
    return f"TRY_CAST({value} AS {cast}) AS {alias}" if cast else f"{value} AS {alias}"


# --- Inputs ---


def _find_dataset(run_dir: Path) -> Path:
    dataset = run_dir / f"{run_dir.name}.tsv"
    if not dataset.is_file():
        raise SystemExit(f"Cannot find the run dataset {dataset}")
    return dataset


def _git(*arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


# --- Outputs ---


def _compress_with_published_header(source: Path, destination: Path) -> None:
    """Compress the run dataset byte for byte, renaming the columns of its header line."""
    renamed = {name.encode(): published.encode() for name, published in PUBLISHED_NAMES.items()}
    with source.open("rb") as raw, gzip.open(destination, "wb") as published:
        header = raw.readline()
        terminator = b"\r\n" if header.endswith(b"\r\n") else b"\n"
        columns = header.rstrip(b"\r\n").split(b"\t")
        published.write(b"\t".join(renamed.get(column, column) for column in columns) + terminator)
        shutil.copyfileobj(raw, published, length=1024 * 1024)


def _report(path: Path) -> None:
    log.info("%s  %.1f MB  sha256=%s", path.name, path.stat().st_size / 1e6, sha256_file(path))


def _log_lossy_casts(connection: duckdb.DuckDBPyConnection) -> None:
    checks = ", ".join(
        f"count(*) FILTER (WHERE \"{column}\" NOT IN ('', 'NA') "
        f'AND TRY_CAST("{column}" AS {cast}) IS NULL) AS "{column}"'
        for column, cast in SCALAR_TYPES.items()
    )
    counts = connection.sql(f"SELECT {checks} FROM raw").fetchone()
    for column, failures in zip(SCALAR_TYPES, counts, strict=True):
        if failures:
            log.warning("%s: %d values did not cast to %s", column, failures, SCALAR_TYPES[column])


def publish(run_dir: Path) -> None:
    dataset = _find_dataset(run_dir)
    version = package_version("baccurate")
    stem = f"baccurate_metadata_v{version}"
    tsv, jsonl, parquet = (
        run_dir / f"{stem}.{extension}" for extension in ("tsv.gz", "jsonl.gz", "parquet")
    )

    log.info("published at %s", datetime.now(UTC).isoformat(timespec="seconds"))
    log.info("version %s", version)
    log.info("branch %s", _git("rev-parse", "--abbrev-ref", "HEAD"))
    log.info("commit %s", _git("log", "-1", "--format=%H %cI %s"))
    log.info("source %s", dataset)

    connection = duckdb.connect()
    connection.read_csv(str(dataset), sep="\t", header=True, all_varchar=True).create_view("raw")
    columns = connection.sql("SELECT * FROM raw LIMIT 0").columns
    projection = ", ".join(_column_expression(column) for column in columns)
    connection.execute(f"CREATE VIEW published AS SELECT {projection} FROM raw")
    (rows,) = connection.sql("SELECT count(*) FROM published").fetchone()
    log.info("%d rows, %d columns", rows, len(columns))
    _log_lossy_casts(connection)

    _compress_with_published_header(dataset, tsv)
    connection.execute(f"COPY published TO '{jsonl}' (FORMAT json, COMPRESSION gzip)")
    connection.execute(
        f"""COPY (
            SELECT * EXCLUDE (file_row, shuffle_rank)
            FROM (
                SELECT *, row_number() OVER (ORDER BY {SHUFFLE_ORDER}) AS shuffle_rank
                FROM (SELECT *, row_number() OVER () AS file_row FROM published)
            )
            ORDER BY shuffle_rank > {PREVIEW_RECORDS},
                CASE WHEN shuffle_rank <= {PREVIEW_RECORDS} THEN shuffle_rank END,
                file_row
        ) TO '{parquet}'
        (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 19, WRITE_BLOOM_FILTER false)"""
    )
    connection.close()
    terms = Path(
        shutil.copy2(DEFAULT_ISOLATION_SOURCE_ONTOLOGY_DIRECTORY / TERMS_FILENAME, run_dir)
    )

    for path in (tsv, jsonl, parquet, terms):
        _report(path)


def main() -> None:
    run_dir = Path(sys.argv[1])
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(run_dir / "publish.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    publish(run_dir)


if __name__ == "__main__":
    main()
