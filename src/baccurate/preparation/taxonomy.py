"""Record the NCBI Taxonomy dump files in a snapshot manifest."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from pathlib import Path

from baccurate.adapters.script_logging import script_logging
from baccurate.preparation.staging import staged_outputs
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import MultiFileSnapshotManifest, SnapshotFile

log = logging.getLogger(__name__)

DEFAULT_URL = "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/"
DEFAULT_SNAPSHOT_ID_PREFIX = "ncbi-taxonomy"


def _require_files(*paths: Path) -> tuple[Path, ...]:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing NCBI Taxonomy files: {', '.join(missing)}")
    return paths


def build(
    *,
    nodes_dmp: Path,
    names_dmp: Path,
    merged_dmp: Path,
    manifest_path: Path,
    retrieved_on: date,
    url: str = DEFAULT_URL,
) -> None:
    files = []
    for path in _require_files(nodes_dmp, names_dmp, merged_dmp):
        sha256 = sha256_file(path)
        log.info("input: %s | sha256: %s", path, sha256)
        files.append(SnapshotFile(name=path.name, sha256=sha256))
    log.info("retrieved_on: %s", retrieved_on)

    with staged_outputs() as stage:
        MultiFileSnapshotManifest(
            snapshot_id=f"{DEFAULT_SNAPSHOT_ID_PREFIX}-{retrieved_on.isoformat()}",
            provider="NCBI Taxonomy",
            url=url,
            retrieved_on=retrieved_on,
            snapshot_as_of=None,
            files=tuple(sorted(files, key=lambda file: file.name)),
        ).write(stage(manifest_path))
    log.info("manifest: %s", manifest_path)


def prepare(
    *,
    nodes_dmp: Path,
    names_dmp: Path,
    merged_dmp: Path,
    manifest_path: Path,
    log_dir: Path,
    retrieved_on: date | None = None,
    url: str = DEFAULT_URL,
) -> int:
    """Run build with file logging. Defaults retrieved_on to the latest .dmp mtime (UTC)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    with script_logging(log, log_dir / "prepare_taxonomy.log"):
        try:
            if retrieved_on is None:
                retrieved_on = max(
                    datetime.fromtimestamp(path.stat().st_mtime, UTC).date()
                    for path in _require_files(nodes_dmp, names_dmp, merged_dmp)
                )
            build(
                nodes_dmp=nodes_dmp,
                names_dmp=names_dmp,
                merged_dmp=merged_dmp,
                manifest_path=manifest_path,
                retrieved_on=retrieved_on,
                url=url,
            )
        except (OSError, ValueError) as error:
            log.error("build failed: %s", error)
            return 1
    return 0
