"""Record the full NCBI BioProject dump in a snapshot manifest."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from pathlib import Path

from baccurate.adapters.script_logging import script_logging
from baccurate.preparation.staging import staged_outputs
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest

log = logging.getLogger(__name__)

DEFAULT_URL = "https://ftp.ncbi.nlm.nih.gov/bioproject/"
DEFAULT_SNAPSHOT_ID_PREFIX = "ncbi-bioproject"


def build(
    *,
    snapshot_path: Path,
    manifest_path: Path,
    retrieved_on: date,
    url: str = DEFAULT_URL,
) -> None:
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"missing NCBI BioProject snapshot: {snapshot_path}")
    snapshot_sha256 = sha256_file(snapshot_path)
    log.info("input: %s | sha256: %s", snapshot_path, snapshot_sha256)
    log.info("retrieved_on: %s", retrieved_on)

    with staged_outputs() as stage:
        SnapshotManifest(
            snapshot_id=f"{DEFAULT_SNAPSHOT_ID_PREFIX}-{retrieved_on.isoformat()}",
            provider="NCBI BioProject",
            url=url,
            retrieved_on=retrieved_on,
            snapshot_as_of=None,
            file=SnapshotFile(name=snapshot_path.name, sha256=snapshot_sha256),
        ).write(stage(manifest_path))
    log.info("manifest: %s", manifest_path)


def prepare(
    *,
    snapshot_path: Path,
    manifest_path: Path,
    log_dir: Path | None = None,
    retrieved_on: date | None = None,
    url: str = DEFAULT_URL,
) -> int:
    """Run build with file logging. Defaults: log_dir=snapshot dir, retrieved_on=UTC mtime."""
    log_dir = log_dir or snapshot_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    with script_logging(log, log_dir / "prepare_bioproject.log"):
        try:
            build(
                snapshot_path=snapshot_path,
                manifest_path=manifest_path,
                retrieved_on=retrieved_on
                or datetime.fromtimestamp(snapshot_path.stat().st_mtime, UTC).date(),
                url=url,
            )
        except (OSError, ValueError) as error:
            log.error("build failed: %s", error)
            return 1
    return 0
