"""Hash snapshot files and write their snapshot manifest."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from baccurate.adapters.staging import staged_outputs
from baccurate.preparation.inputs import latest_mtime_date, require_files
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import (
    MultiFileSnapshotManifest,
    SnapshotFile,
    SnapshotManifest,
)
from baccurate.snapshots import SnapshotSpec

log = logging.getLogger(__name__)


def record_snapshot(
    *,
    paths: Sequence[Path],
    manifest_path: Path,
    spec: SnapshotSpec,
    url: str | None = None,
    retrieved_on: date | None = None,
) -> None:
    """Hash snapshot files and write a single- or multi-file snapshot manifest."""
    if not paths:
        raise ValueError("at least one snapshot file is required")
    require_files(*paths)
    retrieved_on = retrieved_on or latest_mtime_date(*paths)
    files = []
    for path in paths:
        sha256 = sha256_file(path)
        log.info("input: %s | sha256: %s", path, sha256)
        files.append(SnapshotFile(name=path.name, sha256=sha256))
    log.info("retrieved_on: %s", retrieved_on)

    snapshot_id = f"{spec.snapshot_id_prefix}-{retrieved_on.isoformat()}"
    manifest_url = spec.url if url is None else url
    manifest: SnapshotManifest | MultiFileSnapshotManifest
    if len(files) == 1:
        manifest = SnapshotManifest(
            snapshot_id=snapshot_id,
            provider=spec.provider,
            url=manifest_url,
            retrieved_on=retrieved_on,
            snapshot_as_of=spec.snapshot_as_of,
            file=files[0],
        )
    else:
        manifest = MultiFileSnapshotManifest(
            snapshot_id=snapshot_id,
            provider=spec.provider,
            url=manifest_url,
            retrieved_on=retrieved_on,
            snapshot_as_of=spec.snapshot_as_of,
            files=tuple(sorted(files, key=lambda file: file.name)),
        )
    with staged_outputs() as stage:
        manifest.write(stage(manifest_path))
    log.info("manifest: %s", manifest_path)
