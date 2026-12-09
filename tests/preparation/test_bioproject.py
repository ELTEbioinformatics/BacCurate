from __future__ import annotations

import hashlib
import os
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from baccurate.preparation import bioproject
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest

_SNAPSHOT_BYTES = b"<PackageSet />"


def _write_snapshot(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "bioproject.xml.gz"
    path.write_bytes(_SNAPSHOT_BYTES)
    return path


def test_build_records_the_snapshot(tmp_path: Path) -> None:
    snapshot_path = _write_snapshot(tmp_path / "raw")

    bioproject.build(
        snapshot_path=snapshot_path,
        manifest_path=tmp_path / "bioproject.yaml",
        retrieved_on=date(2026, 7, 19),
    )

    assert SnapshotManifest.load(tmp_path / "bioproject.yaml") == SnapshotManifest(
        snapshot_id="ncbi-bioproject-2026-07-19",
        provider="NCBI BioProject",
        url=bioproject.DEFAULT_URL,
        retrieved_on=date(2026, 7, 19),
        file=SnapshotFile(
            name="bioproject.xml.gz", sha256=hashlib.sha256(_SNAPSHOT_BYTES).hexdigest()
        ),
    )


def test_build_leaves_no_manifest_or_temp_file_when_writing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_path = _write_snapshot(tmp_path / "raw")

    def fail_partway(self: SnapshotManifest, path: Path) -> None:
        path.write_text("snapshot_id: partial\n", encoding="utf-8")
        raise OSError("disk full")

    monkeypatch.setattr(SnapshotManifest, "write", fail_partway)

    with pytest.raises(OSError, match="disk full"):
        bioproject.build(
            snapshot_path=snapshot_path,
            manifest_path=tmp_path / "bioproject.yaml",
            retrieved_on=date(2026, 7, 19),
        )

    assert [path.name for path in tmp_path.iterdir()] == ["raw"]


def _prepare(snapshot_path: Path, tmp_path: Path, **overrides: object) -> int:
    return bioproject.prepare(
        snapshot_path=snapshot_path, manifest_path=tmp_path / "bioproject.yaml", **overrides
    )


def test_prepare_dates_the_snapshot_by_its_utc_modification_time(tmp_path: Path) -> None:
    snapshot_path = _write_snapshot(tmp_path / "raw")
    modified = datetime(2026, 7, 18, 23, 30, tzinfo=UTC).timestamp()
    os.utime(snapshot_path, (modified, modified))

    assert _prepare(snapshot_path, tmp_path) == 0

    assert SnapshotManifest.load(tmp_path / "bioproject.yaml").retrieved_on == date(2026, 7, 18)


def test_prepare_uses_an_explicit_retrieval_date_and_logs_beside_the_snapshot(
    tmp_path: Path,
) -> None:
    snapshot_path = _write_snapshot(tmp_path / "raw")

    assert _prepare(snapshot_path, tmp_path, retrieved_on=date(2026, 7, 19)) == 0

    assert SnapshotManifest.load(tmp_path / "bioproject.yaml").retrieved_on == date(2026, 7, 19)
    log_text = (tmp_path / "raw" / "prepare_bioproject.log").read_text(encoding="utf-8")
    for logged in (str(snapshot_path), hashlib.sha256(_SNAPSHOT_BYTES).hexdigest(), "2026-07-19"):
        assert logged in log_text


def test_prepare_fails_without_writing_when_the_snapshot_is_missing(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "raw" / "bioproject.xml.gz"

    exit_code = _prepare(
        snapshot_path, tmp_path, log_dir=tmp_path / "logs", retrieved_on=date(2026, 7, 19)
    )

    assert exit_code == 1
    assert not (tmp_path / "bioproject.yaml").exists()
    log_text = (tmp_path / "logs" / "prepare_bioproject.log").read_text(encoding="utf-8")
    assert str(snapshot_path) in log_text
