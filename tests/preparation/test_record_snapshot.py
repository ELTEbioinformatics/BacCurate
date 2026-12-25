from __future__ import annotations

import hashlib
import os
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from baccurate.preparation.cli import main
from baccurate.preparation.record_snapshot import (
    BIOPROJECT_DEFAULT_URL,
    TAXONOMY_DEFAULT_URL,
    record_snapshot,
)
from baccurate.provenance.snapshot_manifest import (
    MultiFileSnapshotManifest,
    SnapshotFile,
    SnapshotManifest,
)

_BIOPROJECT_BYTES = b"<PackageSet />"
_DMP_NAMES = ("nodes.dmp", "names.dmp", "merged.dmp")


def _write_dmps(directory: Path) -> tuple[Path, ...]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = tuple(directory / name for name in _DMP_NAMES)
    for path in paths:
        path.write_bytes(path.name.encode())
    return paths


def test_record_snapshot_writes_single_file_manifest(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "raw" / "bioproject.xml.gz"
    snapshot_path.parent.mkdir()
    snapshot_path.write_bytes(_BIOPROJECT_BYTES)
    manifest_path = tmp_path / "bioproject.yaml"

    record_snapshot(
        paths=(snapshot_path,),
        manifest_path=manifest_path,
        snapshot_id_prefix="ncbi-bioproject",
        provider="NCBI BioProject",
        url=BIOPROJECT_DEFAULT_URL,
        retrieved_on=date(2026, 7, 19),
    )

    sha256 = hashlib.sha256(_BIOPROJECT_BYTES).hexdigest()
    assert manifest_path.read_text(encoding="utf-8") == (
        "snapshot_id: ncbi-bioproject-2026-07-19\n"
        "provider: NCBI BioProject\n"
        f"url: {BIOPROJECT_DEFAULT_URL}\n"
        "retrieved_on: 2026-07-19\n"
        "snapshot_as_of: null\n"
        "file:\n"
        "  name: bioproject.xml.gz\n"
        f"  sha256: {sha256}\n"
    )
    assert SnapshotManifest.load(manifest_path) == SnapshotManifest(
        snapshot_id="ncbi-bioproject-2026-07-19",
        provider="NCBI BioProject",
        url=BIOPROJECT_DEFAULT_URL,
        retrieved_on=date(2026, 7, 19),
        file=SnapshotFile(name="bioproject.xml.gz", sha256=sha256),
    )


def test_record_snapshot_writes_multi_file_manifest_sorted_by_name(tmp_path: Path) -> None:
    dmp_paths = _write_dmps(tmp_path / "taxonomy")
    manifest_path = tmp_path / "taxonomy.yaml"

    record_snapshot(
        paths=dmp_paths,
        manifest_path=manifest_path,
        snapshot_id_prefix="ncbi-taxonomy",
        provider="NCBI Taxonomy",
        url=TAXONOMY_DEFAULT_URL,
        retrieved_on=date(2026, 7, 9),
    )

    expected_files = tuple(
        SnapshotFile(name=name, sha256=hashlib.sha256(name.encode()).hexdigest())
        for name in ("merged.dmp", "names.dmp", "nodes.dmp")
    )
    assert manifest_path.read_text(encoding="utf-8") == (
        "snapshot_id: ncbi-taxonomy-2026-07-09\n"
        "provider: NCBI Taxonomy\n"
        f"url: {TAXONOMY_DEFAULT_URL}\n"
        "retrieved_on: 2026-07-09\n"
        "snapshot_as_of: null\n"
        "files:\n"
        + "".join(f"- name: {file.name}\n  sha256: {file.sha256}\n" for file in expected_files)
    )
    assert MultiFileSnapshotManifest.load(manifest_path) == MultiFileSnapshotManifest(
        snapshot_id="ncbi-taxonomy-2026-07-09",
        provider="NCBI Taxonomy",
        url=TAXONOMY_DEFAULT_URL,
        retrieved_on=date(2026, 7, 9),
        files=expected_files,
    )


def test_record_snapshot_defaults_retrieved_on_to_latest_utc_mtime(tmp_path: Path) -> None:
    dmp_paths = _write_dmps(tmp_path / "taxonomy")
    for path, modified in zip(
        dmp_paths,
        (
            datetime(2026, 7, 8, 23, 30, tzinfo=UTC),
            datetime(2026, 7, 9, 23, 30, tzinfo=UTC),
            datetime(2026, 7, 1, tzinfo=UTC),
        ),
        strict=True,
    ):
        os.utime(path, (modified.timestamp(), modified.timestamp()))
    manifest_path = tmp_path / "taxonomy.yaml"

    record_snapshot(
        paths=dmp_paths,
        manifest_path=manifest_path,
        snapshot_id_prefix="ncbi-taxonomy",
        provider="NCBI Taxonomy",
        url=TAXONOMY_DEFAULT_URL,
    )

    assert MultiFileSnapshotManifest.load(manifest_path).retrieved_on == date(2026, 7, 9)


def test_record_snapshot_reports_all_missing_files_together(tmp_path: Path) -> None:
    missing = (tmp_path / "nodes.dmp", tmp_path / "merged.dmp")
    present = tmp_path / "names.dmp"
    present.write_bytes(b"names.dmp")

    with pytest.raises(
        FileNotFoundError,
        match=f"missing prerequisites: {missing[0]}, {missing[1]}".replace("\\", "\\\\"),
    ):
        record_snapshot(
            paths=(missing[0], present, missing[1]),
            manifest_path=tmp_path / "taxonomy.yaml",
            snapshot_id_prefix="ncbi-taxonomy",
            provider="NCBI Taxonomy",
            url=TAXONOMY_DEFAULT_URL,
        )

    assert not (tmp_path / "taxonomy.yaml").exists()


def test_record_snapshot_leaves_no_manifest_or_temp_file_when_writing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_path = tmp_path / "raw" / "bioproject.xml.gz"
    snapshot_path.parent.mkdir()
    snapshot_path.write_bytes(_BIOPROJECT_BYTES)

    def fail_partway(self: SnapshotManifest, path: Path) -> None:
        path.write_text("snapshot_id: partial\n", encoding="utf-8")
        raise OSError("disk full")

    monkeypatch.setattr(SnapshotManifest, "write", fail_partway)

    with pytest.raises(OSError, match="disk full"):
        record_snapshot(
            paths=(snapshot_path,),
            manifest_path=tmp_path / "bioproject.yaml",
            snapshot_id_prefix="ncbi-bioproject",
            provider="NCBI BioProject",
            url=BIOPROJECT_DEFAULT_URL,
            retrieved_on=date(2026, 7, 19),
        )

    assert [path.name for path in tmp_path.iterdir()] == ["raw"]


def test_cli_bioproject_logs_beside_input_when_log_dir_is_omitted(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "raw" / "bioproject.xml.gz"
    snapshot_path.parent.mkdir()
    snapshot_path.write_bytes(_BIOPROJECT_BYTES)
    manifest_path = tmp_path / "bioproject.yaml"

    exit_code = main(
        [
            "bioproject",
            "--input",
            str(snapshot_path),
            "--manifest-path",
            str(manifest_path),
            "--retrieved-on",
            "2026-07-19",
        ]
    )

    assert exit_code == 0
    assert SnapshotManifest.load(manifest_path).retrieved_on == date(2026, 7, 19)
    log_text = (tmp_path / "raw" / "prepare_bioproject.log").read_text(encoding="utf-8")
    for logged in (str(snapshot_path), hashlib.sha256(_BIOPROJECT_BYTES).hexdigest(), "2026-07-19"):
        assert logged in log_text


def test_cli_taxonomy_fails_without_writing_when_dmp_is_missing(tmp_path: Path) -> None:
    dmp_paths = _write_dmps(tmp_path / "taxonomy")
    dmp_paths[0].unlink()
    manifest_path = tmp_path / "taxonomy.yaml"
    log_dir = tmp_path / "logs"

    exit_code = main(
        [
            "taxonomy",
            "--nodes-dmp",
            str(dmp_paths[0]),
            "--names-dmp",
            str(dmp_paths[1]),
            "--merged-dmp",
            str(dmp_paths[2]),
            "--manifest-path",
            str(manifest_path),
            "--log-dir",
            str(log_dir),
        ]
    )

    assert exit_code == 1
    assert not manifest_path.exists()
    assert str(dmp_paths[0]) in (log_dir / "prepare_taxonomy.log").read_text(encoding="utf-8")
