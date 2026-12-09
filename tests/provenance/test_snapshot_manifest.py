from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from baccurate.provenance.snapshot_manifest import (
    MultiFileSnapshotManifest,
    SnapshotError,
    SnapshotFile,
    SnapshotManifest,
    validate_snapshot_pair,
)


def test_snapshot_pair_preserves_both_snapshot_identities(
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    snapshot_pair = validate_snapshot_pair(
        biosample_snapshot_path=snapshots.biosample_snapshot_path,
        bioproject_snapshot_path=snapshots.bioproject_snapshot_path,
        biosample_manifest_path=snapshots.biosample_manifest_path,
        bioproject_manifest_path=snapshots.bioproject_manifest_path,
    )

    assert snapshot_pair.biosample.snapshot_id == "biosample-test"
    assert snapshot_pair.bioproject.snapshot_id == "bioproject-test"
    assert snapshot_pair.metadata_reference_date == date(2026, 7, 19)


@pytest.mark.parametrize("database", ["biosample", "bioproject"])
def test_snapshot_pair_rejects_changed_snapshot_for_each_database(
    paired_snapshots,
    database: str,
) -> None:
    snapshots = paired_snapshots
    changed_snapshot_path = getattr(snapshots, f"{database}_snapshot_path")
    changed_snapshot_path.write_bytes(
        changed_snapshot_path.read_bytes() + b"changed compressed bytes"
    )

    role_label = "BioSample" if database == "biosample" else "BioProject"
    with pytest.raises(SnapshotError, match=rf"{role_label} snapshot checksum mismatch"):
        validate_snapshot_pair(
            biosample_snapshot_path=(
                changed_snapshot_path
                if database == "biosample"
                else snapshots.biosample_snapshot_path
            ),
            bioproject_snapshot_path=(
                changed_snapshot_path
                if database == "bioproject"
                else snapshots.bioproject_snapshot_path
            ),
            biosample_manifest_path=snapshots.biosample_manifest_path,
            bioproject_manifest_path=snapshots.bioproject_manifest_path,
        )


_SHA256 = "ab" * 32


def _manifest(**overrides: object) -> SnapshotManifest:
    fields = {
        "snapshot_id": "ncbi-bioproject-2026-07-19",
        "provider": "NCBI BioProject",
        "retrieved_on": date(2026, 7, 19),
        "file": SnapshotFile(name="bioproject.xml.gz", sha256=_SHA256),
    }
    return SnapshotManifest(**{**fields, **overrides})


def test_snapshot_manifest_without_derived_from_omits_the_key(tmp_path: Path) -> None:
    path = tmp_path / "bioproject.yaml"

    _manifest().write(path)

    assert path.read_text(encoding="utf-8") == (
        "snapshot_id: ncbi-bioproject-2026-07-19\n"
        "provider: NCBI BioProject\n"
        "url: null\n"
        "retrieved_on: 2026-07-19\n"
        "snapshot_as_of: null\n"
        "file:\n"
        "  name: bioproject.xml.gz\n"
        f"  sha256: {_SHA256}\n"
    )


def test_snapshot_manifest_round_trips_derived_from(tmp_path: Path) -> None:
    path = tmp_path / "biosample.yaml"
    manifest = _manifest(derived_from="ncbi-biosample-2026-07-09")

    manifest.write(path)

    assert SnapshotManifest.load(path) == manifest
    assert "snapshot_as_of: null\nderived_from: ncbi-biosample-2026-07-09\nfile:\n" in (
        path.read_text(encoding="utf-8")
    )


def test_snapshot_manifest_rejects_empty_derived_from() -> None:
    with pytest.raises(ValidationError):
        _manifest(derived_from="")


def _multi_file_manifest(**overrides: object) -> MultiFileSnapshotManifest:
    fields = {
        "snapshot_id": "ncbi-taxonomy-2026-07-09",
        "provider": "NCBI Taxonomy",
        "url": "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/",
        "retrieved_on": date(2026, 7, 9),
        "files": (
            SnapshotFile(name="merged.dmp", sha256=_SHA256),
            SnapshotFile(name="names.dmp", sha256="cd" * 32),
        ),
    }
    return MultiFileSnapshotManifest(**{**fields, **overrides})


def test_multi_file_snapshot_manifest_round_trips_as_yaml(tmp_path: Path) -> None:
    path = tmp_path / "taxonomy.yaml"
    manifest = _multi_file_manifest()

    manifest.write(path)

    assert MultiFileSnapshotManifest.load(path) == manifest
    assert path.read_text(encoding="utf-8") == (
        "snapshot_id: ncbi-taxonomy-2026-07-09\n"
        "provider: NCBI Taxonomy\n"
        "url: https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/\n"
        "retrieved_on: 2026-07-09\n"
        "snapshot_as_of: null\n"
        "files:\n"
        "- name: merged.dmp\n"
        f"  sha256: {_SHA256}\n"
        "- name: names.dmp\n"
        f"  sha256: {'cd' * 32}\n"
    )


def test_multi_file_snapshot_manifest_reference_date_prefers_snapshot_as_of() -> None:
    assert _multi_file_manifest().metadata_reference_date == date(2026, 7, 9)
    assert _multi_file_manifest(snapshot_as_of=date(2026, 7, 1)).metadata_reference_date == date(
        2026, 7, 1
    )


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"file": SnapshotFile(name="nodes.dmp", sha256=_SHA256)}, id="extra-field"),
        pytest.param({"files": ()}, id="no-files"),
        pytest.param(
            {
                "files": (
                    SnapshotFile(name="nodes.dmp", sha256=_SHA256),
                    SnapshotFile(name="nodes.dmp", sha256="cd" * 32),
                )
            },
            id="duplicate-name",
        ),
    ],
)
def test_multi_file_snapshot_manifest_rejects_invalid_fields(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _multi_file_manifest(**overrides)
