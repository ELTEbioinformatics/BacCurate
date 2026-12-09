from __future__ import annotations

import hashlib
import os
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from baccurate.preparation import taxonomy
from baccurate.provenance.snapshot_manifest import MultiFileSnapshotManifest, SnapshotFile

_DMP_STEMS = ("nodes", "names", "merged")


def _write_dmps(directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    dmps = {f"{stem}_dmp": directory / f"{stem}.dmp" for stem in _DMP_STEMS}
    for path in dmps.values():
        path.write_bytes(path.name.encode())
    return dmps


def test_build_records_every_dmp_file_sorted_by_name(tmp_path: Path) -> None:
    dmps = _write_dmps(tmp_path / "taxonomy")
    manifest_path = tmp_path / "taxonomy.yaml"

    taxonomy.build(**dmps, manifest_path=manifest_path, retrieved_on=date(2026, 7, 9))

    assert MultiFileSnapshotManifest.load(manifest_path) == MultiFileSnapshotManifest(
        snapshot_id="ncbi-taxonomy-2026-07-09",
        provider="NCBI Taxonomy",
        url=taxonomy.DEFAULT_URL,
        retrieved_on=date(2026, 7, 9),
        files=tuple(
            SnapshotFile(name=name, sha256=hashlib.sha256(name.encode()).hexdigest())
            for name in ("merged.dmp", "names.dmp", "nodes.dmp")
        ),
    )


def test_build_leaves_no_manifest_or_temp_file_when_writing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dmps = _write_dmps(tmp_path / "taxonomy")

    def fail_partway(self: MultiFileSnapshotManifest, path: Path) -> None:
        path.write_text("snapshot_id: partial\n", encoding="utf-8")
        raise OSError("disk full")

    monkeypatch.setattr(MultiFileSnapshotManifest, "write", fail_partway)

    with pytest.raises(OSError, match="disk full"):
        taxonomy.build(
            **dmps, manifest_path=tmp_path / "taxonomy.yaml", retrieved_on=date(2026, 7, 9)
        )

    assert [path.name for path in tmp_path.iterdir()] == ["taxonomy"]


def _prepare(dmps: dict[str, Path], tmp_path: Path, **overrides: object) -> int:
    return taxonomy.prepare(
        **dmps, manifest_path=tmp_path / "taxonomy.yaml", log_dir=tmp_path / "logs", **overrides
    )


def test_prepare_dates_the_snapshot_by_the_latest_dmp_modification_time(tmp_path: Path) -> None:
    dmps = _write_dmps(tmp_path / "taxonomy")
    for argument, modified in (
        ("nodes_dmp", datetime(2026, 7, 8, 23, 30, tzinfo=UTC)),
        ("names_dmp", datetime(2026, 7, 9, 23, 30, tzinfo=UTC)),
        ("merged_dmp", datetime(2026, 7, 1, tzinfo=UTC)),
    ):
        os.utime(dmps[argument], (modified.timestamp(), modified.timestamp()))

    assert _prepare(dmps, tmp_path) == 0

    manifest = MultiFileSnapshotManifest.load(tmp_path / "taxonomy.yaml")
    assert manifest.retrieved_on == date(2026, 7, 9)


def test_prepare_uses_an_explicit_retrieval_date_and_logs_each_dmp_digest(tmp_path: Path) -> None:
    dmps = _write_dmps(tmp_path / "taxonomy")

    assert _prepare(dmps, tmp_path, retrieved_on=date(2025, 1, 2)) == 0

    manifest = MultiFileSnapshotManifest.load(tmp_path / "taxonomy.yaml")
    assert manifest.retrieved_on == date(2025, 1, 2)
    log_text = (tmp_path / "logs" / "prepare_taxonomy.log").read_text(encoding="utf-8")
    assert "2025-01-02" in log_text
    for path in dmps.values():
        assert str(path) in log_text
        assert hashlib.sha256(path.name.encode()).hexdigest() in log_text


@pytest.mark.parametrize("missing", _DMP_STEMS)
def test_prepare_fails_without_writing_when_a_dmp_file_is_missing(
    tmp_path: Path, missing: str
) -> None:
    dmps = _write_dmps(tmp_path / "taxonomy")
    missing_path = dmps[f"{missing}_dmp"]
    missing_path.unlink()

    assert _prepare(dmps, tmp_path) == 1

    assert not (tmp_path / "taxonomy.yaml").exists()
    log_text = (tmp_path / "logs" / "prepare_taxonomy.log").read_text(encoding="utf-8")
    assert str(missing_path) in log_text
