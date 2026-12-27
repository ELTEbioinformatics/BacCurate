"""Contract tests for the central snapshot registry."""

from __future__ import annotations

from pathlib import Path

import yaml

from baccurate.run.report import INDEX_SNAPSHOT_MANIFESTS
from baccurate.snapshots import (
    BULK_REPORT_KEYS,
    INDEX_MANIFEST_KEYS,
    SNAPSHOTS,
    PreparationPaths,
    manifest_path,
)


def test_every_registered_snapshot_has_a_manifest_file_and_expected_consumer_order() -> None:
    expected_provenance_keys = (
        "biosample",
        "biosample_dump",
        "taxonomy",
        "sra",
        "sra_metadata",
        "genbank",
        "refseq",
        "atb",
        "ani",
    )
    expected_report_keys = (
        "sra",
        "genbank_assembly",
        "refseq_assembly",
        "ani",
        "atb",
        "taxonomy",
        "sra_metadata",
    )
    assert expected_provenance_keys == INDEX_MANIFEST_KEYS
    assert tuple(INDEX_SNAPSHOT_MANIFESTS) == expected_report_keys

    for key, spec in SNAPSHOTS.items():
        assert spec.key == key
        path = manifest_path(key)
        assert path.is_file(), f"missing manifest file for {key}: {path}"
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert document["provider"] == spec.provider
        assert document["url"] == spec.url
        assert document["snapshot_id"].startswith(spec.snapshot_id_prefix)
        if spec.is_multi_file:
            assert sorted(entry["name"] for entry in document["files"]) == sorted(
                Path(file).name for file in spec.files
            )
        else:
            assert document["file"]["name"] == Path(spec.files[0]).name


def test_preparation_paths_derives_custom_roots(tmp_path: Path) -> None:
    custom = PreparationPaths(
        raw_dir=tmp_path / "raw",
        manifests_dir=tmp_path / "manifests",
        taxonomy_dir=tmp_path / "taxonomy",
        taxa_yaml=tmp_path / "taxa.yaml",
    )
    assert custom.snapshot_path("biosample") == tmp_path / "raw" / "biosamples.xml.gz"
    assert custom.snapshot_paths("taxonomy") == (
        tmp_path / "taxonomy" / "nodes.dmp",
        tmp_path / "taxonomy" / "names.dmp",
        tmp_path / "taxonomy" / "merged.dmp",
    )
    assert custom.manifest_path("genbank") == tmp_path / "manifests" / "genbank_assembly.yaml"
    assert tuple(custom.index_manifests()) == INDEX_MANIFEST_KEYS
    assert tuple(custom.bulk_report_snapshots()) == BULK_REPORT_KEYS
    assert tuple(custom.bulk_report_manifests()) == BULK_REPORT_KEYS
