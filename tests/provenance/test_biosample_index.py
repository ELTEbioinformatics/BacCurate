from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from baccurate.provenance.biosample_index import (
    BiosampleIndexInputs,
    BiosampleIndexOutput,
    BiosampleIndexProvenance,
    FileDigest,
    ManifestRecord,
    provenance_path_for,
)
from baccurate.snapshots import INDEX_MANIFEST_KEYS

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64


def _manifests() -> dict[str, ManifestRecord]:
    return {
        role: ManifestRecord(snapshot_id=f"snap-{role}", manifest_sha256=_SHA_A)
        for role in INDEX_MANIFEST_KEYS
    }


def _provenance(**overrides: object) -> BiosampleIndexProvenance:
    fields: dict[str, object] = {
        "biosample_index": BiosampleIndexOutput(
            name="biosample_index.tsv.gz",
            sha256=_SHA_A,
            rows=42,
        ),
        "manifests": _manifests(),
        "inputs": BiosampleIndexInputs(
            taxa_yaml_sha256=_SHA_B,
            atb_metadata=FileDigest(name="atb_2025-05.tsv.gz", sha256=_SHA_C),
            ani_species_table=FileDigest(name="ncbi_ani.tsv.gz", sha256=_SHA_A),
            taxonomy_dumps=(FileDigest(name="nodes.dmp", sha256=_SHA_B),),
            id_lists_summary=FileDigest(name="id_lists/summary.tsv", sha256=_SHA_A),
            id_lists=(
                FileDigest(name="id_lists/ecoli.tsv", sha256=_SHA_B),
                FileDigest(name="id_lists/kpneumoniae.tsv", sha256=_SHA_C),
            ),
            sequence_accessions=(
                FileDigest(name="sequence_accessions/sra_runs.tsv.gz", sha256=_SHA_A),
                FileDigest(name="sequence_accessions/genbank_assemblies.tsv.gz", sha256=_SHA_B),
            ),
            sra_libraries=FileDigest(name="sra_libraries.tsv.gz", sha256=_SHA_C),
        ),
    }
    return BiosampleIndexProvenance(**{**fields, **overrides})


@pytest.mark.parametrize(
    ("index_path", "expected"),
    [
        (Path("data/raw/custom.v1.tsv.gz"), Path("data/raw/custom.v1.provenance.yaml")),
        (Path("data/raw/biosample_index.tsv"), Path("data/raw/biosample_index.provenance.yaml")),
    ],
)
def test_provenance_path_for_strips_compression_and_tsv_suffix(
    index_path: Path, expected: Path
) -> None:
    assert provenance_path_for(index_path) == expected


def test_biosample_index_provenance_round_trips_deterministically(tmp_path: Path) -> None:
    provenance = _provenance(manifests=dict(reversed(_manifests().items())))
    path = tmp_path / "biosample_index.provenance.yaml"

    provenance.write(path)

    raw_bytes = path.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert list(yaml.safe_load(raw_bytes)["manifests"]) == list(INDEX_MANIFEST_KEYS)
    assert BiosampleIndexProvenance.load(path) == provenance


def test_biosample_index_provenance_rejects_missing_or_extra_manifest_roles() -> None:
    missing_role = _manifests()
    del missing_role["taxonomy"]
    with pytest.raises(ValidationError):
        _provenance(manifests=missing_role)

    extra_role = _manifests() | {
        "bioproject": ManifestRecord(snapshot_id="snap-bp", manifest_sha256=_SHA_A)
    }
    with pytest.raises(ValidationError):
        _provenance(manifests=extra_role)
