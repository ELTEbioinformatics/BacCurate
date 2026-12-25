"""Record the upstream manifests and direct inputs that built a BioSample index."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

MANIFEST_ROLES: tuple[str, ...] = (
    "biosample",
    "biosample_dump",
    "taxonomy",
    "sra",
    "genbank",
    "refseq",
    "atb",
    "ani",
)

Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class FileDigest(BaseModel):
    """A portable file name and its SHA-256 digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    sha256: Sha256Hex


class ManifestRecord(BaseModel):
    """A snapshot manifest's identity and on-disk YAML digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: str = Field(min_length=1)
    manifest_sha256: Sha256Hex


class BiosampleIndexOutput(BaseModel):
    """The built BioSample index file, its SHA-256 digest, and row count."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    sha256: Sha256Hex
    rows: int = Field(ge=0)


class BiosampleIndexInputs(BaseModel):
    """Direct file inputs consumed to build the BioSample index."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    taxa_yaml_sha256: Sha256Hex
    atb_metadata: FileDigest
    ani_species_table: FileDigest
    taxonomy_dumps: tuple[FileDigest, ...]
    id_lists_summary: FileDigest
    id_lists: tuple[FileDigest, ...]
    sequence_accessions: tuple[FileDigest, ...]


class BiosampleIndexProvenance(BaseModel):
    """Portable provenance record written alongside biosample_index.tsv.gz."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    biosample_index: BiosampleIndexOutput
    manifests: dict[str, ManifestRecord]
    inputs: BiosampleIndexInputs

    @field_validator("manifests")
    @classmethod
    def _order_manifest_roles(
        cls, manifests: dict[str, ManifestRecord]
    ) -> dict[str, ManifestRecord]:
        if set(manifests) != set(MANIFEST_ROLES):
            raise ValueError(f"manifest roles {sorted(manifests)} != {list(MANIFEST_ROLES)}")
        return {role: manifests[role] for role in MANIFEST_ROLES}

    @classmethod
    def load(cls, path: Path) -> BiosampleIndexProvenance:
        """Load a BioSample index provenance file from YAML."""
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def write(self, path: Path) -> None:
        """Write this provenance file as deterministic YAML."""
        path.write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
            newline="\n",
        )


def provenance_path_for(index_path: Path) -> Path:
    """Return the provenance YAML path beside a BioSample index file."""
    return index_path.with_name(f"{Path(index_path.name.removesuffix('.gz')).stem}.provenance.yaml")
