"""Versioned taxon registry config."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from baccurate.adapters.config_yaml import ConfigError, load_config_model
from baccurate.paths import TAXA_YAML

type TaxonRank = Literal["genus", "species"]


def _require_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def _is_nonblank_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_container_mapping(entry: Mapping[object, object]) -> bool:
    return all(isinstance(child, Mapping) for child in entry.values())


@dataclass(frozen=True)
class Taxon:
    """One registered taxon (a leaf entry in the registry)."""

    key: str
    scientific_name: str
    ncbi_taxid: int
    rank: TaxonRank
    container: str | None = None
    also_taxids: tuple[int, ...] = field(default_factory=tuple)

    @property
    def taxids(self) -> tuple[int, ...]:
        """Primary taxid plus any ``also_taxids``."""
        return (self.ncbi_taxid, *self.also_taxids)


@dataclass(frozen=True, slots=True)
class TaxonRegistry:
    """Ordered config defining the registered taxa that BacCurate includes."""

    included_taxa: Mapping[str, Taxon]
    containers: Mapping[str, tuple[str, ...]]

    @property
    def taxon_keys(self) -> tuple[str, ...]:
        """Return taxon keys in registry order."""
        return tuple(self.included_taxa)

    @property
    def container_keys(self) -> tuple[str, ...]:
        """Return container keys in registry order."""
        return tuple(self.containers)

    @property
    def keywords(self) -> tuple[str, ...]:
        """Return every command keyword in compatibility order."""
        return (*self.taxon_keys, *self.container_keys)

    def expand(self, registry_identifiers: Sequence[str]) -> tuple[str, ...]:
        """Expand containers with first-seen taxon-key deduplication."""
        expanded: list[str] = []
        for registry_identifier in registry_identifiers:
            for taxon_key in self.containers.get(
                registry_identifier,
                (registry_identifier,),
            ):
                if taxon_key not in expanded:
                    expanded.append(taxon_key)
        return tuple(expanded)

    def scientific_name(self, taxon_key: str) -> str:
        """Return a taxon's scientific name, or an empty string if unknown."""
        taxon = self.included_taxa.get(taxon_key)
        return taxon.scientific_name if taxon else ""


class _TaxonSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    scientific_name: Annotated[str, AfterValidator(_require_nonblank)]
    ncbi_taxid: int = Field(gt=0)
    rank: TaxonRank
    also_taxids: list[Annotated[int, Field(gt=0)]] = Field(default_factory=list)

    def compile(
        self,
        key: str,
        container: str | None,
        config_path: Path,
        config_key: str,
    ) -> Taxon:
        seen_taxids = {self.ncbi_taxid}
        for index, taxid in enumerate(self.also_taxids):
            if taxid in seen_taxids:
                raise _error(
                    config_path,
                    f"{config_key}.also_taxids.{index}",
                    f"duplicates NCBI Taxonomy ID {taxid}",
                )
            seen_taxids.add(taxid)
        return Taxon(
            key=key,
            scientific_name=self.scientific_name,
            ncbi_taxid=self.ncbi_taxid,
            rank=self.rank,
            container=container,
            also_taxids=tuple(self.also_taxids),
        )


class _RegistrySchema(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    schema_version: Literal[1]


def _error(config_path: Path, config_key: str, message: str) -> ConfigError:
    return ConfigError(f"{config_path}: {config_key}: {message}")


def _parse_taxon(
    config_path: Path,
    taxon_key: str,
    taxon_config: object,
    container_key: str | None,
    config_key: str,
) -> Taxon:
    try:
        taxon_schema = _TaxonSchema.model_validate(taxon_config)
    except ValidationError as error:
        first = error.errors()[0]
        field_key = ".".join(str(part) for part in first["loc"])
        full_key = f"{config_key}.{field_key}" if field_key else config_key
        raise _error(config_path, full_key, first["msg"]) from error
    return taxon_schema.compile(taxon_key, container_key, config_path, config_key)


def load_taxon_registry(path: Path = TAXA_YAML) -> TaxonRegistry:
    """Load the taxon registry from ``path``."""
    config_path = Path(path)
    registry_schema = load_config_model(config_path, _RegistrySchema)
    included_taxa: dict[str, Taxon] = {}
    containers: dict[str, tuple[str, ...]] = {}
    taxid_owners: dict[int, str] = {}

    def register(taxon: Taxon, config_key: str) -> None:
        if taxon.key in included_taxa or taxon.key in containers:
            raise _error(config_path, config_key, f"taxon key {taxon.key!r} collides")
        for taxid in taxon.taxids:
            owner = taxid_owners.get(taxid)
            if owner is not None:
                taxid_key = (
                    f"{config_key}.ncbi_taxid"
                    if taxid == taxon.ncbi_taxid
                    else f"{config_key}.also_taxids"
                )
                raise _error(
                    config_path,
                    taxid_key,
                    f"NCBI Taxonomy ID {taxid} is already assigned to {owner!r}",
                )
            taxid_owners[taxid] = taxon.key
        included_taxa[taxon.key] = taxon

    for entry_key, entry_value in (registry_schema.model_extra or {}).items():
        if not _is_nonblank_str(entry_key):
            raise _error(config_path, "<key>", "must not be blank")
        if not isinstance(entry_value, Mapping):
            raise _error(config_path, entry_key, "must be a mapping")
        if not entry_value:
            raise _error(config_path, entry_key, "must not be empty")
        if not _is_container_mapping(entry_value):
            register(_parse_taxon(config_path, entry_key, entry_value, None, entry_key), entry_key)
            continue
        container_taxon_keys: list[str] = []
        for child_key, child_value in entry_value.items():
            if not _is_nonblank_str(child_key):
                raise _error(config_path, f"{entry_key}.<key>", "must not be blank")
            child_config_key = f"{entry_key}.{child_key}"
            register(
                _parse_taxon(config_path, child_key, child_value, entry_key, child_config_key),
                child_config_key,
            )
            container_taxon_keys.append(child_key)
        if entry_key in included_taxa:
            raise _error(
                config_path,
                entry_key,
                f"container key {entry_key!r} collides with a taxon key",
            )
        containers[entry_key] = tuple(container_taxon_keys)

    return TaxonRegistry(included_taxa=included_taxa, containers=containers)
