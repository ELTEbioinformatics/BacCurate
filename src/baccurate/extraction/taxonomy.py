"""NCBI Taxonomy lookup for taxon assignment and taxon_match."""

from __future__ import annotations

import logging
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

from baccurate import paths
from baccurate.taxon_registry.registry import TaxonRegistry

logger = logging.getLogger(__name__)


class TaxonMatch(StrEnum):
    AGREE = "agree"
    REFINEMENT = "refinement"
    SAME_GENUS_OVERRIDE = "same_genus_override"
    CROSS_GENUS_OVERRIDE = "cross_genus_override"
    UNLISTED_TAXON = "unlisted_taxon"
    NOT_CHECKED = "not_checked"


_ABOVE_SPECIES_LINNAEAN_RANKS = frozenset(
    {
        "superkingdom",
        "domain",
        "kingdom",
        "phylum",
        "class",
        "order",
        "family",
        "genus",
    }
)
# Interned rank constants prevent retaining millions of duplicate strings from nodes.dmp.
_CANONICAL_RANKS = {rank: rank for rank in (*_ABOVE_SPECIES_LINNAEAN_RANKS, "species")}


def resolve_merged_dmp(nodes_dmp: Path, merged_dmp: Path | None = None) -> Path:
    """Resolve merged.dmp explicitly, beside nodes.dmp, or from the default taxonomy dir."""
    if merged_dmp is not None:
        return merged_dmp
    sibling = nodes_dmp.parent / "merged.dmp"
    if sibling.exists():
        return sibling
    return paths.DEFAULT_MERGED_DMP


def _is_unclassified_container_name(scientific_name: str) -> bool:
    lowered = scientific_name.lower()
    return (
        lowered.startswith("unclassified ")
        or lowered == "environmental samples"
        or lowered.endswith(" environmental samples")
    )


def _read_nodes_dmp(nodes_dmp: Path) -> dict[int, tuple[int, str]]:
    nodes: dict[int, tuple[int, str]] = {}
    with nodes_dmp.open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.split("|", 3)
            if len(parts) < 3:
                continue
            try:
                taxid = int(parts[0])
                parent = int(parts[1])
            except ValueError:
                continue
            nodes[taxid] = (parent, _CANONICAL_RANKS.get(parts[2].strip(), ""))
    return nodes


def _read_unclassified_containers(names_dmp: Path) -> frozenset[int]:
    unclassified: set[int] = set()
    with names_dmp.open("r", encoding="utf-8") as stream:
        for line in stream:
            if "scientific name" not in line:
                continue
            parts = line.split("|", 4)
            if len(parts) < 4 or parts[3].strip() != "scientific name":
                continue
            if not _is_unclassified_container_name(parts[1].strip()):
                continue
            try:
                unclassified.add(int(parts[0]))
            except ValueError:
                continue
    return frozenset(unclassified)


def _read_merged_dmp(merged_dmp: Path) -> dict[int, int]:
    if not merged_dmp.exists():
        logger.warning("merged.dmp not found at %s. Retired taxids won't resolve", merged_dmp)
        return {}
    merged: dict[int, int] = {}
    with merged_dmp.open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.split("|", 2)
            if len(parts) < 2:
                continue
            try:
                merged[int(parts[0])] = int(parts[1])
            except ValueError:
                continue
    return merged


class _LineageSummary(NamedTuple):
    above_species: frozenset[int]
    genera: frozenset[int]
    has_classified_species: bool


class RegisteredTaxonomy:
    """Bounded-memory NCBI Taxonomy lineage lookup for one extraction run."""

    __slots__ = (
        "_ancestors_by_taxon",
        "_genera_by_taxon",
        "_lineage_cache",
        "_merged",
        "_nodes",
        "_taxon_key_by_taxid",
        "_unclassified",
    )

    def __init__(
        self,
        *,
        nodes: dict[int, tuple[int, str]],
        unclassified: frozenset[int],
        merged: dict[int, int],
        taxon_registry: TaxonRegistry,
    ) -> None:
        self._nodes = nodes
        self._unclassified = unclassified
        self._merged = merged
        self._lineage_cache: dict[int, _LineageSummary | None] = {}
        self._ancestors_by_taxon: dict[str, frozenset[int]] = {}
        self._genera_by_taxon: dict[str, frozenset[int]] = {}
        self._taxon_key_by_taxid: dict[int, str | None] = {}
        for taxon_key, taxon in taxon_registry.included_taxa.items():
            for seed_taxid in taxon.taxids:
                taxid = self._resolve_taxid(seed_taxid)
                self._reject_overlap(taxid, taxid, taxon_key)
                self._taxon_key_by_taxid[taxid] = taxon_key
        for taxon_key, taxon in taxon_registry.included_taxa.items():
            ancestors: set[int] = set()
            genera: set[int] = set()
            for seed_taxid in taxon.taxids:
                taxid = self._resolve_taxid(seed_taxid)
                for node_id in self._walk_to_root(taxid):
                    self._reject_overlap(taxid, node_id, taxon_key)
                    ancestors.add(node_id)
                    if self._nodes[node_id][1] == "genus":
                        genera.add(node_id)
            self._ancestors_by_taxon[taxon_key] = frozenset(ancestors)
            self._genera_by_taxon[taxon_key] = frozenset(genera)

    @classmethod
    def load(
        cls,
        *,
        nodes_dmp: Path,
        names_dmp: Path,
        taxon_registry: TaxonRegistry,
        merged_dmp: Path | None = None,
    ) -> RegisteredTaxonomy:
        """Load nodes.dmp, names.dmp, and merged.dmp once for an extraction run."""
        resolved_merged = resolve_merged_dmp(nodes_dmp, merged_dmp)
        logger.info("Loading NCBI taxonomy lookup from %s and %s", nodes_dmp, names_dmp)
        nodes = _read_nodes_dmp(nodes_dmp)
        unclassified = _read_unclassified_containers(names_dmp)
        merged = _read_merged_dmp(resolved_merged)
        return cls(
            nodes=nodes,
            unclassified=unclassified,
            merged=merged,
            taxon_registry=taxon_registry,
        )

    def registered_taxon_key(self, taxid: int) -> str | None:
        taxid = self._resolve_taxid(taxid)
        if taxid not in self._taxon_key_by_taxid:
            self._taxon_key_by_taxid[taxid] = next(
                (
                    taxon_key
                    for ancestor in self._walk_to_root(taxid)
                    if (taxon_key := self._taxon_key_by_taxid.get(ancestor)) is not None
                ),
                None,
            )
        return self._taxon_key_by_taxid[taxid]

    def _reject_overlap(self, taxid: int, ancestor: int, taxon_key: str) -> None:
        owner = self._taxon_key_by_taxid.get(ancestor, taxon_key)
        if owner != taxon_key:
            raise ValueError(f"taxid {taxid} is in the subtrees of both {owner} and {taxon_key}")

    def _resolve_taxid(self, taxid: int) -> int:
        seen: set[int] = set()
        while taxid in self._merged and taxid not in seen:
            seen.add(taxid)
            taxid = self._merged[taxid]
        return taxid

    def _walk_to_root(self, taxid: int) -> list[int]:
        chain: list[int] = []
        current = taxid
        seen: set[int] = set()
        while current not in seen:
            node = self._nodes.get(current)
            if node is None:
                break
            seen.add(current)
            chain.append(current)
            parent, _ = node
            if parent == current:
                break
            current = parent
        return chain

    def _summarize_lineage(self, resolved_taxid: int) -> _LineageSummary | None:
        if resolved_taxid in self._lineage_cache:
            return self._lineage_cache[resolved_taxid]
        chain = self._walk_to_root(resolved_taxid)
        if not chain:
            self._lineage_cache[resolved_taxid] = None
            return None
        in_unclassified = False
        has_classified_species = False
        above_species: set[int] = set()
        genera: set[int] = set()
        for node_id in reversed(chain):
            if node_id in self._unclassified:
                in_unclassified = True
            rank = self._nodes[node_id][1]
            if rank in _ABOVE_SPECIES_LINNAEAN_RANKS:
                above_species.add(node_id)
                if rank == "genus":
                    genera.add(node_id)
            elif rank == "species" and not in_unclassified:
                has_classified_species = True
        summary = _LineageSummary(
            above_species=frozenset(above_species),
            genera=frozenset(genera),
            has_classified_species=has_classified_species,
        )
        self._lineage_cache[resolved_taxid] = summary
        return summary

    def compare_registered_taxa(self, submitted_key: str, genome_key: str) -> TaxonMatch:
        if submitted_key == genome_key:
            return TaxonMatch.AGREE
        if self._genera_by_taxon[submitted_key] & self._genera_by_taxon[genome_key]:
            return TaxonMatch.SAME_GENUS_OVERRIDE
        return TaxonMatch.CROSS_GENUS_OVERRIDE

    def compare_unregistered_organism(self, taxid: int | None, genome_key: str) -> TaxonMatch:
        if taxid is None:
            return TaxonMatch.REFINEMENT
        summary = self._summarize_lineage(self._resolve_taxid(taxid))
        if summary is None:
            return TaxonMatch.REFINEMENT
        if (
            not summary.has_classified_species
            and summary.above_species <= self._ancestors_by_taxon[genome_key]
        ):
            return TaxonMatch.REFINEMENT
        if summary.genera & self._genera_by_taxon[genome_key]:
            return TaxonMatch.SAME_GENUS_OVERRIDE
        return TaxonMatch.CROSS_GENUS_OVERRIDE
