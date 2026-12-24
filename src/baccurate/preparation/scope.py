"""Select the BioSamples that the preparation steps keep."""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from baccurate.paths import TAXA_YAML
from baccurate.preparation.ani import AniSpecies, load_ani_species
from baccurate.preparation.atb import AtbEntry, load_atb_index_data
from baccurate.provenance.sha256 import sha256_file
from baccurate.taxon_registry.registry import TaxonRegistry, load_taxon_registry


@dataclass(frozen=True)
class ScopeInputs:
    """Input files that decide which BioSamples are in scope."""

    ani_path: Path
    atb_path: Path
    nodes_dmp: Path
    merged_dmp: Path
    taxa_yaml_path: Path = TAXA_YAML

    @cached_property
    def taxon_registry(self) -> TaxonRegistry:
        return load_taxon_registry(self.taxa_yaml_path)


class TaxonClosure(NamedTuple):
    """In-scope taxid-to-taxon-key map and taxonomy dump SHA-256 digests."""

    taxon_key_by_taxid: dict[int, str]
    sha256_by_path: dict[Path, str]


class BiosampleScope(NamedTuple):
    """In-scope BioSample accessions, their ANI/ATB results, and those files' SHA-256 digests."""

    accessions: set[str]
    ani_by_accession: dict[str, AniSpecies]
    atb_by_accession: dict[str, AtbEntry]
    sha256_by_path: dict[Path, str]


def find_id_lists(
    id_lists_dir: Path, taxon_registry: TaxonRegistry, log: logging.Logger
) -> dict[str, Path]:
    """Return existing ID-list paths in summary.tsv order.

    Raise ValueError if summary.tsv taxon keys differ from taxon_registry.
    """
    summary_path = id_lists_dir / "summary.tsv"
    summary = pd.read_csv(summary_path, sep="\t", dtype=str, keep_default_na=False)
    if "taxon_key" not in summary.columns:
        raise ValueError(f"{summary_path}: expected a taxon_key column")
    taxon_keys = summary["taxon_key"].tolist()
    if mismatched := sorted(set(taxon_keys) ^ set(taxon_registry.taxon_keys)):
        raise ValueError(
            f"{summary_path}: taxon keys do not match the taxon registry: "
            f"{', '.join(mismatched)}. Rerun the biosample step"
        )
    if "status" in summary.columns:
        incomplete = summary.loc[summary["status"] != "ok", "taxon_key"].tolist()
        if incomplete:
            log.warning(
                "Summary flags incomplete taxon-key fetch(es). re-fetch: %s",
                ", ".join(incomplete),
            )
    paths = {taxon_key: id_lists_dir / f"{taxon_key}.tsv" for taxon_key in taxon_keys}
    return {taxon_key: path for taxon_key, path in paths.items() if path.exists()}


def _hash_input(path: Path, log: logging.Logger) -> str:
    digest = sha256_file(path)
    log.info("input: %s | sha256: %s", path, digest)
    return digest


def _read_dmp_pairs(path: Path) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.split("|", 2)
            if len(parts) < 2:
                continue
            try:
                pairs.append((int(parts[0]), int(parts[1])))
            except ValueError:
                continue
    return pairs


def build_closure(scope_inputs: ScopeInputs, log: logging.Logger) -> TaxonClosure:
    """Map each registered taxon's taxid subtrees and merged retired taxids to its taxon key."""
    nodes_dmp, merged_dmp = scope_inputs.nodes_dmp, scope_inputs.merged_dmp
    sha256_by_path = {nodes_dmp: _hash_input(nodes_dmp, log)}
    children: dict[int, list[int]] = defaultdict(list)
    for taxid, parent in _read_dmp_pairs(nodes_dmp):
        if taxid != parent:
            children[parent].append(taxid)

    merged: dict[int, int] = {}
    if merged_dmp.exists():
        sha256_by_path[merged_dmp] = _hash_input(merged_dmp, log)
        merged = dict(_read_dmp_pairs(merged_dmp))
    else:
        log.warning("merged.dmp not found at %s. Retired taxids won't resolve", merged_dmp)

    closure: dict[int, str] = {}
    for taxon_key, taxon in scope_inputs.taxon_registry.included_taxa.items():
        queue = deque(merged.get(taxid, taxid) for taxid in taxon.taxids)
        while queue:
            taxid = queue.popleft()
            previous = closure.get(taxid)
            if previous is not None:
                if previous != taxon_key:
                    raise ValueError(
                        f"taxid {taxid} is in the subtrees of both {previous} and {taxon_key}"
                    )
                continue
            closure[taxid] = taxon_key
            queue.extend(children.get(taxid, ()))
    del children

    retired = {old: closure[new] for old, new in merged.items() if new in closure}
    closure |= retired
    log.info("merged.dmp: mapped %d retired taxid(s) into scope", len(retired))

    log.info("closure: %d taxids across %d taxon keys", len(closure), len(set(closure.values())))
    return TaxonClosure(closure, sha256_by_path)


def load_scope(
    biosample_taxon_accessions: set[str] | None,
    *,
    scope_inputs: ScopeInputs,
    closure: Mapping[int, str],
    log: logging.Logger,
) -> BiosampleScope:
    """Return BioSamples with a registered BioSample taxon, ANI species, or ATB species call.

    Keeps unlisted genome results for in-scope BioSamples; None scopes to registered genome
    results only.
    """
    taxon_accessions = biosample_taxon_accessions or set()
    sha256_by_path = {
        path: _hash_input(path, log) for path in (scope_inputs.ani_path, scope_inputs.atb_path)
    }
    ani_by_accession, disagreeing = load_ani_species(scope_inputs.ani_path, closure)
    registered_ani = {
        accession for accession, species in ani_by_accession.items() if species.taxid in closure
    }
    log.info(
        "ANI species: %d BioSamples | registered: %d | none because assemblies disagree: %d",
        len(ani_by_accession),
        len(registered_ani),
        disagreeing,
    )
    registered_atb, atb_by_accession = load_atb_index_data(
        scope_inputs.atb_path, scope_inputs.taxon_registry, taxon_accessions | registered_ani
    )
    log.info("registered ATB species calls: %d BioSamples", len(registered_atb))
    accessions = taxon_accessions | registered_ani | registered_atb
    if biosample_taxon_accessions is not None:
        log.info(
            "scope: %d BioSamples | registered BioSample taxon: %d | only through ANI: %d | "
            "only through ATB: %d",
            len(accessions),
            len(taxon_accessions),
            len(registered_ani - taxon_accessions - registered_atb),
            len(registered_atb - taxon_accessions - registered_ani),
        )
    return BiosampleScope(
        accessions,
        {
            accession: species
            for accession, species in ani_by_accession.items()
            if accession in accessions
        },
        atb_by_accession,
        sha256_by_path,
    )
