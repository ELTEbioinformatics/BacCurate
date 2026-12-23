"""Select the BioSamples that the preparation steps keep."""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from baccurate.preparation.ani import AniSpecies, load_ani_species
from baccurate.preparation.atb import AtbEntry, load_atb_index_data
from baccurate.provenance.sha256 import sha256_file
from baccurate.taxon_registry.registry import TaxonRegistry


class BiosampleScope(NamedTuple):
    """In-scope BioSample accessions and the genome results known for them."""

    accessions: set[str]
    ani_by_accession: dict[str, AniSpecies]
    atb_by_accession: dict[str, AtbEntry]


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


def build_closure(
    nodes_dmp: Path, merged_dmp: Path, taxon_registry: TaxonRegistry, log: logging.Logger
) -> dict[int, str]:
    """Map each registered taxon's taxid subtrees and merged retired taxids to its taxon key."""
    log.info("input: %s | sha256: %s", nodes_dmp, sha256_file(nodes_dmp))
    children: dict[int, list[int]] = defaultdict(list)
    for taxid, parent in _read_dmp_pairs(nodes_dmp):
        if taxid != parent:
            children[parent].append(taxid)

    closure: dict[int, str] = {}
    for taxon_key, taxon in taxon_registry.included_taxa.items():
        queue = deque(taxon.taxids)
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

    if merged_dmp.exists():
        log.info("input: %s | sha256: %s", merged_dmp, sha256_file(merged_dmp))
        added = 0
        for old, new in _read_dmp_pairs(merged_dmp):
            taxon_key = closure.get(new)
            if taxon_key is not None and old not in closure:
                closure[old] = taxon_key
                added += 1
        log.info("merged.dmp: mapped %d retired taxid(s) into scope", added)
    else:
        log.warning("merged.dmp not found at %s. Retired taxids won't resolve", merged_dmp)

    log.info("closure: %d taxids across %d taxon keys", len(closure), len(set(closure.values())))
    return closure


def load_scope(
    biosample_taxon_accessions: set[str] | None,
    *,
    ani_path: Path,
    atb_path: Path,
    closure: Mapping[int, str],
    taxon_registry: TaxonRegistry,
    log: logging.Logger,
) -> BiosampleScope:
    """Return BioSamples with a registered BioSample taxon, ANI species, or ATB species call.

    Keeps unlisted genome results for in-scope BioSamples; None scopes to registered genome
    results only.
    """
    taxon_accessions = biosample_taxon_accessions or set()
    for path in (ani_path, atb_path):
        log.info("input: %s | sha256: %s", path, sha256_file(path))
    ani_by_accession, disagreeing = load_ani_species(ani_path, closure)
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
        atb_path, taxon_registry, taxon_accessions | registered_ani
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
    )
