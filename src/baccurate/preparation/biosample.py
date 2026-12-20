"""Split the BioSample dump into per-taxon ID lists and a subset XML."""

from __future__ import annotations

import gzip
import hashlib
import logging
import zlib
from collections import defaultdict, deque
from contextlib import ExitStack
from datetime import UTC, date, datetime
from pathlib import Path
from typing import BinaryIO

from lxml import etree

from baccurate.adapters.compressed_io import open_deterministic_gzip_text
from baccurate.adapters.script_logging import script_logging
from baccurate.paths import TAXA_YAML
from baccurate.preparation.atb import load_registered_atb_accessions
from baccurate.preparation.staging import staged_outputs
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotFile, SnapshotManifest
from baccurate.taxon_registry.registry import TaxonRegistry, load_taxon_registry

log = logging.getLogger(__name__)

PROGRESS_EVERY = 2_000_000
ID_LIST_HEADER = "accession\ttaxid\torganism\n"
SUMMARY_HEADER = "taxon_key\trun_date\ttaxids\tsnapshot_file\trows\tstatus\tsha256\n"
DUMP_URL = "https://ftp.ncbi.nlm.nih.gov/biosample/"


class _Sha256Reader:
    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self.digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        data = self._stream.read(size)
        self.digest.update(data)
        return data


def target_seeds(
    taxon_registry: TaxonRegistry,
) -> tuple[dict[int, str], dict[str, str]]:
    seeds: dict[int, str] = {}
    taxids_of: dict[str, str] = {}
    for taxon in taxon_registry.included_taxa.values():
        taxids_of[taxon.key] = " ".join(str(taxid) for taxid in taxon.taxids)
        for taxid in taxon.taxids:
            seeds[taxid] = taxon.key
    return seeds, taxids_of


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


def build_closure(nodes_dmp: Path, merged_dmp: Path, seeds: dict[int, str]) -> dict[int, str]:
    """Map each seed's taxid subtree and merged retired taxids to its taxon key."""
    log.info("loading %s", nodes_dmp)
    children: dict[int, list[int]] = defaultdict(list)
    for taxid, parent in _read_dmp_pairs(nodes_dmp):
        if taxid != parent:
            children[parent].append(taxid)

    closure: dict[int, str] = {}
    for seed, taxon_key in seeds.items():
        queue = deque([seed])
        while queue:
            taxid = queue.popleft()
            previous = closure.get(taxid)
            if previous is not None:
                if previous != taxon_key:
                    log.warning(
                        "taxid %d in subtrees of both %s and %s. Keeping %s",
                        taxid,
                        previous,
                        taxon_key,
                        previous,
                    )
                continue
            closure[taxid] = taxon_key
            queue.extend(children.get(taxid, ()))
    del children

    if merged_dmp.exists():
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


def _stream(
    dump_path: Path,
    closure: dict[int, str],
    atb_scope: set[str],
    id_list_paths: dict[str, Path],
    subset_path: Path | None,
) -> tuple[dict[str, int], str]:
    """Return (per-taxon counts, dump sha256)."""
    counts = dict.fromkeys(id_list_paths, 0)
    seen = 0
    subset_kept = 0
    with ExitStack() as stack:
        handles = {
            key: stack.enter_context(path.open("w", encoding="utf-8", newline="\n"))
            for key, path in id_list_paths.items()
        }
        for handle in handles.values():
            handle.write(ID_LIST_HEADER)
        subset = None
        if subset_path is not None:
            subset = stack.enter_context(open_deterministic_gzip_text(subset_path))
            subset.write('<?xml version="1.0" encoding="UTF-8"?>\n<BioSampleSet>\n')

        hashed_dump = _Sha256Reader(stack.enter_context(dump_path.open("rb")))
        dump = (
            stack.enter_context(gzip.GzipFile(fileobj=hashed_dump))
            if dump_path.suffix == ".gz"
            else hashed_dump
        )
        for _event, element in etree.iterparse(
            dump, events=("end",), tag="BioSample", huge_tree=True
        ):
            seen += 1
            accession = element.get("accession")
            if accession:
                taxon_key = None
                organism = element.find("Description/Organism")
                if organism is not None:
                    raw_taxid = organism.get("taxonomy_id")
                    if raw_taxid and raw_taxid.isdigit():
                        taxon_key = closure.get(int(raw_taxid))
                        if taxon_key is not None:
                            handles[taxon_key].write(
                                f"{accession}\t{raw_taxid}\t{organism.get('taxonomy_name', '')}\n"
                            )
                            counts[taxon_key] += 1
                if subset is not None and (taxon_key is not None or accession in atb_scope):
                    subset.write(etree.tostring(element, encoding="unicode", with_tail=False))
                    subset.write("\n")
                    subset_kept += 1

            # Free parsed nodes to bound memory.
            element.clear()
            parent = element.getparent()
            if parent is not None:
                while element.getprevious() is not None:
                    del parent[0]
            if seen % PROGRESS_EVERY == 0:
                log.info(
                    "… %d records scanned, %d matched taxonomy, %d in subset",
                    seen,
                    sum(counts.values()),
                    subset_kept,
                )
        if subset is not None:
            subset.write("</BioSampleSet>\n")
        # Drain unread bytes so sha256 covers the full file.
        while hashed_dump.read(1 << 20):
            pass

    log.info(
        "done: %d records scanned, %d matched taxonomy, %d written to subset",
        seen,
        sum(counts.values()),
        subset_kept,
    )
    return counts, hashed_dump.digest.hexdigest()


def _write_summary(
    path: Path,
    counts: dict[str, int],
    taxids_of: dict[str, str],
    id_list_paths: dict[str, Path],
    snapshot_file: str,
) -> None:
    run_date = date.today().isoformat()
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(SUMMARY_HEADER)
        for taxon_key, rows in counts.items():
            digest = sha256_file(id_list_paths[taxon_key])
            stream.write(
                f"{taxon_key}\t{run_date}\t{taxids_of[taxon_key]}\t{snapshot_file}\t{rows}\tok\t"
                f"{digest}\n"
            )


def build(
    *,
    dump_path: Path,
    atb_path: Path,
    nodes_dmp: Path,
    merged_dmp: Path,
    id_lists_dir: Path,
    subset_path: Path | None,
    manifest_path: Path,
    dump_manifest_path: Path,
    retrieved_on: date,
    taxon_registry: TaxonRegistry,
) -> None:
    """Build ID lists, manifests, and optional subset atomically (all or nothing)."""
    if subset_path is not None and subset_path.suffix != ".gz":
        raise ValueError(f"{subset_path}: subset path must end with .gz")
    log.info("dump: %s (%d bytes)", dump_path, dump_path.stat().st_size)
    log.info("input: %s | sha256: %s", nodes_dmp, sha256_file(nodes_dmp))
    if merged_dmp.exists():
        log.info("input: %s | sha256: %s", merged_dmp, sha256_file(merged_dmp))
    seeds, taxids_of = target_seeds(taxon_registry)
    closure = build_closure(nodes_dmp, merged_dmp, seeds)

    atb_scope: set[str] = set()
    if subset_path is not None:
        log.info("input: %s | sha256: %s", atb_path, sha256_file(atb_path))
        log.info("loading ATB scope from %s", atb_path)
        atb_scope = load_registered_atb_accessions(atb_path, taxon_registry)
        log.info("ATB scope: %d accessions map to a registered taxon key", len(atb_scope))

    with staged_outputs() as stage:
        id_list_paths = {key: stage(id_lists_dir / f"{key}.tsv") for key in taxids_of}
        staged_subset_path = None if subset_path is None else stage(subset_path)
        counts, dump_sha256 = _stream(
            dump_path, closure, atb_scope, id_list_paths, staged_subset_path
        )
        log.info("input: %s | sha256: %s", dump_path, dump_sha256)
        _write_summary(
            stage(id_lists_dir / "summary.tsv"), counts, taxids_of, id_list_paths, dump_path.name
        )
        dump_snapshot_id = f"ncbi-biosample-{retrieved_on.isoformat()}"
        SnapshotManifest(
            snapshot_id=dump_snapshot_id,
            provider="NCBI BioSample",
            url=DUMP_URL,
            retrieved_on=retrieved_on,
            snapshot_as_of=None,
            file=SnapshotFile(name=dump_path.name, sha256=dump_sha256),
        ).write(stage(dump_manifest_path))
        log.info("manifest: %s", dump_manifest_path)
        if staged_subset_path is not None:
            subset_sha256 = sha256_file(staged_subset_path)
            SnapshotManifest(
                snapshot_id=f"baccurate-biosample-subset-{retrieved_on.isoformat()}",
                provider="BacCurate",
                url=None,
                retrieved_on=retrieved_on,
                snapshot_as_of=None,
                derived_from=dump_snapshot_id,
                file=SnapshotFile(name=subset_path.name, sha256=subset_sha256),
            ).write(stage(manifest_path))
            log.info("subset: %s | sha256: %s", subset_path, subset_sha256)
            log.info("manifest: %s", manifest_path)
    log.info("per-taxon-key rows: %s", counts)


def prepare(
    *,
    dump_path: Path,
    atb_path: Path,
    nodes_dmp: Path,
    merged_dmp: Path,
    id_lists_dir: Path,
    subset_path: Path | None,
    manifest_path: Path,
    dump_manifest_path: Path,
    log_dir: Path | None = None,
    retrieved_on: date | None = None,
    taxa_yaml_path: Path = TAXA_YAML,
) -> int:
    """Run build with a log beside id_lists_dir and return the exit status.

    retrieved_on defaults to the UTC date of the dump's modification time.
    """
    log_dir = log_dir or id_lists_dir.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    with script_logging(log, log_dir / "prepare_biosample.log"):
        try:
            build(
                dump_path=dump_path,
                atb_path=atb_path,
                nodes_dmp=nodes_dmp,
                merged_dmp=merged_dmp,
                id_lists_dir=id_lists_dir,
                subset_path=subset_path,
                manifest_path=manifest_path,
                dump_manifest_path=dump_manifest_path,
                retrieved_on=retrieved_on
                or datetime.fromtimestamp(dump_path.stat().st_mtime, UTC).date(),
                taxon_registry=load_taxon_registry(taxa_yaml_path),
            )
        except (OSError, ValueError, EOFError, zlib.error, etree.XMLSyntaxError) as error:
            log.error("build failed: %s", error)
            return 1
    return 0
