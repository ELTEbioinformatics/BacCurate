"""Build the BioSample index from ID lists, ATB metadata, and sequence accessions."""

from __future__ import annotations

import logging
import zlib
from datetime import date
from pathlib import Path

import pandas as pd

from baccurate.adapters.compressed_io import open_deterministic_gzip_text
from baccurate.adapters.script_logging import script_logging
from baccurate.paths import TAXA_YAML
from baccurate.preparation.atb import load_atb_index_data
from baccurate.preparation.staging import staged_outputs
from baccurate.provenance.biosample_index import (
    BiosampleIndexInputs,
    BiosampleIndexOutput,
    BiosampleIndexProvenance,
    FileDigest,
    ManifestRecord,
    provenance_path_for,
)
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import MultiFileSnapshotManifest, SnapshotManifest
from baccurate.taxon_registry.registry import TaxonRegistry, load_taxon_registry
from baccurate.taxon_registry.species_label_matching import NA

log = logging.getLogger(__name__)

MANIFEST_LABELS = {
    "biosample": "BioSample",
    "biosample_dump": "BioSample Dump",
    "taxonomy": "NCBI Taxonomy",
    "sra": "SRA",
    "genbank": "GenBank Assembly",
    "refseq": "RefSeq Assembly",
    "atb": "AllTheBacteria",
}

SEQUENCE_ACCESSION_INTERMEDIATES = (
    ("sra_runs.tsv.gz", "sra_run_accessions"),
    ("genbank_assemblies.tsv.gz", "genbank_assembly_accessions"),
    ("refseq_assemblies.tsv.gz", "refseq_assembly_accessions"),
    ("sra_bioprojects.tsv.gz", "sra_bioproject_accessions"),
    ("genbank_bioprojects.tsv.gz", "genbank_bioproject_accessions"),
)
COLUMNS = [
    "accession",
    "taxon_biosample",
    "in_atb",
    "atb_species",
    "atb_hq",
    "taxid",
    "organism_value",
    *(column for _, column in SEQUENCE_ACCESSION_INTERMEDIATES),
]


def load_prepared_taxon_keys(summary_path: Path) -> list[str]:
    """Read taxon keys in summary order."""
    summary = pd.read_csv(summary_path, sep="\t", dtype=str, keep_default_na=False)
    if "taxon_key" not in summary.columns:
        raise ValueError(f"{summary_path}: expected a taxon_key column")
    if "status" in summary.columns:
        incomplete = summary.loc[summary["status"] != "ok", "taxon_key"].tolist()
        if incomplete:
            log.warning(
                "Summary flags incomplete taxon-key fetch(es). re-fetch: %s",
                ", ".join(incomplete),
            )
    return summary["taxon_key"].tolist()


def load_taxonomy_branch(
    id_lists_dir: Path,
    taxon_keys: list[str],
) -> tuple[pd.DataFrame, tuple[FileDigest, ...]]:
    """Load taxon-key TSVs, skipping missing files and keeping the first match on overlap."""
    frames = []
    digests: list[FileDigest] = []
    for taxon_key in taxon_keys:
        f = id_lists_dir / f"{taxon_key}.tsv"
        if not f.exists():
            continue
        file_sha256 = sha256_file(f)
        log.info("id_lists file: %s | sha256: %s", f, file_sha256)
        digests.append(FileDigest(name=f"id_lists/{taxon_key}.tsv", sha256=file_sha256))
        d = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
        if d.empty:
            continue
        d = d.rename(columns={"organism": "organism_value"})
        d["taxon_biosample"] = taxon_key
        frames.append(d[["accession", "taxid", "taxon_biosample", "organism_value"]])

    if not frames:
        return (
            pd.DataFrame(columns=["accession", "taxid", "taxon_biosample", "organism_value"]),
            tuple(digests),
        )

    tax = pd.concat(frames, ignore_index=True)
    conflicts = tax[tax.duplicated("accession", keep=False)]
    if not conflicts.empty:
        n = conflicts["accession"].nunique()
        log.warning(
            "%d accession(s) matched more than one taxon-key query. Keeping first by summary order",
            n,
        )
    tax = tax.drop_duplicates("accession", keep="first")
    log.info("NCBI taxonomy: %d accessions across %d taxon-key files", len(tax), len(frames))
    return tax, tuple(digests)


def load_biosample_linked_accession_column(
    directory: Path,
    filename: str,
    accession_column: str,
) -> tuple[pd.Series, FileDigest]:
    path = directory / filename
    intermediate_table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    expected_columns = ["accession", accession_column]
    if list(intermediate_table.columns) != expected_columns:
        raise ValueError(f"{path}: expected ordered columns {expected_columns}")
    if intermediate_table[expected_columns].eq("").any(axis=None):
        raise ValueError(f"{path}: missing values are not allowed")
    if intermediate_table["accession"].duplicated().any():
        raise ValueError(f"{path}: duplicate BioSample accession")
    file_sha256 = sha256_file(path)
    log.info("sequence_accessions intermediate: %s | sha256: %s", path, file_sha256)
    return (
        intermediate_table.set_index("accession")[accession_column],
        FileDigest(name=f"sequence_accessions/{filename}", sha256=file_sha256),
    )


def _load_and_check_manifests(manifest_paths: dict[str, Path]) -> dict[str, ManifestRecord]:
    manifests = {}
    records: dict[str, ManifestRecord] = {}
    for key in MANIFEST_LABELS:
        manifest_path = manifest_paths[key]
        manifest_type = MultiFileSnapshotManifest if key == "taxonomy" else SnapshotManifest
        manifest = manifest_type.load(manifest_path)
        manifest_sha256 = sha256_file(manifest_path)
        log.info(
            "%s manifest: snapshot_id=%s | metadata_reference_date=%s | sha256=%s",
            MANIFEST_LABELS[key],
            manifest.snapshot_id,
            manifest.metadata_reference_date,
            manifest_sha256,
        )
        manifests[key] = manifest
        records[key] = ManifestRecord(
            snapshot_id=manifest.snapshot_id,
            manifest_sha256=manifest_sha256,
        )

    biosample_manifest = manifests["biosample"]
    biosample_dump_manifest = manifests["biosample_dump"]
    if biosample_manifest.derived_from != biosample_dump_manifest.snapshot_id:
        raise ValueError(
            f"BioSample manifest derived_from {biosample_manifest.derived_from!r} "
            f"does not match BioSample Dump snapshot_id {biosample_dump_manifest.snapshot_id!r}"
        )

    biosample_reference_date = biosample_manifest.metadata_reference_date
    if biosample_dump_manifest.metadata_reference_date != biosample_reference_date:
        raise ValueError(
            f"BioSample Dump metadata reference date "
            f"{biosample_dump_manifest.metadata_reference_date} does not match BioSample "
            f"metadata reference date {biosample_reference_date}"
        )

    for key in ("sra", "genbank", "refseq"):
        if manifests[key].metadata_reference_date < biosample_reference_date:
            raise ValueError(
                f"{MANIFEST_LABELS[key]} metadata reference date "
                f"{manifests[key].metadata_reference_date} predates BioSample "
                f"metadata reference date {biosample_reference_date}"
            )
    return records


def build(
    *,
    id_lists_dir: Path,
    atb_path: Path,
    sequence_accessions_dir: Path,
    output_path: Path,
    manifest_paths: dict[str, Path],
    taxon_registry: TaxonRegistry,
    taxa_yaml_path: Path = TAXA_YAML,
    provenance_path: Path | None = None,
) -> None:
    """Write the index (gzipped if .gz); manifest_paths is keyed by MANIFEST_LABELS."""
    log.info("run date: %s", date.today().isoformat())
    log.info("id_lists dir:  %s", id_lists_dir)
    taxa_yaml_sha256 = sha256_file(taxa_yaml_path)
    log.info("taxa.yaml: %s | sha256: %s", taxa_yaml_path, taxa_yaml_sha256)
    atb_sha256 = sha256_file(atb_path)
    log.info("atb_metadata:  %s", atb_path)
    log.info("  sha256: %s", atb_sha256)
    manifest_records = _load_and_check_manifests(manifest_paths)

    loaded = {
        column: load_biosample_linked_accession_column(sequence_accessions_dir, filename, column)
        for filename, column in SEQUENCE_ACCESSION_INTERMEDIATES
    }
    sequence_accessions_by_column = {column: series for column, (series, _) in loaded.items()}
    sequence_accession_digests = tuple(digest for _, digest in loaded.values())

    summary_path = id_lists_dir / "summary.tsv"
    summary_sha256 = sha256_file(summary_path)
    log.info("id_lists summary: %s | sha256: %s", summary_path, summary_sha256)
    taxon_keys = load_prepared_taxon_keys(summary_path)
    tax, id_list_digests = load_taxonomy_branch(id_lists_dir, taxon_keys)
    tax_acc = set(tax["accession"])

    registered_atb_acc, atb_by_acc = load_atb_index_data(atb_path, taxon_registry, tax_acc)
    log.info("ATB registered accessions: %d", len(registered_atb_acc))

    scope = sorted(tax_acc | registered_atb_acc)
    if not scope:
        raise ValueError("no taxonomy id_lists and no registered ATB accessions found")

    org_by_acc = dict(zip(tax["accession"], tax["organism_value"], strict=True))
    bio_by_acc = dict(zip(tax["accession"], tax["taxon_biosample"], strict=True))
    taxid_by_acc = dict(zip(tax["accession"], tax["taxid"], strict=True))

    df = pd.DataFrame({"accession": scope})
    df["taxon_biosample"] = df["accession"].map(bio_by_acc).fillna(NA)
    df["in_atb"] = ["true" if acc in atb_by_acc else "false" for acc in scope]
    df["atb_species"] = [
        NA if (entry := atb_by_acc.get(acc)) is None else entry.atb_species for acc in scope
    ]
    df["atb_hq"] = [NA if (entry := atb_by_acc.get(acc)) is None else entry.atb_hq for acc in scope]
    df["taxid"] = df["accession"].map(taxid_by_acc).fillna(NA).replace("", NA)
    df["organism_value"] = df["accession"].map(org_by_acc).fillna(NA)
    for column, accessions_by_biosample in sequence_accessions_by_column.items():
        df[column] = df["accession"].map(accessions_by_biosample).fillna(NA)
    df = df[COLUMNS]

    in_atb_acc = set(atb_by_acc)
    log.info(
        "index rows: %d | taxonomy-only: %d | atb-only: %d | both: %d",
        len(df),
        len(tax_acc - in_atb_acc),
        len(in_atb_acc - tax_acc),
        len(tax_acc & in_atb_acc),
    )
    atb_hq_counts = df["atb_hq"].value_counts()
    log.info(
        "in_atb=true: %d | atb_species != NA: %d | atb_hq=true: %d | atb_hq=false: %d | "
        "atb_hq=NA: %d | taxon_biosample=NA (atb-only): %d",
        int((df["in_atb"] == "true").sum()),
        int((df["atb_species"] != NA).sum()),
        int(atb_hq_counts.get("true", 0)),
        int(atb_hq_counts.get("false", 0)),
        int(atb_hq_counts.get(NA, 0)),
        int((df["taxon_biosample"] == NA).sum()),
    )
    counts = df["taxon_biosample"].value_counts().to_dict()
    log.info("taxon_biosample counts: %s", {k: counts[k] for k in sorted(counts)})

    provenance_path = provenance_path or provenance_path_for(output_path)
    with staged_outputs() as stage:
        staged_path = stage(output_path)
        if output_path.suffix == ".gz":
            with open_deterministic_gzip_text(staged_path) as text_stream:
                df.to_csv(text_stream, sep="\t", index=False, lineterminator="\n")
        else:
            df.to_csv(staged_path, sep="\t", index=False, lineterminator="\n")
        index_sha256 = sha256_file(staged_path)
        provenance = BiosampleIndexProvenance(
            biosample_index=BiosampleIndexOutput(
                name=output_path.name,
                sha256=index_sha256,
                rows=len(df),
            ),
            manifests=manifest_records,
            inputs=BiosampleIndexInputs(
                taxa_yaml_sha256=taxa_yaml_sha256,
                atb_metadata=FileDigest(name=atb_path.name, sha256=atb_sha256),
                id_lists_summary=FileDigest(name="id_lists/summary.tsv", sha256=summary_sha256),
                id_lists=id_list_digests,
                sequence_accessions=sequence_accession_digests,
            ),
        )
        provenance.write(stage(provenance_path))
    log.info("wrote index -> %s (%d rows)", output_path, len(df))
    log.info("  sha256: %s", index_sha256)
    log.info("wrote provenance -> %s", provenance_path)


def prepare(
    *,
    id_lists_dir: Path,
    atb_path: Path,
    sequence_accessions_dir: Path,
    output_path: Path,
    manifest_paths: dict[str, Path],
    taxa_yaml_path: Path = TAXA_YAML,
    provenance_path: Path | None = None,
    log_dir: Path | None = None,
) -> int:
    """Run build with a log beside output_path and return the exit status."""
    log_dir = log_dir or output_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    with script_logging(log, log_dir / "prepare_index.log"):
        try:
            build(
                id_lists_dir=id_lists_dir,
                atb_path=atb_path,
                sequence_accessions_dir=sequence_accessions_dir,
                output_path=output_path,
                manifest_paths=manifest_paths,
                taxon_registry=load_taxon_registry(taxa_yaml_path),
                taxa_yaml_path=taxa_yaml_path,
                provenance_path=provenance_path,
            )
        except (OSError, ValueError, EOFError, zlib.error) as error:
            log.error("build failed: %s", error)
            return 1
    return 0
