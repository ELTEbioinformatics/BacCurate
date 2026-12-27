"""Build the BioSample index from ID lists, genome results, and SRA and assembly data."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

from baccurate.adapters.compressed_io import open_deterministic_gzip_text
from baccurate.adapters.staging import staged_outputs
from baccurate.adapters.tsv import iter_tsv_rows
from baccurate.preparation import sequence_accessions
from baccurate.preparation.inputs import require_files
from baccurate.preparation.scope import ScopeInputs, build_closure, find_id_lists, load_scope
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
from baccurate.snapshots import BULK_REPORT_KEYS, INDEX_MANIFEST_KEYS, SNAPSHOTS
from baccurate.taxon_registry.species_label_matching import NA

log = logging.getLogger(__name__)

SEQUENCE_ACCESSION_INTERMEDIATES: tuple[tuple[str, str], ...] = (
    *(report.sequence_table for report in sequence_accessions.BULK_REPORTS.values()),
    *(
        report.bioproject_table
        for report in sequence_accessions.BULK_REPORTS.values()
        if report.bioproject_table is not None
    ),
)
SRA_LIBRARY_FIELD_BY_INDEX_COLUMN = {
    "sra_library_strategies": "library_strategy",
    "sra_platforms": "platform",
}
COLUMNS = [
    "accession",
    "taxon_biosample",
    "ani_species",
    "ani_taxid",
    "in_atb",
    "atb_species",
    "atb_hq",
    "taxid",
    "organism_value",
    *(column for _, column in SEQUENCE_ACCESSION_INTERMEDIATES),
    *SRA_LIBRARY_FIELD_BY_INDEX_COLUMN,
]


def load_taxonomy_branch(
    id_lists: dict[str, Path],
) -> tuple[pd.DataFrame, tuple[FileDigest, ...]]:
    """Load taxon-key TSVs, keeping the first match on overlap."""
    frames = []
    digests: list[FileDigest] = []
    for taxon_key, f in id_lists.items():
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


def load_sra_library_columns(
    path: Path, run_accessions: pd.Series
) -> tuple[dict[str, list[str]], FileDigest]:
    """Return each SRA library column, with one value per run in the order of run_accessions."""
    file_sha256 = sha256_file(path)
    log.info("SRA library table: %s | sha256: %s", path, file_sha256)
    library_by_run = {
        run: library
        for _, (run, *library) in iter_tsv_rows(
            path, ("sra_run_accession", *SRA_LIBRARY_FIELD_BY_INDEX_COLUMN.values())
        )
    }
    runs_by_row = [[] if cell == NA else cell.split(",") for cell in run_accessions]
    missing = [run for runs in runs_by_row for run in runs if run not in library_by_run]
    if missing:
        raise ValueError(
            f"{path}: {len(missing)} SRA runs are missing, such as {missing[0]}; "
            "the SRA library table and the SRA run accessions were built from different inputs"
        )
    columns = {
        column: [
            ",".join(library_by_run[run][position] for run in runs) or NA for runs in runs_by_row
        ]
        for position, column in enumerate(SRA_LIBRARY_FIELD_BY_INDEX_COLUMN)
    }
    return columns, FileDigest(name=path.name, sha256=file_sha256)


def _load_and_check_manifests(manifest_paths: dict[str, Path]) -> dict[str, ManifestRecord]:
    manifests = {}
    records: dict[str, ManifestRecord] = {}
    for key in INDEX_MANIFEST_KEYS:
        spec = SNAPSHOTS[key]
        manifest_path = manifest_paths[key]
        manifest_type = MultiFileSnapshotManifest if spec.is_multi_file else SnapshotManifest
        manifest = manifest_type.load(manifest_path)
        manifest_sha256 = sha256_file(manifest_path)
        log.info(
            "%s manifest: snapshot_id=%s | metadata_reference_date=%s | sha256=%s",
            spec.label,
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

    for key in BULK_REPORT_KEYS:
        if manifests[key].metadata_reference_date < biosample_reference_date:
            raise ValueError(
                f"{SNAPSHOTS[key].label} metadata reference date "
                f"{manifests[key].metadata_reference_date} predates BioSample "
                f"metadata reference date {biosample_reference_date}"
            )
    return records


def build(
    *,
    id_lists_dir: Path,
    scope_inputs: ScopeInputs,
    sequence_accessions_dir: Path,
    sra_libraries_path: Path,
    output_path: Path,
    manifest_paths: dict[str, Path],
    provenance_path: Path | None = None,
) -> None:
    """Write the index (gzipped if .gz); manifest_paths is keyed by INDEX_MANIFEST_KEYS."""
    log.info("run date: %s", date.today().isoformat())
    log.info("id_lists dir:  %s", id_lists_dir)
    summary_path = id_lists_dir / "summary.tsv"
    require_files(
        scope_inputs.taxa_yaml_path,
        scope_inputs.ani_path,
        scope_inputs.atb_path,
        scope_inputs.nodes_dmp,
        summary_path,
        *manifest_paths.values(),
        *(sequence_accessions_dir / filename for filename, _ in SEQUENCE_ACCESSION_INTERMEDIATES),
        sra_libraries_path,
    )
    taxon_registry = scope_inputs.taxon_registry
    taxa_yaml_sha256 = sha256_file(scope_inputs.taxa_yaml_path)
    log.info("taxa.yaml: %s | sha256: %s", scope_inputs.taxa_yaml_path, taxa_yaml_sha256)
    manifest_records = _load_and_check_manifests(manifest_paths)

    loaded = {
        column: load_biosample_linked_accession_column(sequence_accessions_dir, filename, column)
        for filename, column in SEQUENCE_ACCESSION_INTERMEDIATES
    }
    sequence_accessions_by_column = {column: series for column, (series, _) in loaded.items()}
    sequence_accession_digests = tuple(digest for _, digest in loaded.values())

    summary_sha256 = sha256_file(summary_path)
    log.info("id_lists summary: %s | sha256: %s", summary_path, summary_sha256)
    tax, id_list_digests = load_taxonomy_branch(find_id_lists(id_lists_dir, taxon_registry, log))
    tax_acc = set(tax["accession"])

    closure, taxonomy_sha256_by_path = build_closure(scope_inputs, log)
    accessions, ani_by_acc, atb_by_acc, genome_result_sha256_by_path = load_scope(
        tax_acc, scope_inputs=scope_inputs, closure=closure, log=log
    )
    scope = sorted(accessions)
    if not scope:
        raise ValueError("no BioSample has a registered BioSample taxon or genome result")

    org_by_acc = dict(zip(tax["accession"], tax["organism_value"], strict=True))
    bio_by_acc = dict(zip(tax["accession"], tax["taxon_biosample"], strict=True))
    taxid_by_acc = dict(zip(tax["accession"], tax["taxid"], strict=True))

    df = pd.DataFrame({"accession": scope})
    df["taxon_biosample"] = df["accession"].map(bio_by_acc).fillna(NA)
    df["ani_species"] = [
        NA if (species := ani_by_acc.get(acc)) is None else species.name for acc in scope
    ]
    df["ani_taxid"] = [
        NA if (species := ani_by_acc.get(acc)) is None else str(species.taxid) for acc in scope
    ]
    df["in_atb"] = ["true" if acc in atb_by_acc else "false" for acc in scope]
    df["atb_species"] = [
        NA if (entry := atb_by_acc.get(acc)) is None else entry.atb_species for acc in scope
    ]
    df["atb_hq"] = [NA if (entry := atb_by_acc.get(acc)) is None else entry.atb_hq for acc in scope]
    df["taxid"] = df["accession"].map(taxid_by_acc).fillna(NA).replace("", NA)
    df["organism_value"] = df["accession"].map(org_by_acc).fillna(NA)
    for column, accessions_by_biosample in sequence_accessions_by_column.items():
        df[column] = df["accession"].map(accessions_by_biosample).fillna(NA)
    sra_library_columns, sra_libraries_digest = load_sra_library_columns(
        sra_libraries_path, df["sra_run_accessions"]
    )
    df = df.assign(**sra_library_columns)[COLUMNS]

    atb_hq_counts = df["atb_hq"].value_counts()
    log.info(
        "ani_species != NA: %d | in_atb=true: %d | atb_species != NA: %d | atb_hq=true: %d | "
        "atb_hq=false: %d | atb_hq=NA: %d | taxon_biosample=NA: %d",
        int((df["ani_species"] != NA).sum()),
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
                atb_metadata=FileDigest(
                    name=scope_inputs.atb_path.name,
                    sha256=genome_result_sha256_by_path[scope_inputs.atb_path],
                ),
                ani_species_table=FileDigest(
                    name=scope_inputs.ani_path.name,
                    sha256=genome_result_sha256_by_path[scope_inputs.ani_path],
                ),
                taxonomy_dumps=tuple(
                    FileDigest(name=path.name, sha256=sha256)
                    for path, sha256 in taxonomy_sha256_by_path.items()
                ),
                id_lists_summary=FileDigest(name="id_lists/summary.tsv", sha256=summary_sha256),
                id_lists=id_list_digests,
                sequence_accessions=sequence_accession_digests,
                sra_libraries=sra_libraries_digest,
            ),
        )
        provenance.write(stage(provenance_path))
    log.info("wrote index -> %s (%d rows)", output_path, len(df))
    log.info("  sha256: %s", index_sha256)
    log.info("wrote provenance -> %s", provenance_path)
