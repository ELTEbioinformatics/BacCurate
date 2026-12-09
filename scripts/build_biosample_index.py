"""Assemble the BioSample index and its build log.

Builds the index from:
  - accessions in data/raw/id_lists/<taxon_key>.tsv (created by
    baccurate-prepare biosample). Supplies taxon_biosample and organism_value.
  - accessions in the ATB metadata. Supplies in_atb, atb_species, and atb_hq.
  - data/raw/sequence_accessions/ (from filter_sequence_accessions.py): run,
    assembly, and BioProject columns.
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import date
from pathlib import Path

import pandas as pd

from baccurate.adapters.compressed_io import open_deterministic_gzip_text
from baccurate.adapters.script_logging import script_logging
from baccurate.paths import (
    DEFAULT_ATB_MANIFEST_PATH,
    DEFAULT_ATB_METADATA,
    DEFAULT_BIOSAMPLE_MANIFEST_PATH,
    DEFAULT_GENBANK_ASSEMBLY_MANIFEST_PATH,
    DEFAULT_INDEX_TSV,
    DEFAULT_REFSEQ_ASSEMBLY_MANIFEST_PATH,
    DEFAULT_SRA_MANIFEST_PATH,
    ID_LISTS_DIR,
    SEQUENCE_ACCESSIONS_DIR,
)
from baccurate.preparation.atb import load_atb_index_data
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotManifest
from baccurate.taxon_registry.registry import load_taxon_registry
from baccurate.taxon_registry.species_label_matching import NA

log = logging.getLogger("build_biosample_index")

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
    """Return the taxon keys of the prepared id_lists, in summary order."""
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
) -> pd.DataFrame:
    """Load the prepared taxon-key TSVs. Resolve overlaps in summary order.

    The function skips missing files.
    """
    frames = []
    for taxon_key in taxon_keys:
        f = id_lists_dir / f"{taxon_key}.tsv"
        if not f.exists():
            continue
        d = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
        if d.empty:
            continue
        d = d.rename(columns={"organism": "organism_value"})
        d["taxon_biosample"] = taxon_key
        frames.append(d[["accession", "taxid", "taxon_biosample", "organism_value"]])

    if not frames:
        return pd.DataFrame(columns=["accession", "taxid", "taxon_biosample", "organism_value"])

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
    return tax


def load_biosample_linked_accession_column(
    directory: Path,
    filename: str,
    accession_column: str,
) -> pd.Series:
    path = directory / filename
    intermediate_table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    expected_columns = ["accession", accession_column]
    if list(intermediate_table.columns) != expected_columns:
        raise ValueError(f"{path}: expected ordered columns {expected_columns}")
    if intermediate_table[expected_columns].eq("").any(axis=None):
        raise ValueError(f"{path}: missing values are not allowed")
    if intermediate_table["accession"].duplicated().any():
        raise ValueError(f"{path}: duplicate BioSample accession")
    log.info("sequence_accessions intermediate: %s | sha256: %s", path, sha256_file(path))
    return intermediate_table.set_index("accession")[accession_column]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--id-lists-dir", type=Path, default=ID_LISTS_DIR, help="directory of per-taxon-key TSVs"
    )
    ap.add_argument(
        "--atb-path", type=Path, default=DEFAULT_ATB_METADATA, help="normalized ATB metadata table"
    )
    ap.add_argument("--output", type=Path, default=DEFAULT_INDEX_TSV, help="output index path")
    ap.add_argument(
        "--biosample-manifest-path",
        type=Path,
        default=DEFAULT_BIOSAMPLE_MANIFEST_PATH,
        help="BioSample snapshot manifest",
    )
    ap.add_argument(
        "--sra-manifest-path",
        type=Path,
        default=DEFAULT_SRA_MANIFEST_PATH,
        help="SRA snapshot manifest",
    )
    ap.add_argument(
        "--genbank-manifest-path",
        type=Path,
        default=DEFAULT_GENBANK_ASSEMBLY_MANIFEST_PATH,
        help="GenBank Assembly snapshot manifest",
    )
    ap.add_argument(
        "--refseq-manifest-path",
        type=Path,
        default=DEFAULT_REFSEQ_ASSEMBLY_MANIFEST_PATH,
        help="RefSeq Assembly snapshot manifest",
    )
    ap.add_argument(
        "--atb-manifest-path",
        type=Path,
        default=DEFAULT_ATB_MANIFEST_PATH,
        help="AllTheBacteria snapshot manifest",
    )
    args = ap.parse_args(argv)

    out_path: Path = args.output
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    with script_logging(log, out_dir / "build_biosample_index.log"):
        log.info("run date: %s", date.today().isoformat())
        log.info("id_lists dir:  %s", args.id_lists_dir)
        log.info("atb_metadata:  %s", args.atb_path)
        log.info("  sha256: %s", sha256_file(args.atb_path))

        manifests = {
            "BioSample": SnapshotManifest.load(args.biosample_manifest_path),
            "SRA": SnapshotManifest.load(args.sra_manifest_path),
            "GenBank Assembly": SnapshotManifest.load(args.genbank_manifest_path),
            "RefSeq Assembly": SnapshotManifest.load(args.refseq_manifest_path),
            "AllTheBacteria": SnapshotManifest.load(args.atb_manifest_path),
        }
        for label, manifest in manifests.items():
            log.info(
                "%s manifest: snapshot_id=%s | metadata_reference_date=%s",
                label,
                manifest.snapshot_id,
                manifest.metadata_reference_date,
            )
        biosample_reference_date = manifests["BioSample"].metadata_reference_date
        for label in ("SRA", "GenBank Assembly", "RefSeq Assembly"):
            if manifests[label].metadata_reference_date < biosample_reference_date:
                raise ValueError(
                    f"{label} metadata reference date "
                    f"{manifests[label].metadata_reference_date} predates BioSample "
                    f"metadata reference date {biosample_reference_date}"
                )

        sequence_accessions_by_column = {
            column: load_biosample_linked_accession_column(
                SEQUENCE_ACCESSIONS_DIR,
                filename,
                column,
            )
            for filename, column in SEQUENCE_ACCESSION_INTERMEDIATES
        }

        taxon_keys = load_prepared_taxon_keys(args.id_lists_dir / "summary.tsv")

        # taxonomy branch
        tax = load_taxonomy_branch(args.id_lists_dir, taxon_keys)
        tax_acc = set(tax["accession"])

        # ATB branch
        registered_atb_acc, atb_by_acc = load_atb_index_data(
            args.atb_path, load_taxon_registry(), tax_acc
        )
        log.info("ATB registered accessions: %d", len(registered_atb_acc))

        # union
        scope = sorted(tax_acc | registered_atb_acc)
        if not scope:
            log.error("No taxonomy id_lists and no registered ATB accessions found")
            return 1

        org_by_acc = dict(zip(tax["accession"], tax["organism_value"]))
        bio_by_acc = dict(zip(tax["accession"], tax["taxon_biosample"]))
        taxid_by_acc = dict(zip(tax["accession"], tax["taxid"]))

        df = pd.DataFrame({"accession": scope})
        df["taxon_biosample"] = df["accession"].map(bio_by_acc).fillna(NA)
        df["in_atb"] = ["true" if acc in atb_by_acc else "false" for acc in scope]
        df["atb_species"] = [
            NA if (entry := atb_by_acc.get(acc)) is None else entry.atb_species for acc in scope
        ]
        df["atb_hq"] = [
            NA if (entry := atb_by_acc.get(acc)) is None else entry.atb_hq for acc in scope
        ]
        df["taxid"] = (
            df["accession"].map(taxid_by_acc).fillna(NA).replace("", NA)
        )  # NA for ATB-only records
        df["organism_value"] = df["accession"].map(org_by_acc).fillna(NA)
        for column, accessions_by_biosample in sequence_accessions_by_column.items():
            df[column] = df["accession"].map(accessions_by_biosample).fillna(NA)
        df = df[COLUMNS]

        # sanity counts
        in_atb_acc = set(atb_by_acc)
        only_tax = len(tax_acc - in_atb_acc)
        only_atb = len(in_atb_acc - tax_acc)
        both = len(tax_acc & in_atb_acc)
        log.info(
            "index rows: %d | taxonomy-only: %d | atb-only: %d | both: %d",
            len(df),
            only_tax,
            only_atb,
            both,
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

        if out_path.exists():
            suffixes = "".join(out_path.suffixes)
            stem = out_path.name.removesuffix(suffixes)
            backup = out_dir / f"{stem}_old{suffixes}"
            os.replace(out_path, backup)
            log.info("renamed previous index -> %s", backup)
        if out_path.suffix == ".gz":
            with open_deterministic_gzip_text(out_path) as text_stream:
                df.to_csv(text_stream, sep="\t", index=False, lineterminator="\n")
        else:
            df.to_csv(out_path, sep="\t", index=False, lineterminator="\n")
        log.info("wrote index -> %s (%d rows)", out_path, len(df))
        log.info("  sha256: %s", sha256_file(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
