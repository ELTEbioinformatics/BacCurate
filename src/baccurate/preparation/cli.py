"""CLI for baccurate-prepare."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from baccurate import snapshots
from baccurate.preparation import (
    ani,
    atb,
    biosample,
    biosample_index,
    download,
    orchestrator,
    sequence_accessions,
)
from baccurate.preparation.record_snapshot import record_snapshot
from baccurate.preparation.scope import ScopeInputs
from baccurate.preparation.step import run_step
from baccurate.snapshots import SNAPSHOTS


def main(argv: Sequence[str] | None = None) -> int:
    defaults = snapshots.DEFAULT_PREPARATION_PATHS
    nodes_dmp, names_dmp, merged_dmp = defaults.snapshot_paths("taxonomy")
    ani_report, ani_thresholds = defaults.snapshot_paths("ani")
    bulk_report_snapshots = defaults.bulk_report_snapshots()
    bulk_report_manifests = defaults.bulk_report_manifests()
    index_manifests = defaults.index_manifests()

    parser = argparse.ArgumentParser(
        prog="baccurate-prepare",
        description="Prepare the snapshots in data/raw for a BacCurate run.",
    )
    steps = parser.add_subparsers(dest="step", required=True)
    download_parser = steps.add_parser(
        "download",
        help="download upstream snapshots to their default paths",
        description=(
            "Fetch the upstream NCBI and AllTheBacteria snapshots into data/raw/ and "
            "data/reference/taxonomy/. Existing files are skipped unless --force is passed."
        ),
    )
    download_parser.add_argument(
        "snapshots",
        nargs="*",
        choices=download.SNAPSHOT_NAMES,
        metavar="SNAPSHOT",
        help=f"snapshots to download: {', '.join(download.SNAPSHOT_NAMES)} (default: all)",
    )
    download_parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite snapshots that already exist",
    )
    all_parser = steps.add_parser(
        "all",
        help="run the preparation steps in dependency order",
        description=(
            f"Run the preparation steps ({', '.join(orchestrator.STEPS)}) in dependency order "
            "using the default repository paths."
        ),
    )
    all_parser.add_argument(
        "--from",
        dest="from_step",
        choices=orchestrator.STEPS,
        default=orchestrator.STEPS[0],
        help="first step to run (default: %(default)s)",
    )
    all_parser.add_argument(
        "--to",
        dest="to_step",
        choices=orchestrator.STEPS,
        default=orchestrator.STEPS[-1],
        help="last step to run (default: %(default)s)",
    )
    all_parser.add_argument(
        "--no-subset",
        action="store_true",
        help="forward --no-subset to the biosample step when it is in range",
    )
    taxonomy_parser = steps.add_parser(
        "taxonomy",
        help="record the NCBI Taxonomy dump files in a snapshot manifest",
        description=(
            "Hash nodes.dmp, names.dmp, and merged.dmp from the NCBI Taxonomy dump and write "
            "their multi-file snapshot manifest."
        ),
    )
    taxonomy_parser.add_argument("--nodes-dmp", type=Path, default=nodes_dmp)
    taxonomy_parser.add_argument("--names-dmp", type=Path, default=names_dmp)
    taxonomy_parser.add_argument("--merged-dmp", type=Path, default=merged_dmp)
    taxonomy_parser.add_argument(
        "--manifest-path",
        type=Path,
        default=defaults.manifest_path("taxonomy"),
        help="snapshot manifest",
    )
    taxonomy_parser.add_argument(
        "--log-dir",
        type=Path,
        default=defaults.log_dir or defaults.index_output.parent,
        help="directory for prepare_taxonomy.log",
    )
    taxonomy_parser.add_argument(
        "--retrieved-on",
        type=date.fromisoformat,
        help="YYYY-MM-DD; defaults to the latest UTC modification date across the .dmp files",
    )
    taxonomy_parser.add_argument("--url", default=SNAPSHOTS["taxonomy"].url)
    atb_parser = steps.add_parser(
        "atb",
        help="build the ATB metadata table and its snapshot manifest",
        description=(
            "Normalize the AllTheBacteria species calls into the ATB metadata table and write "
            "its snapshot manifest."
        ),
    )
    atb_parser.add_argument(
        "--input",
        type=Path,
        default=defaults.snapshot_path("atb"),
        help="species_calls.tsv.gz",
    )
    atb_parser.add_argument(
        "--output", type=Path, default=defaults.atb_metadata, help="output gzipped table (.tsv.gz)"
    )
    atb_parser.add_argument(
        "--manifest-path",
        type=Path,
        default=defaults.manifest_path("atb"),
        help="snapshot manifest",
    )
    atb_parser.add_argument(
        "--retrieved-on",
        type=date.fromisoformat,
        help="YYYY-MM-DD; defaults to the UTC date of the input's modification time",
    )
    atb_parser.add_argument("--snapshot-id", default=atb.DEFAULT_SNAPSHOT_ID)
    atb_parser.add_argument("--url", default=SNAPSHOTS["atb"].url)
    ani_parser = steps.add_parser(
        "ani",
        help="build the ANI species table and its snapshot manifest",
        description=(
            "Build the accepted ANI species table from NCBI's ANI report and GenBank assembly "
            "summary, and write the ANI snapshot manifest."
        ),
    )
    ani_parser.add_argument(
        "--report", type=Path, default=ani_report, help="ANI_report_prokaryotes.txt"
    )
    ani_parser.add_argument(
        "--thresholds",
        type=Path,
        default=ani_thresholds,
        help="prokaryote_ANI_species_specific_threshold.txt",
    )
    ani_parser.add_argument(
        "--assembly-summary",
        type=Path,
        default=defaults.snapshot_path("genbank"),
        help="assembly_summary_genbank.txt",
    )
    ani_parser.add_argument(
        "--output",
        type=Path,
        default=defaults.ani_species_table,
        help="output gzipped table (.tsv.gz)",
    )
    ani_parser.add_argument(
        "--manifest-path",
        type=Path,
        default=defaults.manifest_path("ani"),
        help="snapshot manifest",
    )
    ani_parser.add_argument(
        "--retrieved-on",
        type=date.fromisoformat,
        help="YYYY-MM-DD; defaults to the latest UTC modification date of the ANI files",
    )

    biosample_parser = steps.add_parser(
        "biosample",
        help="split the BioSample dump into ID lists and a filtered subset",
        description=(
            "Write per-taxon-key ID lists and a filtered subset XML from the BioSample dump, plus "
            "their snapshot manifests. The subset keeps records with a registered BioSample taxon, "
            "ANI species, or ATB species call."
        ),
    )
    biosample_parser.add_argument(
        "dump",
        nargs="?",
        type=Path,
        default=defaults.snapshot_path("biosample_dump"),
        help="BioSample dump (.xml or .xml.gz)",
    )
    biosample_parser.add_argument(
        "--ani", type=Path, default=defaults.ani_species_table, help="ANI species table"
    )
    biosample_parser.add_argument(
        "--atb", type=Path, default=defaults.atb_metadata, help="ATB metadata table"
    )
    biosample_parser.add_argument("--nodes-dmp", type=Path, default=nodes_dmp)
    biosample_parser.add_argument("--merged-dmp", type=Path, default=merged_dmp)
    biosample_parser.add_argument("--id-lists-dir", type=Path, default=defaults.id_lists_dir)
    biosample_parser.add_argument(
        "--subset",
        type=Path,
        default=defaults.snapshot_path("biosample"),
        help="filtered subset XML (.xml.gz)",
    )
    biosample_parser.add_argument(
        "--no-subset",
        action="store_true",
        help="skip the subset XML and its manifest",
    )
    biosample_parser.add_argument(
        "--manifest-path",
        type=Path,
        default=defaults.manifest_path("biosample"),
        help="subset snapshot manifest",
    )
    biosample_parser.add_argument(
        "--dump-manifest-path",
        type=Path,
        default=defaults.manifest_path("biosample_dump"),
        help="dump snapshot manifest",
    )
    biosample_parser.add_argument(
        "--retrieved-on",
        type=date.fromisoformat,
        help="YYYY-MM-DD; defaults to the UTC date of the dump's modification time",
    )
    bioproject_parser = steps.add_parser(
        "bioproject",
        help="record the NCBI BioProject XML snapshot in a snapshot manifest",
        description="Hash the NCBI BioProject XML snapshot and write its snapshot manifest.",
    )
    bioproject_parser.add_argument(
        "--input",
        type=Path,
        default=defaults.snapshot_path("bioproject"),
        help="bioproject.xml.gz",
    )
    bioproject_parser.add_argument(
        "--manifest-path",
        type=Path,
        default=defaults.manifest_path("bioproject"),
        help="snapshot manifest",
    )
    bioproject_parser.add_argument(
        "--log-dir",
        type=Path,
        default=defaults.log_dir,
        help="directory for prepare_bioproject.log (default: beside --input)",
    )
    bioproject_parser.add_argument(
        "--retrieved-on",
        type=date.fromisoformat,
        help="YYYY-MM-DD; defaults to the UTC date of the input's modification time",
    )
    bioproject_parser.add_argument("--url", default=SNAPSHOTS["bioproject"].url)
    accessions_parser = steps.add_parser(
        "accessions",
        help="filter the SRA, GenBank, and RefSeq bulk reports to the BioSample accessions",
        description=(
            "Write sequence-accession and BioProject intermediates and a snapshot manifest for "
            "each selected bulk report, keeping BioSamples in an ID list or with a registered ANI "
            "species or ATB species call."
        ),
    )
    accessions_parser.add_argument(
        "--reports",
        nargs="+",
        choices=sequence_accessions.BULK_REPORTS,
        default=list(sequence_accessions.BULK_REPORTS),
        help="bulk reports to refresh (default: all)",
    )
    for key, snapshot_path in bulk_report_snapshots.items():
        accessions_parser.add_argument(
            f"--{key}-snapshot", type=Path, default=snapshot_path, help=f"{key} bulk report"
        )
        accessions_parser.add_argument(
            f"--{key}-manifest-path",
            type=Path,
            default=bulk_report_manifests[key],
            help=f"{key} snapshot manifest",
        )
    accessions_parser.add_argument(
        "--id-lists-dir", type=Path, default=defaults.id_lists_dir, help="per-taxon-key ID lists"
    )
    accessions_parser.add_argument(
        "--ani", type=Path, default=defaults.ani_species_table, help="ANI species table"
    )
    accessions_parser.add_argument(
        "--atb", type=Path, default=defaults.atb_metadata, help="ATB metadata table"
    )
    accessions_parser.add_argument("--nodes-dmp", type=Path, default=nodes_dmp)
    accessions_parser.add_argument("--merged-dmp", type=Path, default=merged_dmp)
    accessions_parser.add_argument(
        "--output-dir",
        type=Path,
        default=defaults.sequence_accessions_dir,
        help="directory for the sequence-accession intermediates",
    )
    index_parser = steps.add_parser(
        "index",
        help="assemble the BioSample index",
        description=(
            "Join ID lists, ANI species, ATB species calls, and sequence-accession intermediates "
            "into one row per BioSample."
        ),
    )
    index_parser.add_argument(
        "--id-lists-dir", type=Path, default=defaults.id_lists_dir, help="per-taxon-key ID lists"
    )
    index_parser.add_argument(
        "--ani", type=Path, default=defaults.ani_species_table, help="ANI species table"
    )
    index_parser.add_argument(
        "--atb", type=Path, default=defaults.atb_metadata, help="ATB metadata table"
    )
    index_parser.add_argument("--nodes-dmp", type=Path, default=nodes_dmp)
    index_parser.add_argument("--merged-dmp", type=Path, default=merged_dmp)
    index_parser.add_argument(
        "--sequence-accessions-dir",
        type=Path,
        default=defaults.sequence_accessions_dir,
        help="directory of the sequence-accession intermediates",
    )
    index_parser.add_argument(
        "--output", type=Path, default=defaults.index_output, help="output index path"
    )
    index_parser.add_argument(
        "--taxa-yaml", type=Path, default=defaults.taxa_yaml, help="taxon registry YAML"
    )
    index_parser.add_argument(
        "--provenance-path",
        type=Path,
        default=defaults.index_provenance,
        help="index provenance YAML (default: beside --output)",
    )
    for key, manifest_path in index_manifests.items():
        index_parser.add_argument(
            f"--{key.replace('_', '-')}-manifest-path",
            type=Path,
            default=manifest_path,
            help=f"{SNAPSHOTS[key].label} snapshot manifest",
        )
    args = parser.parse_args(argv)

    if args.step == "download":
        return download.prepare(
            snapshot_names=args.snapshots or None,
            paths=defaults,
            force=args.force,
        )
    if args.step == "all":
        try:
            orchestrator.resolve_steps(args.from_step, args.to_step)
        except ValueError as error:
            all_parser.error(str(error))
        return orchestrator.prepare_all(
            from_step=args.from_step,
            to_step=args.to_step,
            no_subset=args.no_subset,
        )
    if args.step == "taxonomy":
        return run_step(
            args.log_dir / "prepare_taxonomy.log",
            lambda: record_snapshot(
                paths=(args.nodes_dmp, args.names_dmp, args.merged_dmp),
                manifest_path=args.manifest_path,
                spec=SNAPSHOTS["taxonomy"],
                url=args.url,
                retrieved_on=args.retrieved_on,
            ),
        )
    if args.step == "index":
        return run_step(
            args.output.parent / "prepare_index.log",
            lambda: biosample_index.build(
                id_lists_dir=args.id_lists_dir,
                scope_inputs=ScopeInputs(
                    ani_path=args.ani,
                    atb_path=args.atb,
                    nodes_dmp=args.nodes_dmp,
                    merged_dmp=args.merged_dmp,
                    taxa_yaml_path=args.taxa_yaml,
                ),
                sequence_accessions_dir=args.sequence_accessions_dir,
                output_path=args.output,
                manifest_paths={
                    key: getattr(args, f"{key}_manifest_path") for key in index_manifests
                },
                provenance_path=args.provenance_path,
            ),
        )
    if args.step == "accessions":
        return run_step(
            args.output_dir.parent / "prepare_accessions.log",
            lambda: sequence_accessions.build(
                snapshot_paths={key: getattr(args, f"{key}_snapshot") for key in args.reports},
                manifest_paths={key: getattr(args, f"{key}_manifest_path") for key in args.reports},
                id_lists_dir=args.id_lists_dir,
                scope_inputs=ScopeInputs(
                    ani_path=args.ani,
                    atb_path=args.atb,
                    nodes_dmp=args.nodes_dmp,
                    merged_dmp=args.merged_dmp,
                ),
                output_dir=args.output_dir,
            ),
        )
    if args.step == "bioproject":
        log_dir = args.log_dir or args.input.parent
        return run_step(
            log_dir / "prepare_bioproject.log",
            lambda: record_snapshot(
                paths=(args.input,),
                manifest_path=args.manifest_path,
                spec=SNAPSHOTS["bioproject"],
                url=args.url,
                retrieved_on=args.retrieved_on,
            ),
        )
    if args.step == "ani":
        return run_step(
            args.output.parent / "prepare_ani.log",
            lambda: ani.build(
                report_path=args.report,
                thresholds_path=args.thresholds,
                assembly_summary_path=args.assembly_summary,
                output_path=args.output,
                manifest_path=args.manifest_path,
                retrieved_on=args.retrieved_on,
            ),
        )
    if args.step == "biosample":
        return run_step(
            args.id_lists_dir.parent / "prepare_biosample.log",
            lambda: biosample.build(
                dump_path=args.dump,
                scope_inputs=ScopeInputs(
                    ani_path=args.ani,
                    atb_path=args.atb,
                    nodes_dmp=args.nodes_dmp,
                    merged_dmp=args.merged_dmp,
                ),
                id_lists_dir=args.id_lists_dir,
                subset_path=None if args.no_subset else args.subset,
                manifest_path=args.manifest_path,
                dump_manifest_path=args.dump_manifest_path,
                retrieved_on=args.retrieved_on,
            ),
        )
    return run_step(
        args.output.parent / "prepare_atb.log",
        lambda: atb.build(
            input_path=args.input,
            output_path=args.output,
            manifest_path=args.manifest_path,
            retrieved_on=args.retrieved_on,
            snapshot_id=args.snapshot_id,
            url=args.url,
        ),
    )
