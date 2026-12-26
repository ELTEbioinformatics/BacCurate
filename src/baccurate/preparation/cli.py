"""CLI for baccurate-prepare."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

from baccurate import snapshots
from baccurate.preparation import download, orchestrator, sequence_accessions
from baccurate.snapshots import PreparationPaths


def _build_paths_parser(defaults: PreparationPaths) -> argparse.ArgumentParser:
    paths_parser = argparse.ArgumentParser(add_help=False)
    paths_parser.add_argument(
        "--raw-dir",
        type=Path,
        default=defaults.raw_dir,
        help="directory for snapshots and preparation outputs (default: %(default)s)",
    )
    paths_parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=defaults.manifests_dir,
        help="directory for snapshot manifests (default: %(default)s)",
    )
    paths_parser.add_argument(
        "--taxonomy-dir",
        type=Path,
        default=defaults.taxonomy_dir,
        help="directory for NCBI Taxonomy .dmp files (default: %(default)s)",
    )
    paths_parser.add_argument(
        "--taxa-yaml",
        type=Path,
        default=defaults.taxa_yaml,
        help="taxon registry YAML (default: %(default)s)",
    )
    return paths_parser


def main(argv: Sequence[str] | None = None) -> int:
    defaults = snapshots.DEFAULT_PREPARATION_PATHS
    paths_parser = _build_paths_parser(defaults)

    parser = argparse.ArgumentParser(
        prog="baccurate-prepare",
        description="Prepare the snapshots and manifests for a BacCurate run.",
    )
    steps = parser.add_subparsers(dest="step", required=True)

    download_parser = steps.add_parser(
        "download",
        parents=[paths_parser],
        help="download upstream snapshots",
        description=(
            "Download the upstream NCBI and AllTheBacteria snapshots (default: data/raw/ and "
            "data/reference/taxonomy/). Existing files are skipped unless --force is passed."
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
        parents=[paths_parser],
        help="run the preparation steps in dependency order",
        description=(
            f"Run the preparation steps ({', '.join(orchestrator.STEPS)}) in dependency order."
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

    for spec in orchestrator.STEP_SPECS:
        step_parser = steps.add_parser(
            spec.name,
            parents=[paths_parser],
            help=spec.help,
            description=spec.description,
        )
        if spec.accepts_no_subset:
            step_parser.add_argument(
                "--no-subset",
                action="store_true",
                help="skip the subset XML and its manifest",
            )
        if spec.accepts_reports:
            step_parser.add_argument(
                "--reports",
                nargs="+",
                choices=sequence_accessions.BULK_REPORTS,
                default=list(sequence_accessions.BULK_REPORTS),
                help="bulk reports to refresh (default: all)",
            )
        if spec.retrieved_on_help is not None:
            step_parser.add_argument(
                "--retrieved-on",
                type=date.fromisoformat,
                help=spec.retrieved_on_help,
            )

    args = parser.parse_args(argv)
    paths = replace(
        defaults,
        raw_dir=args.raw_dir,
        manifests_dir=args.manifests_dir,
        taxonomy_dir=args.taxonomy_dir,
        taxa_yaml=args.taxa_yaml,
    )

    if args.step == "download":
        return download.prepare(
            snapshot_names=args.snapshots or None,
            paths=paths,
            force=args.force,
        )
    if args.step == "all":
        try:
            orchestrator.resolve_steps(args.from_step, args.to_step)
        except ValueError as error:
            all_parser.error(str(error))
        return orchestrator.prepare_all(
            paths=paths,
            from_step=args.from_step,
            to_step=args.to_step,
            no_subset=args.no_subset,
        )
    return orchestrator.prepare_step(
        args.step,
        paths=paths,
        no_subset=getattr(args, "no_subset", False),
        retrieved_on=getattr(args, "retrieved_on", None),
        reports=getattr(args, "reports", None),
    )
