"""CLI for baccurate-prepare."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from baccurate.paths import (
    DEFAULT_ATB_MANIFEST_PATH,
    DEFAULT_ATB_METADATA,
    DEFAULT_ATB_SNAPSHOT_PATH,
    DEFAULT_BIOSAMPLE_DUMP_PATH,
    DEFAULT_BIOSAMPLE_MANIFEST_PATH,
    DEFAULT_BIOSAMPLE_SNAPSHOT_PATH,
    DEFAULT_MERGED_DMP,
    DEFAULT_NODES_DMP,
    ID_LISTS_DIR,
)
from baccurate.preparation import atb, biosample


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="baccurate-prepare",
        description="Prepare the snapshots in data/raw for a BacCurate run.",
    )
    steps = parser.add_subparsers(dest="step", required=True)
    atb_parser = steps.add_parser(
        "atb",
        help="build the ATB metadata table and its snapshot manifest",
        description=(
            "Normalize the AllTheBacteria species calls into the ATB metadata table and write "
            "its snapshot manifest."
        ),
    )
    atb_parser.add_argument(
        "--input", type=Path, default=DEFAULT_ATB_SNAPSHOT_PATH, help="species_calls.tsv.gz"
    )
    atb_parser.add_argument(
        "--output", type=Path, default=DEFAULT_ATB_METADATA, help="output gzipped table (.tsv.gz)"
    )
    atb_parser.add_argument(
        "--manifest-path", type=Path, default=DEFAULT_ATB_MANIFEST_PATH, help="snapshot manifest"
    )
    atb_parser.add_argument(
        "--retrieved-on",
        type=date.fromisoformat,
        help="YYYY-MM-DD; defaults to the UTC date of the input's modification time",
    )
    atb_parser.add_argument("--snapshot-id", default=atb.DEFAULT_SNAPSHOT_ID)
    atb_parser.add_argument("--url", default=atb.DEFAULT_URL)

    biosample_parser = steps.add_parser(
        "biosample",
        help="split the BioSample dump into ID lists and a filtered subset",
        description=(
            "Write one ID list per taxon key from the NCBI BioSample dump, plus the subset XML of "
            "records in a registered taxon or the ATB scope and its snapshot manifest."
        ),
    )
    biosample_parser.add_argument(
        "dump",
        nargs="?",
        type=Path,
        default=DEFAULT_BIOSAMPLE_DUMP_PATH,
        help="BioSample dump (.xml or .xml.gz)",
    )
    biosample_parser.add_argument(
        "--atb", type=Path, default=DEFAULT_ATB_METADATA, help="ATB metadata table"
    )
    biosample_parser.add_argument("--nodes-dmp", type=Path, default=DEFAULT_NODES_DMP)
    biosample_parser.add_argument("--merged-dmp", type=Path, default=DEFAULT_MERGED_DMP)
    biosample_parser.add_argument("--id-lists-dir", type=Path, default=ID_LISTS_DIR)
    biosample_parser.add_argument(
        "--subset",
        type=Path,
        default=DEFAULT_BIOSAMPLE_SNAPSHOT_PATH,
        help="filtered subset XML (.xml.gz)",
    )
    biosample_parser.add_argument(
        "--no-subset",
        action="store_true",
        help="write only the ID lists, not the subset XML or its manifest",
    )
    biosample_parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_BIOSAMPLE_MANIFEST_PATH,
        help="snapshot manifest",
    )
    biosample_parser.add_argument(
        "--retrieved-on",
        type=date.fromisoformat,
        help="YYYY-MM-DD; defaults to the UTC date of the dump's modification time",
    )
    args = parser.parse_args(argv)

    if args.step == "biosample":
        return biosample.prepare(
            dump_path=args.dump,
            atb_path=args.atb,
            nodes_dmp=args.nodes_dmp,
            merged_dmp=args.merged_dmp,
            id_lists_dir=args.id_lists_dir,
            subset_path=None if args.no_subset else args.subset,
            manifest_path=args.manifest_path,
            retrieved_on=args.retrieved_on,
        )
    return atb.prepare(
        input_path=args.input,
        output_path=args.output,
        manifest_path=args.manifest_path,
        retrieved_on=args.retrieved_on,
        snapshot_id=args.snapshot_id,
        url=args.url,
    )
