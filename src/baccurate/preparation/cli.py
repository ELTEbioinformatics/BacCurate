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
)
from baccurate.preparation import atb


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
    args = parser.parse_args(argv)

    return atb.prepare(
        input_path=args.input,
        output_path=args.output,
        manifest_path=args.manifest_path,
        retrieved_on=args.retrieved_on,
        snapshot_id=args.snapshot_id,
        url=args.url,
    )
