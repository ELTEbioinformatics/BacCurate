"""Publish a run directory.

Usage:
    uv run python scripts/publish_dataset.py output/<run_dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

from baccurate.run.publish import publish


def main() -> None:
    publish(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
