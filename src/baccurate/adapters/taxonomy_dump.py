"""Read taxid pairs from NCBI Taxonomy .dmp files."""

import logging
from pathlib import Path


def read_taxid_pairs(path: Path) -> list[tuple[int, int]]:
    """Parse the first two pipe-separated integer columns of each row, skipping malformed lines."""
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


def read_merged_dmp(path: Path, log: logging.Logger) -> dict[int, int]:
    """Map retired taxids to their replacements, or warn and return {} if the file is missing."""
    if not path.exists():
        log.warning("merged.dmp not found at %s. Retired taxids won't resolve", path)
        return {}
    return dict(read_taxid_pairs(path))
