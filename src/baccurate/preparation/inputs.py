"""Helpers for preparation input files."""

from datetime import UTC, date, datetime
from pathlib import Path


def require_files(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing prerequisites: {', '.join(missing)}")


def latest_mtime_date(*paths: Path) -> date:
    """Return the latest UTC modification date across paths."""
    if not paths:
        raise ValueError("at least one path is required")
    return max(datetime.fromtimestamp(path.stat().st_mtime, UTC).date() for path in paths)
