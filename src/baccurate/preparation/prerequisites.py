"""Check that the input files of a preparation step exist."""

from pathlib import Path


def require_files(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing prerequisites: {', '.join(missing)}")
