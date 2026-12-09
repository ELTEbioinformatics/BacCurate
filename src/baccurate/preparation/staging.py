"""Write output files beside their paths and replace the paths only after every file is written."""

import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def staged_outputs() -> Iterator[Callable[[Path], Path]]:
    """
    Yield stage(path) for sibling temp files; replace targets on clean exit, clean up temps
    otherwise.
    """
    staged: list[tuple[Path, Path]] = []

    def stage(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
        staged.append((temporary_path, path))
        return temporary_path

    try:
        yield stage
        for temporary_path, path in staged:
            os.replace(temporary_path, path)
    finally:
        for temporary_path, _ in staged:
            temporary_path.unlink(missing_ok=True)
