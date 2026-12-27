"""Run a preparation step with file logging and standard error handling."""

from __future__ import annotations

import logging
import tarfile
import zlib
from collections.abc import Callable
from pathlib import Path

from lxml import etree

from baccurate.adapters.script_logging import script_logging

log = logging.getLogger(__name__)

_HANDLED_ERRORS = (
    OSError,
    ValueError,
    EOFError,
    zlib.error,
    tarfile.TarError,
    etree.XMLSyntaxError,
)


def run_step(log_path: Path, run: Callable[[], None]) -> int:
    """Run a preparation step with file logging and return the exit status."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with script_logging(logging.getLogger("baccurate.preparation"), log_path):
        try:
            run()
        except _HANDLED_ERRORS as error:
            log.error("step failed: %s", error)
            return 1
    return 0
