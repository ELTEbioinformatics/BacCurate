import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def script_logging(logger: logging.Logger, log_path: Path, *, mode: str = "a") -> Iterator[None]:
    """Send INFO records of logger to log_path, opened with mode, and to stdout."""
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handlers = (
        logging.FileHandler(log_path, mode=mode, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    )
    previous_level = logger.level
    previous_propagate = logger.propagate
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
