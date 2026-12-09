"""Contract tests for single-step file and console logging."""

import logging
from pathlib import Path

import pytest

from baccurate.adapters.script_logging import script_logging


def test_script_logging_appends_by_default_and_overwrites_with_w(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    logger = logging.getLogger(f"{__name__}.modes")
    log_path = tmp_path / "step.log"

    with script_logging(logger, log_path):
        logger.info("first")
    with script_logging(logger, log_path):
        logger.info("second")

    text = log_path.read_text(encoding="utf-8")
    stdout = capsys.readouterr().out
    assert "first" in text and "second" in text
    assert "first" in stdout and "second" in stdout

    with script_logging(logger, log_path, mode="w"):
        logger.info("third")

    overwritten = log_path.read_text(encoding="utf-8")
    assert "third" in overwritten
    assert "first" not in overwritten
    assert "second" not in overwritten


def test_script_logging_restores_logger_state_on_error(tmp_path: Path) -> None:
    logger = logging.getLogger(f"{__name__}.restore")
    logger.setLevel(logging.WARNING)

    with pytest.raises(RuntimeError, match="boom"), script_logging(logger, tmp_path / "step.log"):
        assert logger.level == logging.INFO
        assert logger.propagate is False
        raise RuntimeError("boom")

    assert logger.handlers == []
    assert logger.level == logging.WARNING
    assert logger.propagate is True
