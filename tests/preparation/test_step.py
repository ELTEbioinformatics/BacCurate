from __future__ import annotations

import logging
import os
import zlib
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from lxml import etree

from baccurate.preparation.inputs import latest_mtime_date
from baccurate.preparation.step import run_step


def test_latest_mtime_date_returns_latest_utc_date(tmp_path: Path) -> None:
    earlier = tmp_path / "earlier.txt"
    later = tmp_path / "later.txt"
    earlier.write_text("a", encoding="utf-8")
    later.write_text("b", encoding="utf-8")
    for path, modified in (
        (earlier, datetime(2026, 7, 8, 23, 30, tzinfo=UTC)),
        (later, datetime(2026, 7, 9, 0, 15, tzinfo=UTC)),
    ):
        os.utime(path, (modified.timestamp(), modified.timestamp()))

    assert latest_mtime_date(earlier, later) == date(2026, 7, 9)


def test_latest_mtime_date_rejects_empty_paths() -> None:
    with pytest.raises(ValueError, match="at least one path"):
        latest_mtime_date()


def test_run_step_creates_log_and_returns_zero(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "prepare_example.log"
    step_log = logging.getLogger("baccurate.preparation.example")

    exit_code = run_step(log_path, lambda: step_log.info("step completed"))

    assert exit_code == 0
    assert "step completed" in log_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "error",
    [
        OSError("disk error"),
        ValueError("bad value"),
        EOFError("truncated stream"),
        zlib.error("corrupt deflate"),
        etree.XMLSyntaxError("broken xml", 1, 1, 1),
    ],
)
def test_run_step_logs_handled_errors_and_returns_one(tmp_path: Path, error: Exception) -> None:
    log_path = tmp_path / "prepare_example.log"

    def fail() -> None:
        raise error

    assert run_step(log_path, fail) == 1
    assert str(error) in log_path.read_text(encoding="utf-8")


def test_run_step_propagates_unexpected_errors(tmp_path: Path) -> None:
    log_path = tmp_path / "prepare_example.log"

    def fail() -> None:
        raise RuntimeError("unexpected bug")

    with pytest.raises(RuntimeError, match="unexpected bug"):
        run_step(log_path, fail)
