from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "filter_sequence_accessions.py"


@pytest.fixture(scope="module")
def filter_sequence_accessions() -> ModuleType:
    spec = importlib.util.spec_from_file_location("filter_sequence_accessions", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Needed so dataclasses in the script can resolve annotations.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_report(path: Path, rows: list[list[str]]) -> Path:
    path.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_sra_filter_keeps_rows_after_a_field_opening_with_a_quote(
    filter_sequence_accessions: ModuleType,
    tmp_path: Path,
) -> None:
    columns = ["Accession", "Type", "Status", "Visibility", "Loaded", "BioSample", "ReplacedBy"]
    assert set(columns) == filter_sequence_accessions.SRA_REQUIRED_COLUMNS
    live_run = ["RUN", "live", "public", "1"]
    snapshot_path = _write_report(
        tmp_path / "SRA_Accessions.tab",
        [
            [columns[0], "Center", *columns[1:]],
            ["ERR000001", '"Laboratory of Molecular Medicine', *live_run, "SAMEA1", "-"],
            ["ERR000002", "Center B", *live_run, "SAMEA2", "-"],
        ],
    )

    sequence_accessions_by_biosample, _, accepted_rows, _ = filter_sequence_accessions._filter_sra(
        snapshot_path, {"SAMEA1", "SAMEA2"}
    )

    assert accepted_rows == 2
    assert sequence_accessions_by_biosample == {
        "SAMEA1": {"ERR000001"},
        "SAMEA2": {"ERR000002"},
    }


def test_assembly_filter_keeps_rows_after_a_field_opening_with_a_quote(
    filter_sequence_accessions: ModuleType,
    tmp_path: Path,
) -> None:
    columns = ["assembly_accession", "version_status", "biosample"]
    assert set(columns) == filter_sequence_accessions.ASSEMBLY_REQUIRED_COLUMNS
    snapshot_path = _write_report(
        tmp_path / "assembly_summary_genbank.txt",
        [
            ["# comment line"],
            ["#" + columns[0], "submitter", *columns[1:]],
            ["GCA_000000001.1", '"Laboratory of Molecular Medicine', "latest", "SAMEA1"],
            ["GCA_000000002.1", "Submitter B", "latest", "SAMEA2"],
        ],
    )

    sequence_accessions_by_biosample, _, accepted_rows, _ = (
        filter_sequence_accessions._filter_assembly(snapshot_path, {"SAMEA1", "SAMEA2"})
    )

    assert accepted_rows == 2
    assert sequence_accessions_by_biosample == {
        "SAMEA1": {"GCA_000000001.1"},
        "SAMEA2": {"GCA_000000002.1"},
    }
