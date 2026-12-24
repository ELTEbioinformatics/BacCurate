from __future__ import annotations

import gzip
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from baccurate.preparation import ani
from baccurate.preparation.cli import main
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import MultiFileSnapshotManifest


def _commented(columns: tuple[str, ...]) -> list[str]:
    return [f"#{columns[0]}", *columns[1:]]


_REPORT_ROWS = [
    [*_commented(ani.REPORT_COLUMNS), "best-match-type-scoverage", "taxonomy-check-status"],
    ["GCA_9.1", "na", "1", "Listed species", "97.50", "90", "species-match", "90", "OK"],
    ["GCA_2.1", "na", "1", "Listed species", "97.49", "90", "species-match", "90", "OK"],
    ["GCA_3.1", "na", "2", "Unlisted species", "96.00", "50.00", "mismatch", "20", "Inconclusive"],
    ["GCA_4.1", "na", "2", "Unlisted species", "95.99", "90", "species-match", "90", "OK"],
    ["GCA_5.1", "na", "2", "Unlisted species", "99.00", "90", "low-coverage", "9", "OK"],
    ["GCA_7.1", "na", "2", "Unlisted species", "99.00", "90", "species-match", "90", "OK"],
    ["GCA_8.1", "na", "2", "Unlisted species", "99.00", "90", "species-match", "90", "OK"],
    ["GCA_9.2", "partial", "1", "Listed species", "98.00", "90", "species-match", "90", "OK"],
    ["GCA_10.1", "na", "na", "na", "na", "na", "na", "na", "na"],
    ["GCA_11.1", "na", "2", "Unlisted species", "99.00", "49.99", "species-match", "90", "OK"],
    ["GCA_12.1", "contaminated", "2", "Unlisted species", "99.00", "90", "mismatch", "90", "OK"],
    ["GCA_13.1", "partial; contaminated", "2", "Unlisted species", "99", "9", "na", "9", "OK"],
]
_SUMMARY_ROWS = [
    ["##  See the README"],
    _commented(ani.ASSEMBLY_SUMMARY_COLUMNS),
    ["GCA_9.1", "SAMN1"],
    *([f"GCA_{n}.1", f"SAMN{n}"] for n in (2, 3, 4, 5, 11, 12, 13)),
    ["GCA_3.2", "SAMN_OTHER_VERSION"],
    ["GCA_7.1", "na"],
]


@pytest.fixture
def run_ani(
    tmp_path: Path, write_tsv: Callable[[Path, list[list[str]]], Path]
) -> Callable[[], int]:
    write_tsv(tmp_path / "report.txt", _REPORT_ROWS)
    write_tsv(tmp_path / "thresholds.txt", [_commented(ani.THRESHOLD_COLUMNS), ["1", "97.5"]])
    write_tsv(tmp_path / "summary.txt", _SUMMARY_ROWS)
    arguments = {
        "--report": "report.txt",
        "--thresholds": "thresholds.txt",
        "--assembly-summary": "summary.txt",
        "--output": "out/ani.tsv.gz",
        "--manifest-path": "out/ani.yaml",
    }
    argv = [item for flag, name in arguments.items() for item in (flag, str(tmp_path / name))]
    return lambda: main(["ani", *argv, "--retrieved-on", "2026-01-02"])


def test_ani_writes_accepted_matches_with_a_biosample(
    tmp_path: Path, run_ani: Callable[[], int]
) -> None:
    assert run_ani() == 0

    output = (tmp_path / "out" / "ani.tsv.gz").read_bytes()
    assert gzip.decompress(output).decode("utf-8").splitlines() == [
        "\t".join(ani.ANI_SPECIES_COLUMNS),
        "SAMN1\tGCA_9.1\t1\tListed species\t97.50",
        "SAMN1\tGCA_9.2\t1\tListed species\t98.00",
        "SAMN3\tGCA_3.1\t2\tUnlisted species\t96.00",
    ]
    log_text = (tmp_path / "out" / "prepare_ani.log").read_text(encoding="utf-8")
    assert "contaminated: 2 | rejected by query coverage: 1" in log_text
    assert "full accession: 3 | joined without version: 1 | not found: 1" in log_text

    manifest = MultiFileSnapshotManifest.load(tmp_path / "out" / "ani.yaml")
    assert manifest.retrieved_on == date(2026, 1, 2)
    assert {file.name: file.sha256 for file in manifest.files} == {
        name: sha256_file(tmp_path / name) for name in ("report.txt", "thresholds.txt")
    }


@pytest.mark.parametrize(
    ("filename", "old", "new", "message"),
    [
        ("report.txt", "\tInconclusive", "", "report.txt:4: expected 9 columns, got 8"),
        ("report.txt", "96.00", "high", "report.txt:4: expected a percentage"),
        ("report.txt", "50.00", "na", "report.txt:4: expected a percentage"),
        ("thresholds.txt", "97.5", "nan", "thresholds.txt:2: expected a percentage"),
        ("report.txt", "GCA_3.1", "GCA_9.1", "report.txt:4: duplicate"),
        ("summary.txt", "biosample", "sample", "summary.txt:2: missing required columns"),
    ],
)
def test_ani_rejects_malformed_input_without_writing(
    tmp_path: Path,
    run_ani: Callable[[], int],
    filename: str,
    old: str,
    new: str,
    message: str,
) -> None:
    path = tmp_path / filename
    path.write_text(path.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")

    assert run_ani() == 1

    assert [item.name for item in (tmp_path / "out").iterdir()] == ["prepare_ani.log"]
    assert message in (tmp_path / "out" / "prepare_ani.log").read_text(encoding="utf-8")


def test_ani_reports_missing_prerequisites(tmp_path: Path, run_ani: Callable[[], int]) -> None:
    missing = [tmp_path / "report.txt", tmp_path / "summary.txt"]
    for path in missing:
        path.unlink()

    assert run_ani() == 1

    log_text = (tmp_path / "out" / "prepare_ani.log").read_text(encoding="utf-8")
    assert f"missing prerequisites: {missing[0]}, {missing[1]}" in log_text


def test_load_ani_species_requires_the_assemblies_of_a_biosample_to_agree(
    tmp_path: Path, write_tsv: Callable[[Path, list[list[str]]], Path]
) -> None:
    path = write_tsv(
        tmp_path / "ani.tsv.gz",
        [
            list(ani.ANI_SPECIES_COLUMNS),
            ["SAMN_MERGED", "GCA_1.1", "11", "Alpha second", "99.5"],
            ["SAMN_MERGED", "GCA_2.1", "10", "Alpha first", "100"],
            ["SAMN_MIXED", "GCA_3.1", "10", "Alpha first", "99"],
            ["SAMN_MIXED", "GCA_4.1", "90", "Beta one", "99"],
            ["SAMN_UNLISTED", "GCA_5.1", "90", "Beta one", "97"],
            ["SAMN_UNLISTED", "GCA_6.1", "90", "Beta one", "98"],
            ["SAMN_UNLISTED_MIXED", "GCA_7.1", "90", "Beta one", "99"],
            ["SAMN_UNLISTED_MIXED", "GCA_8.1", "91", "Beta two", "99"],
        ],
    )

    species, disagreeing = ani.load_ani_species(path, {10: "alpha", 11: "alpha"})

    assert species == {
        "SAMN_MERGED": ani.AniSpecies("Alpha first", 10),
        "SAMN_UNLISTED": ani.AniSpecies("Beta one", 90),
    }
    assert disagreeing == 2


def test_load_ani_species_rejects_a_table_not_grouped_by_biosample(
    tmp_path: Path, write_tsv: Callable[[Path, list[list[str]]], Path]
) -> None:
    rows = [[accession, "GCA_1.1", "10", "Alpha first", "99"] for accession in ("B", "A", "B")]
    path = write_tsv(tmp_path / "ani.tsv", [list(ani.ANI_SPECIES_COLUMNS), *rows])

    with pytest.raises(ValueError, match="out of order"):
        ani.load_ani_species(path, {})
