from __future__ import annotations

import gzip
import json
import runpy
import sys
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

import duckdb
import pytest

from baccurate.extraction.sra_runs import SRA_RUN_COLUMNS
from baccurate.paths import REPO_ROOT
from baccurate.provenance.sha256 import sha256_file
from baccurate.run import publish

STEM = f"baccurate_metadata_v{version('baccurate')}"
BLANK_SCALARS = [""] * len(publish.SCALAR_TYPES)


def _write_run(tmp_path: Path, columns: Sequence[str], rows: Sequence[Sequence[str]]) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.tsv").write_text(
        "\n".join("\t".join(record) for record in (columns, *rows)) + "\n",
        encoding="utf-8",
    )
    return run_dir


def _jsonl_records(run_dir: Path) -> list[dict]:
    text = gzip.decompress((run_dir / f"{STEM}.jsonl.gz").read_bytes()).decode()
    return [json.loads(line) for line in text.splitlines()]


def test_publish_writes_and_logs_only_the_published_files(tmp_path: Path) -> None:
    columns = ["accession", "text", "iso_val_orig", "iso_match_route", *publish.SCALAR_TYPES]
    rows = [
        [
            "SAMN1",
            "Homo sapiens",
            "blood||serum",
            "llm",
            "2020-01-02",
            "2020-01-03",
            "2019-06-01",
            "1.5",
            "2.5",
            "9606",
            "true",
        ],
        ["SAMN2", "NA", "NA", "NA", "", "", "", "north", "", "", "false"],
    ]
    run_dir = _write_run(tmp_path, columns, rows)

    publish.publish(run_dir)

    published = {f"{STEM}.tsv.gz", f"{STEM}.jsonl.gz", f"{STEM}.parquet", "terms.tsv"}
    assert {path.name for path in run_dir.iterdir()} == {"run.tsv", "publish.log", *published}
    log_text = (run_dir / "publish.log").read_text(encoding="utf-8")
    assert all(f"sha256={sha256_file(run_dir / name)}" in log_text for name in published)
    assert "loc_latitude: 1 values did not cast to DOUBLE" in log_text
    parquet = run_dir / f"{STEM}.parquet"
    schema = duckdb.sql(f"DESCRIBE SELECT * FROM '{parquet.as_posix()}'").fetchall()
    types = {row[0]: row[1] for row in schema}
    assert {column: types[column] for column in publish.SCALAR_TYPES} == publish.SCALAR_TYPES

    first, second = _jsonl_records(run_dir)
    assert (first["iso_val_orig"], second["iso_val_orig"]) == (["blood", "serum"], [])
    assert (first["iso_match_route"], second["iso_match_route"]) == ("llm", None)
    assert (first["text"], second["text"]) == ("Homo sapiens", None)
    assert second["loc_latitude"] is None
    assert (first["in_atb"], second["in_atb"]) == (True, False)


def test_publish_renames_the_source_database_columns_in_every_format(tmp_path: Path) -> None:
    run_dir = _write_run(
        tmp_path,
        ["accession", "bioproject", "text", *publish.SCALAR_TYPES],
        [
            ["SAMN1", "PRJNA1||PRJNA2", "kept", *BLANK_SCALARS],
            ["SAMN2", "PRJNA3", "kept", *BLANK_SCALARS],
            ["SAMN3", "", "kept", *BLANK_SCALARS],
        ],
    )

    publish.publish(run_dir)

    tsv = gzip.decompress((run_dir / f"{STEM}.tsv.gz").read_bytes()).decode()
    header, *records = tsv.splitlines()
    assert header.split("\t")[:3] == ["biosample_accession", "bioproject_accessions", "text"]
    assert records[0].split("\t")[:3] == ["SAMN1", "PRJNA1||PRJNA2", "kept"]

    jsonl = _jsonl_records(run_dir)
    assert jsonl[0]["biosample_accession"] == "SAMN1"
    assert [record["bioproject_accessions"] for record in jsonl] == [
        ["PRJNA1", "PRJNA2"],
        ["PRJNA3"],
        None,
    ]


def test_publish_writes_sra_values_as_one_list_item_per_run(tmp_path: Path) -> None:
    columns = ["accession", *SRA_RUN_COLUMNS, *publish.SCALAR_TYPES]
    runs = ["SRR1||SRR2||SRR3", "WGS||WGS||unknown", "ILLUMINA||OXFORD_NANOPORE||unknown"]
    run_dir = _write_run(
        tmp_path,
        columns,
        [["SAMN1", *runs, *BLANK_SCALARS], ["SAMN2", "", "", "", *BLANK_SCALARS]],
    )

    publish.publish(run_dir)

    expected = [tuple(value.split("||") for value in runs), (None, None, None)]
    parquet = (run_dir / f"{STEM}.parquet").as_posix()
    selected = duckdb.sql(
        f"SELECT {', '.join(SRA_RUN_COLUMNS)} FROM '{parquet}' ORDER BY biosample_accession"
    )
    assert selected.types == ["VARCHAR[]"] * 3
    assert selected.fetchall() == expected
    assert [
        tuple(record[column] for column in SRA_RUN_COLUMNS) for record in _jsonl_records(run_dir)
    ] == expected


def test_publish_writes_the_default_order_preview_first_in_the_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(publish, "PREVIEW_RECORDS", 2)
    accessions = ["SAMN5", "SAMN3", "SAMN1", "SAMN6", "SAMN4", "SAMN2"]
    run_dir = _write_run(
        tmp_path,
        ["accession", *publish.SCALAR_TYPES],
        [[accession, *BLANK_SCALARS] for accession in accessions],
    )

    publish.publish(run_dir)

    preview = [
        accession
        for (accession,) in duckdb.sql(
            "SELECT a FROM unnest(?) t(a) ORDER BY hash(a || 'baccurate123'), a LIMIT 2",
            params=[accessions],
        ).fetchall()
    ]
    rest = [accession for accession in accessions if accession not in preview]
    parquet = (run_dir / f"{STEM}.parquet").as_posix()
    written = duckdb.sql(f"SELECT biosample_accession FROM '{parquet}'").fetchall()
    assert [accession for (accession,) in written] == preview + rest

    records = _jsonl_records(run_dir)
    assert [record["biosample_accession"] for record in records] == accessions
    assert duckdb.sql(f"SELECT * FROM '{parquet}' LIMIT 0").columns == list(records[0])


def test_publish_rejects_a_run_directory_without_its_dataset(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "other.tsv").write_text("acc\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        publish.publish(run_dir)


def test_publish_script_overwrites_the_publish_log_of_its_run_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _write_run(
        tmp_path, ["accession", *publish.SCALAR_TYPES], [["SAMN1", *BLANK_SCALARS]]
    )
    (run_dir / "publish.log").write_text("stale entry\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["publish_dataset.py", str(run_dir)])

    runpy.run_path(str(REPO_ROOT / "scripts" / "publish_dataset.py"), run_name="__main__")

    log_text = (run_dir / "publish.log").read_text(encoding="utf-8")
    assert "stale entry" not in log_text
    assert f"{STEM}.parquet" in log_text


def test_publish_unquotes_values_that_appear_late_in_the_dataset(tmp_path: Path) -> None:
    plain = [[f"SAMN{number}", "blood", *BLANK_SCALARS] for number in range(1, 21_001)]
    quoted = ["SAMN0", '"""Pus swab"", left"', *BLANK_SCALARS]
    run_dir = _write_run(
        tmp_path, ["accession", "iso_val_orig", *publish.SCALAR_TYPES], [*plain, quoted]
    )

    publish.publish(run_dir)

    assert _jsonl_records(run_dir)[-1]["iso_val_orig"] == ['"Pus swab", left']
