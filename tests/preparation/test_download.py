from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from baccurate import paths as default_paths
from baccurate.preparation import (
    ani,
    atb,
    biosample,
    download,
    orchestrator,
    sequence_accessions,
)
from baccurate.preparation.cli import main
from baccurate.preparation.download import (
    ArchiveSnapshot,
    FileSnapshot,
    MultiFileSnapshot,
    build_specs,
    download_snapshots,
)
from baccurate.preparation.orchestrator import PreparationPaths
from baccurate.preparation.record_snapshot import BIOPROJECT_DEFAULT_URL, TAXONOMY_DEFAULT_URL


def _make_taxdmp_zip(members: dict[str, bytes], *, compression: int = zipfile.ZIP_STORED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=compression) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


@pytest.fixture
def tmp_paths(tmp_path: Path) -> PreparationPaths:
    raw = tmp_path / "raw"
    taxonomy_dir = tmp_path / "reference" / "taxonomy"
    return PreparationPaths(
        atb_snapshot=raw / "atb_2025-05" / "species_calls.tsv.gz",
        ani_report=raw / "ani" / "ANI_report_prokaryotes.txt",
        ani_thresholds=raw / "ani" / "prokaryote_ANI_species_specific_threshold.txt",
        biosample_dump=raw / "biosample_set.xml.gz",
        bioproject_snapshot=raw / "bioproject.xml.gz",
        genbank_snapshot=raw / "assembly_summary_genbank.txt",
        refseq_snapshot=raw / "assembly_summary_refseq.txt",
        sra_snapshot=raw / "SRA_Accessions.tab",
        nodes_dmp=taxonomy_dir / "nodes.dmp",
        names_dmp=taxonomy_dir / "names.dmp",
        merged_dmp=taxonomy_dir / "merged.dmp",
    )


def test_default_specs_map_every_snapshot_to_canonical_urls_and_paths() -> None:
    specs = build_specs()

    assert tuple(specs) == download.SNAPSHOT_NAMES
    assert "download" not in orchestrator.STEPS
    assert specs == {
        "biosample": FileSnapshot(
            name="biosample",
            url=f"{biosample.DUMP_URL}{default_paths.DEFAULT_BIOSAMPLE_DUMP_PATH.name}",
            destination=default_paths.DEFAULT_BIOSAMPLE_DUMP_PATH,
        ),
        "bioproject": FileSnapshot(
            name="bioproject",
            url=f"{BIOPROJECT_DEFAULT_URL}{default_paths.DEFAULT_BIOPROJECT_SNAPSHOT_PATH.name}",
            destination=default_paths.DEFAULT_BIOPROJECT_SNAPSHOT_PATH,
        ),
        "atb": FileSnapshot(
            name="atb",
            url=atb.DEFAULT_URL,
            destination=default_paths.DEFAULT_ATB_SNAPSHOT_PATH,
        ),
        "ani": MultiFileSnapshot(
            name="ani",
            url=ani.DEFAULT_URL,
            members=(
                ("ANI_report_prokaryotes.txt", default_paths.DEFAULT_ANI_REPORT_PATH),
                (
                    "prokaryote_ANI_species_specific_threshold.txt",
                    default_paths.DEFAULT_ANI_THRESHOLDS_PATH,
                ),
            ),
        ),
        "genbank": FileSnapshot(
            name="genbank",
            url=sequence_accessions.BULK_REPORTS["genbank"].url,
            destination=default_paths.DEFAULT_GENBANK_ASSEMBLY_SNAPSHOT_PATH,
        ),
        "refseq": FileSnapshot(
            name="refseq",
            url=sequence_accessions.BULK_REPORTS["refseq"].url,
            destination=default_paths.DEFAULT_REFSEQ_ASSEMBLY_SNAPSHOT_PATH,
        ),
        "sra": FileSnapshot(
            name="sra",
            url=sequence_accessions.BULK_REPORTS["sra"].url,
            destination=default_paths.DEFAULT_SRA_SNAPSHOT_PATH,
        ),
        "taxonomy": ArchiveSnapshot(
            name="taxonomy",
            url=f"{TAXONOMY_DEFAULT_URL}taxdmp.zip",
            members=(
                ("nodes.dmp", default_paths.DEFAULT_NODES_DMP),
                ("names.dmp", default_paths.DEFAULT_NAMES_DMP),
                ("merged.dmp", default_paths.DEFAULT_MERGED_DMP),
            ),
        ),
    }


def test_download_all_fetches_every_snapshot_follows_redirects_and_extracts_taxdmp(
    tmp_paths: PreparationPaths,
) -> None:
    specs = build_specs(tmp_paths)
    atb_cdn_url = "https://files.osf.io/v1/resources/atb/species_calls.tsv.gz"
    expected_files = {
        spec.destination: f"{name}-bytes".encode()
        for name, spec in specs.items()
        if isinstance(spec, FileSnapshot)
    }
    expected_dmp = {
        "nodes.dmp": b"1\t|\t1\t|\n",
        "names.dmp": b"1\t|\troot\t|\n",
        "merged.dmp": b"2\t|\t1\t|\n",
    }
    payloads = {
        (atb_cdn_url if name == "atb" else spec.url): expected_files[spec.destination]
        for name, spec in specs.items()
        if isinstance(spec, FileSnapshot)
    } | {f"{specs['ani'].url}{name}": name.encode() for name, _ in specs["ani"].members}
    payloads |= {
        specs["taxonomy"].url: _make_taxdmp_zip(expected_dmp | {"readme.txt": b"ignored\n"})
    }
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Accept-Encoding"] == "identity"
        url = str(request.url)
        requested_urls.append(url)
        if url == specs["atb"].url:
            return httpx.Response(302, headers={"Location": atb_cdn_url})
        return httpx.Response(200, content=payloads[url])

    with download._make_client(transport=httpx.MockTransport(handler)) as client:
        downloaded, skipped = download_snapshots(
            paths=tmp_paths, client=client, disable_progress=True
        )

    assert downloaded == list(download.SNAPSHOT_NAMES)
    assert skipped == []
    assert atb_cdn_url in requested_urls
    assert {path: path.read_bytes() for path in expected_files} == expected_files
    assert {p.name: p.read_bytes() for p in tmp_paths.nodes_dmp.parent.iterdir()} == expected_dmp
    assert all(path.read_bytes() == name.encode() for name, path in specs["ani"].members)


def test_download_skips_existing_files_by_default_and_overwrites_with_force(
    tmp_paths: PreparationPaths,
) -> None:
    tmp_paths.bioproject_snapshot.parent.mkdir(parents=True, exist_ok=True)
    tmp_paths.bioproject_snapshot.write_bytes(b"existing-bioproject")
    requests_made: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_made.append(str(request.url))
        return httpx.Response(200, content=b"fresh-bioproject")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        downloaded, skipped = download_snapshots(
            ["bioproject"], paths=tmp_paths, force=False, client=client, disable_progress=True
        )
        assert downloaded == []
        assert skipped == ["bioproject"]
        assert requests_made == []
        assert tmp_paths.bioproject_snapshot.read_bytes() == b"existing-bioproject"

        downloaded, skipped = download_snapshots(
            ["bioproject"], paths=tmp_paths, force=True, client=client, disable_progress=True
        )
        assert downloaded == ["bioproject"]
        assert skipped == []
        assert len(requests_made) == 1
        assert tmp_paths.bioproject_snapshot.read_bytes() == b"fresh-bioproject"


def test_download_ani_keeps_the_existing_report_unless_forced(
    tmp_paths: PreparationPaths,
) -> None:
    tmp_paths.ani_report.parent.mkdir(parents=True)
    tmp_paths.ani_report.write_bytes(b"existing")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"fresh")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        for force, expected_report in ((False, b"existing"), (True, b"fresh")):
            download_snapshots(
                ["ani"], paths=tmp_paths, force=force, client=client, disable_progress=True
            )
            assert tmp_paths.ani_report.read_bytes() == expected_report
            assert tmp_paths.ani_thresholds.read_bytes() == b"fresh"


def test_download_refetches_taxonomy_when_any_dmp_file_is_missing(
    tmp_paths: PreparationPaths,
) -> None:
    tmp_paths.nodes_dmp.parent.mkdir(parents=True, exist_ok=True)
    tmp_paths.nodes_dmp.write_bytes(b"stale-nodes")
    tmp_paths.names_dmp.write_bytes(b"stale-names")
    expected = {
        "nodes.dmp": b"new-nodes",
        "names.dmp": b"new-names",
        "merged.dmp": b"new-merged",
    }
    taxdmp_bytes = _make_taxdmp_zip(expected)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=taxdmp_bytes)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        downloaded, skipped = download_snapshots(
            ["taxonomy"], paths=tmp_paths, force=False, client=client, disable_progress=True
        )

    assert downloaded == ["taxonomy"]
    assert skipped == []
    assert {p.name: p.read_bytes() for p in tmp_paths.nodes_dmp.parent.iterdir()} == expected


def test_download_interrupted_stream_leaves_no_partial_or_temp_files(
    tmp_paths: PreparationPaths,
) -> None:
    class FailingStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield b"partial"
            raise httpx.ReadError("connection reset")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": "100"}, stream=FailingStream())

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(httpx.ReadError, match="connection reset"),
    ):
        download_snapshots(["sra"], paths=tmp_paths, client=client, disable_progress=True)

    assert list(tmp_paths.sra_snapshot.parent.iterdir()) == []


def test_download_force_preserves_existing_file_when_interrupted(
    tmp_paths: PreparationPaths,
) -> None:
    tmp_paths.sra_snapshot.parent.mkdir(parents=True, exist_ok=True)
    tmp_paths.sra_snapshot.write_bytes(b"intact-previous")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": "100"}, content=b"short")

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(OSError, match="incomplete download"),
    ):
        download_snapshots(
            ["sra"], paths=tmp_paths, force=True, client=client, disable_progress=True
        )

    assert {p.name: p.read_bytes() for p in tmp_paths.sra_snapshot.parent.iterdir()} == {
        tmp_paths.sra_snapshot.name: b"intact-previous"
    }


def test_download_taxdmp_missing_member_rolls_back_all_extracted_files(
    tmp_paths: PreparationPaths,
) -> None:
    incomplete_zip = _make_taxdmp_zip({"nodes.dmp": b"nodes", "names.dmp": b"names"})

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=incomplete_zip)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(ValueError, match=r"merged\.dmp"),
    ):
        download_snapshots(["taxonomy"], paths=tmp_paths, client=client, disable_progress=True)

    assert list(tmp_paths.nodes_dmp.parent.iterdir()) == []


def test_download_taxdmp_corrupt_zip_returns_nonzero_and_leaves_no_files(
    tmp_paths: PreparationPaths,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-a-zip-archive")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        exit_code = download.prepare(
            ["taxonomy"], paths=tmp_paths, client=client, disable_progress=True
        )

    assert exit_code == 1
    assert not tmp_paths.nodes_dmp.parent.exists()


def test_download_taxdmp_corrupt_deflate_stream_preserves_existing_files_and_returns_nonzero(
    tmp_paths: PreparationPaths,
) -> None:
    existing = {
        "nodes.dmp": b"existing-nodes",
        "names.dmp": b"existing-names",
        "merged.dmp": b"existing-merged",
    }
    tmp_paths.nodes_dmp.parent.mkdir(parents=True, exist_ok=True)
    for name, content in existing.items():
        (tmp_paths.nodes_dmp.parent / name).write_bytes(content)

    valid_zip = _make_taxdmp_zip(
        {
            "nodes.dmp": b"1\t|\t1\t|\n" * 40,
            "names.dmp": b"1\t|\troot\t|\n" * 40,
            "merged.dmp": b"2\t|\t1\t|\n" * 40,
        },
        compression=zipfile.ZIP_DEFLATED,
    )
    with zipfile.ZipFile(io.BytesIO(valid_zip)) as archive:
        info = archive.getinfo("merged.dmp")
    data_offset = info.header_offset + 30 + len(b"merged.dmp") + len(info.extra)
    corrupted = bytearray(valid_zip)
    for index in range(data_offset, data_offset + info.compress_size):
        corrupted[index] ^= 0xFF

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=bytes(corrupted))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        exit_code = download.prepare(
            ["taxonomy"], paths=tmp_paths, force=True, client=client, disable_progress=True
        )

    assert exit_code == 1
    assert {p.name: p.read_bytes() for p in tmp_paths.nodes_dmp.parent.iterdir()} == existing


def test_download_rejects_unknown_snapshot_name() -> None:
    with pytest.raises(ValueError, match="unknown snapshot"):
        download_snapshots(["bogus"])


def test_prepare_returns_nonzero_on_http_error(
    tmp_paths: PreparationPaths, capsys: pytest.CaptureFixture[str]
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        exit_code = download.prepare(
            ["genbank"], paths=tmp_paths, client=client, disable_progress=True
        )

    assert exit_code == 1
    assert not tmp_paths.genbank_snapshot.exists()
    assert "503" in capsys.readouterr().err


def test_cli_download_forwards_selection_and_force(
    tmp_paths: PreparationPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = build_specs(tmp_paths)
    request_count = sum(
        len(spec.members) if isinstance(spec, MultiFileSnapshot) else 1 for spec in specs.values()
    )
    monkeypatch.setattr(orchestrator, "DEFAULT_PATHS", tmp_paths)
    taxdmp_bytes = _make_taxdmp_zip(
        {"nodes.dmp": b"nodes", "names.dmp": b"names", "merged.dmp": b"merged"}
    )
    calls: list[str] = []
    real_make_client = download._make_client

    def make_client() -> httpx.Client:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            calls.append(url)
            body = taxdmp_bytes if url == specs["taxonomy"].url else f"body-{len(calls)}".encode()
            return httpx.Response(200, content=body)

        return real_make_client(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(download, "_make_client", make_client)

    assert main(["download", "genbank", "refseq", "genbank"]) == 0
    assert len(calls) == 2
    assert tmp_paths.genbank_snapshot.read_bytes() == b"body-1"
    assert tmp_paths.refseq_snapshot.read_bytes() == b"body-2"
    assert not tmp_paths.sra_snapshot.exists()

    assert main(["download"]) == 0
    assert len(calls) == request_count
    assert tmp_paths.sra_snapshot.is_file()
    assert tmp_paths.nodes_dmp.read_bytes() == b"nodes"

    assert main(["download"]) == 0
    assert len(calls) == request_count

    assert main(["download", "--force", "genbank"]) == 0
    assert len(calls) == request_count + 1
    assert tmp_paths.genbank_snapshot.read_bytes() == f"body-{len(calls)}".encode()


def test_cli_download_rejects_unknown_snapshot() -> None:
    with pytest.raises(SystemExit) as error:
        main(["download", "bogus"])

    assert error.value.code == 2


def test_cli_download_help_lists_every_snapshot(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["download", "--help"])

    assert error.value.code == 0
    output = capsys.readouterr().out
    for name in download.SNAPSHOT_NAMES:
        assert name in output
