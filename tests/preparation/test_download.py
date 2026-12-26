from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from baccurate import snapshots
from baccurate.preparation import download, orchestrator
from baccurate.preparation.cli import main
from baccurate.preparation.download import DownloadSpec, build_specs
from baccurate.snapshots import DEFAULT_PREPARATION_PATHS, SNAPSHOTS, PreparationPaths


def _make_taxdmp_zip(members: dict[str, bytes], *, compression: int = zipfile.ZIP_STORED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=compression) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


@pytest.fixture
def tmp_paths(tmp_path: Path) -> PreparationPaths:
    return PreparationPaths(
        raw_dir=tmp_path / "raw",
        manifests_dir=tmp_path / "manifests",
        taxonomy_dir=tmp_path / "reference" / "taxonomy",
    )


def test_default_specs_map_every_snapshot_to_canonical_urls_and_paths() -> None:
    specs = build_specs()

    assert "download" not in orchestrator.STEPS
    direct_files = {
        key: DownloadSpec(
            name=key,
            url=SNAPSHOTS[key].url,
            files=DEFAULT_PREPARATION_PATHS.snapshot_paths(key),
        )
        for key in ("atb", "ani", "genbank", "refseq", "sra", "sra_metadata")
    }
    assert specs == direct_files | {
        "biosample": DownloadSpec(
            name="biosample",
            url=f"{SNAPSHOTS['biosample_dump'].url}biosample_set.xml.gz",
            files=DEFAULT_PREPARATION_PATHS.snapshot_paths("biosample_dump"),
        ),
        "bioproject": DownloadSpec(
            name="bioproject",
            url=f"{SNAPSHOTS['bioproject'].url}bioproject.xml.gz",
            files=DEFAULT_PREPARATION_PATHS.snapshot_paths("bioproject"),
        ),
        "taxonomy": DownloadSpec(
            name="taxonomy",
            url=f"{SNAPSHOTS['taxonomy'].url}taxdmp.zip",
            files=DEFAULT_PREPARATION_PATHS.snapshot_paths("taxonomy"),
            is_archive=True,
        ),
    }


def test_download_all_fetches_every_snapshot_follows_redirects_and_extracts_taxdmp(
    tmp_paths: PreparationPaths,
) -> None:
    specs = build_specs(tmp_paths)
    atb_cdn_url = "https://files.osf.io/v1/resources/atb/species_calls.tsv.gz"
    single_file_specs = {
        name: spec for name, spec in specs.items() if not spec.is_archive and len(spec.files) == 1
    }
    expected_files = {
        spec.files[0]: f"{name}-bytes".encode() for name, spec in single_file_specs.items()
    }
    expected_dmp = {
        "nodes.dmp": b"1\t|\t1\t|\n",
        "names.dmp": b"1\t|\troot\t|\n",
        "merged.dmp": b"2\t|\t1\t|\n",
    }
    payloads = {
        (atb_cdn_url if name == "atb" else spec.url): expected_files[spec.files[0]]
        for name, spec in single_file_specs.items()
    } | {f"{specs['ani'].url}{path.name}": path.name.encode() for path in specs["ani"].files}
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
        exit_code = download.prepare(paths=tmp_paths, client=client, disable_progress=True)

    assert exit_code == 0
    assert atb_cdn_url in requested_urls
    assert {path: path.read_bytes() for path in expected_files} == expected_files
    assert {p.name: p.read_bytes() for p in tmp_paths.taxonomy_dir.iterdir()} == expected_dmp
    assert all(path.read_bytes() == path.name.encode() for path in specs["ani"].files)


def test_download_skips_existing_files_by_default_and_overwrites_with_force(
    tmp_paths: PreparationPaths,
) -> None:
    bioproject_snapshot = tmp_paths.snapshot_path("bioproject")
    bioproject_snapshot.parent.mkdir(parents=True, exist_ok=True)
    bioproject_snapshot.write_bytes(b"existing-bioproject")
    requests_made: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_made.append(str(request.url))
        return httpx.Response(200, content=b"fresh-bioproject")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert (
            download.prepare(
                ["bioproject"], paths=tmp_paths, force=False, client=client, disable_progress=True
            )
            == 0
        )
        assert requests_made == []
        assert bioproject_snapshot.read_bytes() == b"existing-bioproject"

        assert (
            download.prepare(
                ["bioproject"], paths=tmp_paths, force=True, client=client, disable_progress=True
            )
            == 0
        )
        assert len(requests_made) == 1
        assert bioproject_snapshot.read_bytes() == b"fresh-bioproject"


def test_download_ani_keeps_the_existing_report_unless_forced(
    tmp_paths: PreparationPaths,
) -> None:
    ani_report, ani_thresholds = tmp_paths.snapshot_paths("ani")
    ani_report.parent.mkdir(parents=True)
    ani_report.write_bytes(b"existing")
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, content=b"fresh")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert (
            download.prepare(
                ["ani"], paths=tmp_paths, force=False, client=client, disable_progress=True
            )
            == 0
        )
        assert requested_urls == [f"{SNAPSHOTS['ani'].url}{ani_thresholds.name}"]
        assert ani_report.read_bytes() == b"existing"
        assert ani_thresholds.read_bytes() == b"fresh"

        assert (
            download.prepare(
                ["ani"], paths=tmp_paths, force=True, client=client, disable_progress=True
            )
            == 0
        )
        assert ani_report.read_bytes() == b"fresh"
        assert ani_thresholds.read_bytes() == b"fresh"


def test_download_refetches_taxonomy_when_any_dmp_file_is_missing(
    tmp_paths: PreparationPaths,
) -> None:
    nodes_dmp, names_dmp, _ = tmp_paths.snapshot_paths("taxonomy")
    tmp_paths.taxonomy_dir.mkdir(parents=True, exist_ok=True)
    nodes_dmp.write_bytes(b"stale-nodes")
    names_dmp.write_bytes(b"stale-names")
    expected = {
        "nodes.dmp": b"new-nodes",
        "names.dmp": b"new-names",
        "merged.dmp": b"new-merged",
    }
    taxdmp_bytes = _make_taxdmp_zip(expected)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=taxdmp_bytes)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        exit_code = download.prepare(
            ["taxonomy"], paths=tmp_paths, force=False, client=client, disable_progress=True
        )

    assert exit_code == 0
    assert {p.name: p.read_bytes() for p in tmp_paths.taxonomy_dir.iterdir()} == expected


def test_download_interrupted_stream_leaves_no_partial_or_temp_files(
    tmp_paths: PreparationPaths, capsys: pytest.CaptureFixture[str]
) -> None:
    class FailingStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield b"partial"
            raise httpx.ReadError("connection reset")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": "100"}, stream=FailingStream())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        exit_code = download.prepare(["sra"], paths=tmp_paths, client=client, disable_progress=True)

    assert exit_code == 1
    assert "connection reset" in capsys.readouterr().err
    assert list(tmp_paths.raw_dir.iterdir()) == []


def test_download_force_preserves_existing_file_when_interrupted(
    tmp_paths: PreparationPaths, capsys: pytest.CaptureFixture[str]
) -> None:
    sra_snapshot = tmp_paths.snapshot_path("sra")
    sra_snapshot.parent.mkdir(parents=True, exist_ok=True)
    sra_snapshot.write_bytes(b"intact-previous")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": "100"}, content=b"short")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        exit_code = download.prepare(
            ["sra"], paths=tmp_paths, force=True, client=client, disable_progress=True
        )

    assert exit_code == 1
    assert "incomplete download" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in sra_snapshot.parent.iterdir()} == {
        sra_snapshot.name: b"intact-previous"
    }


def test_download_taxdmp_missing_member_rolls_back_all_extracted_files(
    tmp_paths: PreparationPaths, capsys: pytest.CaptureFixture[str]
) -> None:
    incomplete_zip = _make_taxdmp_zip({"nodes.dmp": b"nodes", "names.dmp": b"names"})

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=incomplete_zip)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        exit_code = download.prepare(
            ["taxonomy"], paths=tmp_paths, client=client, disable_progress=True
        )

    assert exit_code == 1
    assert "merged.dmp" in capsys.readouterr().err
    assert list(tmp_paths.taxonomy_dir.iterdir()) == []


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
    assert not tmp_paths.taxonomy_dir.exists()


def test_download_taxdmp_corrupt_deflate_stream_preserves_existing_files_and_returns_nonzero(
    tmp_paths: PreparationPaths,
) -> None:
    existing = {
        "nodes.dmp": b"existing-nodes",
        "names.dmp": b"existing-names",
        "merged.dmp": b"existing-merged",
    }
    tmp_paths.taxonomy_dir.mkdir(parents=True, exist_ok=True)
    for name, content in existing.items():
        (tmp_paths.taxonomy_dir / name).write_bytes(content)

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
    assert {p.name: p.read_bytes() for p in tmp_paths.taxonomy_dir.iterdir()} == existing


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
    assert not tmp_paths.snapshot_path("genbank").exists()
    assert "503" in capsys.readouterr().err


def test_cli_download_forwards_selection_and_force(
    tmp_paths: PreparationPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = build_specs(tmp_paths)
    request_count = sum(1 if spec.is_archive else len(spec.files) for spec in specs.values())
    monkeypatch.setattr(snapshots, "DEFAULT_PREPARATION_PATHS", tmp_paths)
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

    genbank_snapshot = tmp_paths.snapshot_path("genbank")
    refseq_snapshot = tmp_paths.snapshot_path("refseq")
    sra_snapshot = tmp_paths.snapshot_path("sra")
    nodes_dmp, _, _ = tmp_paths.snapshot_paths("taxonomy")

    assert main(["download", "genbank", "refseq", "genbank"]) == 0
    assert len(calls) == 2
    assert genbank_snapshot.read_bytes() == b"body-1"
    assert refseq_snapshot.read_bytes() == b"body-2"
    assert not sra_snapshot.exists()

    assert main(["download"]) == 0
    assert len(calls) == request_count
    assert sra_snapshot.is_file()
    assert nodes_dmp.read_bytes() == b"nodes"

    assert main(["download", "--force", "genbank"]) == 0
    assert len(calls) == request_count + 1
    assert genbank_snapshot.read_bytes() == f"body-{len(calls)}".encode()


def test_cli_download_respects_root_dir_overrides(
    tmp_paths: PreparationPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_make_client = download._make_client
    taxdmp_bytes = _make_taxdmp_zip(
        {"nodes.dmp": b"nodes", "names.dmp": b"names", "merged.dmp": b"merged"}
    )

    def make_client() -> httpx.Client:
        def handler(request: httpx.Request) -> httpx.Response:
            body = taxdmp_bytes if str(request.url).endswith("taxdmp.zip") else b"genbank-body"
            return httpx.Response(200, content=body)

        return real_make_client(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(download, "_make_client", make_client)

    assert (
        main(
            [
                "download",
                "genbank",
                "taxonomy",
                "--raw-dir",
                str(tmp_paths.raw_dir),
                "--taxonomy-dir",
                str(tmp_paths.taxonomy_dir),
            ]
        )
        == 0
    )
    assert tmp_paths.snapshot_path("genbank").read_bytes() == b"genbank-body"
    nodes_dmp, _, _ = tmp_paths.snapshot_paths("taxonomy")
    assert nodes_dmp.read_bytes() == b"nodes"
