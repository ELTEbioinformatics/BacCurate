"""Download upstream snapshots to their default preparation paths."""

from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
from tqdm import tqdm

from baccurate import snapshots
from baccurate.adapters.staging import staged_outputs
from baccurate.snapshots import SNAPSHOTS, PreparationPaths

CHUNK_SIZE = 256 * 1024
DEFAULT_TIMEOUT = httpx.Timeout(connect=30.0, read=60.0, write=30.0, pool=30.0)


@dataclass(frozen=True, slots=True)
class DownloadSpec:
    """Upstream snapshot download spec.

    url is a file URL, a directory prefix when files has multiple entries,
    or a zip URL when is_archive is True.
    """

    name: str
    url: str
    files: tuple[Path, ...]
    is_archive: bool = False


def build_specs(paths: PreparationPaths | None = None) -> dict[str, DownloadSpec]:
    """Return download specs for the upstream snapshots mapped to the given preparation paths."""
    active_paths = snapshots.DEFAULT_PREPARATION_PATHS if paths is None else paths
    specs: dict[str, DownloadSpec] = {}
    for key, spec in SNAPSHOTS.items():
        if spec.url is None:
            continue
        name = spec.download_name or key
        specs[name] = DownloadSpec(
            name=name,
            url=spec.download_url or spec.url,
            files=active_paths.snapshot_paths(key),
            is_archive=spec.download_is_archive,
        )
    return specs


SNAPSHOT_NAMES: tuple[str, ...] = tuple(build_specs())


def _make_client(*, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(
        follow_redirects=True,
        timeout=DEFAULT_TIMEOUT,
        headers={"Accept-Encoding": "identity"},
        transport=transport,
    )


def _content_length(response: httpx.Response) -> int | None:
    encoding = response.headers.get("Content-Encoding")
    if encoding and encoding.lower() != "identity":
        return None
    raw_length = response.headers.get("Content-Length")
    if raw_length and raw_length.isdigit():
        return int(raw_length)
    return None


def _stream_to_file(
    client: httpx.Client,
    url: str,
    destination: Path,
    *,
    description: str,
    disable_progress: bool | None,
) -> None:
    with client.stream("GET", url) as response:
        response.raise_for_status()
        total = _content_length(response)
        bytes_written = 0
        with (
            destination.open("wb") as handle,
            tqdm(
                total=total,
                desc=description,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                disable=disable_progress,
            ) as progress,
        ):
            for chunk in response.iter_bytes(chunk_size=CHUNK_SIZE):
                handle.write(chunk)
                chunk_size = len(chunk)
                bytes_written += chunk_size
                progress.update(chunk_size)
        if total is not None and bytes_written != total:
            raise OSError(
                f"incomplete download from {url}: expected {total} bytes, got {bytes_written}"
            )


def _download_files(
    client: httpx.Client,
    spec: DownloadSpec,
    *,
    force: bool,
    disable_progress: bool | None,
) -> None:
    with staged_outputs() as stage:
        for destination in spec.files:
            if destination.is_file() and not force:
                continue
            url = f"{spec.url}{destination.name}" if len(spec.files) > 1 else spec.url
            _stream_to_file(
                client,
                url,
                stage(destination),
                description=destination.name,
                disable_progress=disable_progress,
            )


def _download_archive(
    client: httpx.Client,
    spec: DownloadSpec,
    *,
    disable_progress: bool | None,
) -> None:
    archive_name = spec.url.rstrip("/").rsplit("/", 1)[-1] or spec.name
    with tempfile.TemporaryDirectory(prefix="baccurate-download-") as temp_dir:
        archive_path = Path(temp_dir) / archive_name
        _stream_to_file(
            client,
            spec.url,
            archive_path,
            description=archive_name,
            disable_progress=disable_progress,
        )
        with zipfile.ZipFile(archive_path) as archive, staged_outputs() as stage:
            for destination in spec.files:
                member_name = destination.name
                try:
                    member_stream = archive.open(member_name)
                except KeyError as error:
                    raise ValueError(f"{spec.url}: archive missing {member_name!r}") from error
                with member_stream, stage(destination).open("wb") as output_stream:
                    shutil.copyfileobj(member_stream, output_stream, length=CHUNK_SIZE)


def prepare(
    snapshot_names: Sequence[str] | None = None,
    *,
    paths: PreparationPaths | None = None,
    force: bool = False,
    client: httpx.Client | None = None,
    disable_progress: bool | None = None,
) -> int:
    """Download the selected upstream snapshots and return the CLI exit status."""
    selected = tuple(dict.fromkeys(snapshot_names)) if snapshot_names else SNAPSHOT_NAMES
    specs = build_specs(paths)
    owns_client = client is None
    active_client = _make_client() if owns_client else client
    try:
        for name in selected:
            spec = specs[name]
            if not force and all(path.is_file() for path in spec.files):
                print(f"Skipping {name} (already exists)")
                continue
            print(f"Downloading {name} from {spec.url}")
            if spec.is_archive:
                _download_archive(active_client, spec, disable_progress=disable_progress)
            else:
                _download_files(active_client, spec, force=force, disable_progress=disable_progress)
    except (
        httpx.HTTPError,
        OSError,
        ValueError,
        EOFError,
        zipfile.BadZipFile,
        zlib.error,
    ) as error:
        print(f"error: download failed: {error}", file=sys.stderr)
        return 1
    finally:
        if owns_client:
            active_client.close()
    return 0
