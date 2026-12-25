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

from baccurate.adapters.staging import staged_outputs
from baccurate.paths import (
    DEFAULT_ANI_REPORT_PATH,
    DEFAULT_ANI_THRESHOLDS_PATH,
    DEFAULT_BIOPROJECT_SNAPSHOT_PATH,
    DEFAULT_BIOSAMPLE_DUMP_PATH,
)
from baccurate.preparation import (
    ani,
    atb,
    biosample,
    orchestrator,
    sequence_accessions,
)
from baccurate.preparation.orchestrator import PreparationPaths
from baccurate.preparation.record_snapshot import BIOPROJECT_DEFAULT_URL, TAXONOMY_DEFAULT_URL

CHUNK_SIZE = 256 * 1024
DEFAULT_TIMEOUT = httpx.Timeout(connect=30.0, read=60.0, write=30.0, pool=30.0)

SNAPSHOT_NAMES: tuple[str, ...] = (
    "biosample",
    "bioproject",
    "atb",
    "ani",
    "genbank",
    "refseq",
    "sra",
    "taxonomy",
)


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    """Single-file upstream snapshot downloaded directly to destination."""

    name: str
    url: str
    destination: Path

    @property
    def output_paths(self) -> tuple[Path, ...]:
        return (self.destination,)


@dataclass(frozen=True, slots=True)
class ArchiveSnapshot:
    """Zip archive snapshot whose selected members are extracted to local paths."""

    name: str
    url: str
    members: tuple[tuple[str, Path], ...]

    @property
    def output_paths(self) -> tuple[Path, ...]:
        return tuple(destination for _, destination in self.members)


@dataclass(frozen=True, slots=True)
class MultiFileSnapshot:
    """Files released together in one upstream directory, each downloaded to a local path."""

    name: str
    url: str
    members: tuple[tuple[str, Path], ...]

    @property
    def output_paths(self) -> tuple[Path, ...]:
        return tuple(destination for _, destination in self.members)


SnapshotSpec = FileSnapshot | ArchiveSnapshot | MultiFileSnapshot


def build_specs(paths: PreparationPaths | None = None) -> dict[str, SnapshotSpec]:
    """Return the upstream snapshot specs mapped to the given preparation paths."""
    active_paths = orchestrator.DEFAULT_PATHS if paths is None else paths
    return {
        "biosample": FileSnapshot(
            name="biosample",
            url=f"{biosample.DUMP_URL}{DEFAULT_BIOSAMPLE_DUMP_PATH.name}",
            destination=active_paths.biosample_dump,
        ),
        "bioproject": FileSnapshot(
            name="bioproject",
            url=f"{BIOPROJECT_DEFAULT_URL}{DEFAULT_BIOPROJECT_SNAPSHOT_PATH.name}",
            destination=active_paths.bioproject_snapshot,
        ),
        "atb": FileSnapshot(
            name="atb",
            url=atb.DEFAULT_URL,
            destination=active_paths.atb_snapshot,
        ),
        "ani": MultiFileSnapshot(
            name="ani",
            url=ani.DEFAULT_URL,
            members=(
                (DEFAULT_ANI_REPORT_PATH.name, active_paths.ani_report),
                (DEFAULT_ANI_THRESHOLDS_PATH.name, active_paths.ani_thresholds),
            ),
        ),
        "genbank": FileSnapshot(
            name="genbank",
            url=sequence_accessions.BULK_REPORTS["genbank"].url,
            destination=active_paths.genbank_snapshot,
        ),
        "refseq": FileSnapshot(
            name="refseq",
            url=sequence_accessions.BULK_REPORTS["refseq"].url,
            destination=active_paths.refseq_snapshot,
        ),
        "sra": FileSnapshot(
            name="sra",
            url=sequence_accessions.BULK_REPORTS["sra"].url,
            destination=active_paths.sra_snapshot,
        ),
        "taxonomy": ArchiveSnapshot(
            name="taxonomy",
            url=f"{TAXONOMY_DEFAULT_URL}taxdmp.zip",
            members=(
                ("nodes.dmp", active_paths.nodes_dmp),
                ("names.dmp", active_paths.names_dmp),
                ("merged.dmp", active_paths.merged_dmp),
            ),
        ),
    }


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


def _download_file(
    client: httpx.Client,
    spec: FileSnapshot,
    *,
    disable_progress: bool | None,
) -> None:
    with staged_outputs() as stage:
        staged_path = stage(spec.destination)
        _stream_to_file(
            client,
            spec.url,
            staged_path,
            description=spec.destination.name,
            disable_progress=disable_progress,
        )


def _download_files(
    client: httpx.Client,
    spec: MultiFileSnapshot,
    *,
    force: bool,
    disable_progress: bool | None,
) -> None:
    with staged_outputs() as stage:
        for file_name, destination in spec.members:
            if destination.is_file() and not force:
                continue
            _stream_to_file(
                client,
                f"{spec.url}{file_name}",
                stage(destination),
                description=file_name,
                disable_progress=disable_progress,
            )


def _download_archive(
    client: httpx.Client,
    spec: ArchiveSnapshot,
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
            for member_name, destination in spec.members:
                try:
                    member_stream = archive.open(member_name)
                except KeyError as error:
                    raise ValueError(f"{spec.url}: archive missing {member_name!r}") from error
                with member_stream, stage(destination).open("wb") as output_stream:
                    shutil.copyfileobj(member_stream, output_stream, length=CHUNK_SIZE)


def _resolve_selected(snapshots: Sequence[str] | None) -> tuple[str, ...]:
    if not snapshots:
        return SNAPSHOT_NAMES
    for name in snapshots:
        if name not in SNAPSHOT_NAMES:
            raise ValueError(
                f"unknown snapshot {name!r}; expected one of {', '.join(SNAPSHOT_NAMES)}"
            )
    return tuple(dict.fromkeys(snapshots))


def download_snapshots(
    snapshots: Sequence[str] | None = None,
    *,
    paths: PreparationPaths | None = None,
    force: bool = False,
    client: httpx.Client | None = None,
    disable_progress: bool | None = None,
) -> tuple[list[str], list[str]]:
    """Download the selected upstream snapshots. Returns (downloaded, skipped) names."""
    selected = _resolve_selected(snapshots)
    specs = build_specs(paths)
    downloaded: list[str] = []
    skipped: list[str] = []

    owns_client = client is None
    active_client = _make_client() if owns_client else client
    try:
        for name in selected:
            spec = specs[name]
            if not force and all(path.is_file() for path in spec.output_paths):
                print(f"Skipping {name} (already exists)")
                skipped.append(name)
                continue
            print(f"Downloading {name} from {spec.url}")
            if isinstance(spec, ArchiveSnapshot):
                _download_archive(active_client, spec, disable_progress=disable_progress)
            elif isinstance(spec, MultiFileSnapshot):
                _download_files(active_client, spec, force=force, disable_progress=disable_progress)
            else:
                _download_file(active_client, spec, disable_progress=disable_progress)
            downloaded.append(name)
    finally:
        if owns_client:
            active_client.close()

    return downloaded, skipped


def prepare(
    snapshots: Sequence[str] | None = None,
    *,
    paths: PreparationPaths | None = None,
    force: bool = False,
    client: httpx.Client | None = None,
    disable_progress: bool | None = None,
) -> int:
    """Download upstream snapshots and return the CLI exit status."""
    try:
        download_snapshots(
            snapshots,
            paths=paths,
            force=force,
            client=client,
            disable_progress=disable_progress,
        )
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
    return 0
