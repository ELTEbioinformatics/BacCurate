"""Write the machine-readable report for a BacCurate run."""

import csv
import importlib.metadata
import json
import os
import platform
import subprocess
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from time import monotonic
from typing import Literal

from baccurate import snapshots
from baccurate.adapters.llm.diagnostics import LLMObservability
from baccurate.extraction.extract import ExtractionReport
from baccurate.extraction.sra_runs import SRA_RUN_COLUMNS, SraRunCounts
from baccurate.extraction.taxon_assignment import (
    TAXON_COLUMNS,
    TaxonSource,
    require_columns,
    validate_taxon_values,
)
from baccurate.extraction.taxonomy import TaxonMatch
from baccurate.paths import (
    DEFAULT_BIOPROJECT_SNAPSHOT_PATH,
    REPO_ROOT,
)
from baccurate.provenance.extracted_metadata import (
    provenance_path_for,
    validate_extracted_metadata,
)
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import MultiFileSnapshotManifest, SnapshotManifest
from baccurate.run.outputs import RunOutputs
from baccurate.run.statistics import DatasetBuildProgress, DatasetBuildStatistics
from baccurate.snapshots import RUN_REPORT_INDEX_SNAPSHOTS
from baccurate.standardization.isolation_source_config import (
    IsolationSourceProvenance,
)
from baccurate.targets import TARGET_SPECS, StandardizationTarget
from baccurate.taxon_registry.registry import TaxonRegistry

# Snapshots that reach a run only through the prepared BioSample index.
INDEX_SNAPSHOT_MANIFESTS: Mapping[
    str, tuple[type[SnapshotManifest] | type[MultiFileSnapshotManifest], Path]
] = {
    spec.run_report_key: (
        MultiFileSnapshotManifest if spec.is_multi_file else SnapshotManifest,
        spec.manifest_path(),
    )
    for spec in RUN_REPORT_INDEX_SNAPSHOTS
    if spec.run_report_key is not None
}


def _local_timestamp() -> str:
    """Return the current local time as an ISO 8601 string with UTC offset."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class RunContext:
    """Sanitized request and runtime inputs captured at run start."""

    requested_taxa: tuple[str, ...]
    # These are standardization targets, not the taxa in the adjacent field.
    requested_standardization_targets: tuple[str, ...]
    extracted_metadata: Path
    options: Mapping[str, object]
    configuration_paths: tuple[Path, ...]
    skip_llm: bool
    model_identifiers: Mapping[str, str | None]
    trace_llm_calls: bool = False
    isolation_source_provenance: IsolationSourceProvenance | None = None


class RunStatus(StrEnum):
    """Persisted terminal and non-terminal run states."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class RunPhase(StrEnum):
    """Phases of a complete run."""

    STARTING = "starting"
    EXTRACTION = "extraction"
    DATASET_STREAMING = "dataset_streaming"
    COMPLETED = "completed"


class RunReport:
    """Write a run report to disk, updating it as the run progresses."""

    def __init__(
        self,
        outputs: RunOutputs,
        context: RunContext,
    ) -> None:
        self._path = outputs.run_report
        self._started_monotonic = monotonic()
        self._phase_started_monotonic = self._started_monotonic
        self._llm_observability = LLMObservability(
            context.model_identifiers,
            trace_enabled=context.trace_llm_calls,
        )
        self._llm_observability.start()
        self._phase_seconds: dict[str, float] = {}
        self._timings: dict[str, object] = {
            "total_seconds": 0.0,
            "phase_seconds": self._phase_seconds,
        }
        timestamp = _local_timestamp()
        self._document: dict[str, object] = {
            "schema_version": 11,
            "status": RunStatus.RUNNING.value,
            "phase": RunPhase.STARTING.value,
            "started_at": timestamp,
            "updated_at": timestamp,
            "finished_at": None,
            "error": None,
            "counters": {"processed": 0, "accepted": 0},
            "row_count": 0,
            "request": {
                "taxa": list(context.requested_taxa),
                "standardization_targets": list(context.requested_standardization_targets),
            },
            "outputs": {
                "dataset": str(outputs.dataset),
                "log": str(outputs.log),
                "run_report": str(outputs.run_report),
                "extracted_input": str(context.extracted_metadata),
                "isolation_source_reasoning": (
                    str(outputs.isolation_source_reasoning)
                    if outputs.isolation_source_reasoning is not None
                    else None
                ),
                "prompt_snapshot": (
                    str(outputs.prompt_snapshot) if outputs.prompt_snapshot is not None else None
                ),
                "location_review_worklist": (
                    str(outputs.location_review_worklist)
                    if outputs.location_review_worklist is not None
                    else None
                ),
            },
            "timings": self._timings,
            "llm": self._llm_observability.snapshot(),
            "runtime": {
                "baccurate_version": _baccurate_version(),
                "git_commit": _git_commit(),
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "options": dict(context.options),
                "configuration_sha256": _configuration_hashes(context.configuration_paths),
                "skip_llm": context.skip_llm,
                "model_identifiers": dict(context.model_identifiers),
            },
        }
        if outputs.prompt_snapshot is not None:
            self._document["prompt_artifact"] = {
                "path": str(outputs.prompt_snapshot),
                "sha256": sha256_file(outputs.prompt_snapshot),
            }
        self._update_provenance(_index_snapshot_provenance())
        if context.isolation_source_provenance is not None:
            self._update_provenance(
                {"isolation_source": _stable_json_value(context.isolation_source_provenance)}
            )
        self._write()

    def transition(self, phase: RunPhase) -> None:
        now = monotonic()
        self._record_phase_elapsed(now)
        self._phase_started_monotonic = now
        self._document["phase"] = phase.value
        self._document["updated_at"] = _local_timestamp()
        self._write()

    def record_performed_extraction(
        self,
        report: ExtractionReport,
        *,
        elapsed_seconds: float,
    ) -> None:
        """Record what a completed extraction produced."""
        self._update_provenance(
            _provenance_document(
                biosample_snapshot_id=report.biosample_snapshot_id,
                bioproject_snapshot_id=report.bioproject_snapshot_id,
                metadata_reference_date=report.metadata_reference_date,
            )
        )
        self._document["extraction"] = _extraction_document(
            mode="performed",
            snapshot_paths=report.snapshot_paths,
            extracted_metadata_path=report.extracted_metadata_path,
            elapsed_seconds=elapsed_seconds,
            extracted_record_count=report.extracted_record_count,
            dropped_unlisted_count=report.dropped_unlisted_count,
            taxon_assignment_counts=report.taxon_assignment_counts,
            sra_run_counts=report.sra_run_counts,
            selection_counts={
                "inspected_pairs": report.counters.inspected,
                "identified_pairs": report.counters.identified,
                "selected_pairs": report.counters.selected,
                "automatically_rejected_pairs": report.counters.automatically_rejected,
                "unreviewed_pairs": report.counters.unreviewed,
                "multiply_matched_pairs": report.counters.multiply_matched,
            },
            automatic_rejection_counts=report.automatic_rejection_counts,
            unreviewed_count=report.unreviewed_count,
            uncertain_count=report.uncertain_count,
            review_worklist_paths=report.review_worklist_paths,
            extracted_metadata_provenance_path=report.extracted_metadata_provenance_path,
        )
        self._document["updated_at"] = _local_timestamp()
        self._write()

    def begin_performed_extraction(
        self,
        *,
        biosample_input_path: Path,
        extracted_metadata_path: Path,
        biosample_manifest_path: Path,
        bioproject_input_path: Path = DEFAULT_BIOPROJECT_SNAPSHOT_PATH,
        bioproject_manifest_path: Path | None = None,
    ) -> None:
        """Record what is known before extraction starts."""
        biosample_manifest = SnapshotManifest.load(biosample_manifest_path)
        bioproject_manifest = SnapshotManifest.load(
            bioproject_manifest_path or snapshots.manifest_path("bioproject")
        )
        self._record_provenance(biosample_manifest, bioproject_manifest)
        self._document["extraction"] = _extraction_document(
            mode="performed",
            snapshot_paths=(biosample_input_path, bioproject_input_path),
            extracted_metadata_path=extracted_metadata_path,
            extracted_metadata_provenance_path=provenance_path_for(extracted_metadata_path),
        )
        self._document["updated_at"] = _local_timestamp()
        self._write()

    def record_reused_extraction(
        self,
        *,
        extracted_metadata_path: Path,
        taxon_registry: TaxonRegistry,
        biosample_manifest_path: Path,
        bioproject_manifest_path: Path | None = None,
    ) -> None:
        """Record what can be verified about a reused extracted TSV."""
        snapshot_pair = validate_extracted_metadata(
            extracted_metadata_path,
            biosample_manifest_path,
            bioproject_manifest_path or snapshots.manifest_path("bioproject"),
        )
        taxon_assignment_counts: Counter[tuple[TaxonSource, TaxonMatch]] = Counter()
        sra_run_counts = SraRunCounts()
        with extracted_metadata_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            require_columns(
                "Extracted metadata",
                reader.fieldnames,
                ("accession", "taxon_key", *SRA_RUN_COLUMNS, *TAXON_COLUMNS),
            )
            for row_number, record in enumerate(reader, start=1):
                record_id = (record.get("accession") or "").strip() or f"row {row_number}"
                source_and_match = validate_taxon_values(
                    record, taxon_registry, record_id=record_id
                )
                taxon_assignment_counts[source_and_match] += 1
                sra_run_counts.observe(record, record_id=record_id)
        biosample_manifest = snapshot_pair.biosample
        bioproject_manifest = snapshot_pair.bioproject
        manifests = (biosample_manifest, bioproject_manifest)
        self._record_provenance(biosample_manifest, bioproject_manifest)
        acquired_snapshot_files = tuple(manifest.file.name for manifest in manifests)
        self._document["extraction"] = _extraction_document(
            mode="reused",
            acquired_snapshot_files=acquired_snapshot_files,
            extracted_metadata_path=extracted_metadata_path,
            extracted_record_count=taxon_assignment_counts.total(),
            taxon_assignment_counts=taxon_assignment_counts,
            sra_run_counts=sra_run_counts,
            extracted_metadata_provenance_path=provenance_path_for(extracted_metadata_path),
        )
        self._document["updated_at"] = _local_timestamp()
        self._write()

    def _record_provenance(
        self,
        biosample_manifest: SnapshotManifest,
        bioproject_manifest: SnapshotManifest,
    ) -> None:
        self._update_provenance(
            _provenance_document(
                biosample_snapshot_id=biosample_manifest.snapshot_id,
                bioproject_snapshot_id=bioproject_manifest.snapshot_id,
                metadata_reference_date=biosample_manifest.metadata_reference_date,
            )
        )

    def _update_provenance(self, values: Mapping[str, object]) -> None:
        provenance = self._document.setdefault("provenance", {})
        if not isinstance(provenance, dict):
            raise TypeError("Run report provenance must be a mapping")
        provenance.update(values)

    def finish(
        self,
        status: RunStatus,
        *,
        error: BaseException | None = None,
        progress: DatasetBuildProgress,
        statistics: DatasetBuildStatistics | None = None,
    ) -> None:
        finished_monotonic = monotonic()
        self._record_phase_elapsed(finished_monotonic)
        self._timings["total_seconds"] = round(finished_monotonic - self._started_monotonic, 6)
        extraction = self._document.get("extraction")
        if self._document["phase"] == RunPhase.EXTRACTION.value and isinstance(extraction, dict):
            extraction["elapsed_seconds"] = self._phase_seconds.get(RunPhase.EXTRACTION.value, 0.0)
        timestamp = _local_timestamp()
        self._document["status"] = status.value
        self._document["updated_at"] = timestamp
        self._document["finished_at"] = timestamp
        self._document["counters"] = {
            "processed": progress.processed_rows,
            "accepted": progress.rows_written,
        }
        self._document["row_count"] = progress.rows_written
        if status is RunStatus.SUCCEEDED:
            self._document["phase"] = RunPhase.COMPLETED.value
        if error is not None:
            self._document["error"] = {
                "type": type(error).__name__,
                "message": _diagnostic_error_message(
                    error_type=type(error).__name__,
                    status=status,
                    phase=str(self._document["phase"]),
                ),
            }
        if statistics is not None:
            self._document["scientific"] = {
                TARGET_SPECS[target].published_key: _stable_json_value(target_statistics)
                for target, target_statistics in (
                    (StandardizationTarget.DATE, statistics.date),
                    (StandardizationTarget.LOCATION, statistics.location),
                    (StandardizationTarget.HOST, statistics.host),
                    (StandardizationTarget.ISOLATION_SOURCE, statistics.isolation_source),
                )
                if target_statistics is not None
            }
        self._document["llm"] = self._llm_observability.snapshot(_llm_cache_hits(statistics))
        try:
            self._write()
        finally:
            self._llm_observability.close()

    def _record_phase_elapsed(self, now: float) -> None:
        phase = str(self._document["phase"])
        elapsed = now - self._phase_started_monotonic
        self._phase_seconds[phase] = round(self._phase_seconds.get(phase, 0.0) + elapsed, 6)

    def _write(self) -> None:
        temporary = self._path.with_name(f".{self._path.name}.tmp")
        temporary.write_text(
            json.dumps(self._document, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self._path)


def _stable_json_value(value):
    """Convert build-statistics values to stable JSON primitives."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _stable_json_value(getattr(value, field.name)) for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            getattr(key, "value", str(key)): _stable_json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_stable_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return getattr(value, "value", value)


def _llm_cache_hits(statistics: DatasetBuildStatistics | None) -> dict[str, int]:
    """Report model-cache reuse. Only isolation source calls a model."""
    if statistics is None or statistics.isolation_source is None:
        return {}
    return {
        TARGET_SPECS[StandardizationTarget.ISOLATION_SOURCE].published_key: (
            statistics.isolation_source.aggregate.cache_hits
        )
    }


def _baccurate_version() -> str:
    try:
        return importlib.metadata.version("baccurate")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and len(commit) == 40 else None


def _configuration_hashes(paths: tuple[Path, ...]) -> dict[str, str | None]:
    hashes = {}
    for path in sorted(set(paths), key=str):
        try:
            hashes[str(path)] = sha256_file(path)
        except OSError:
            hashes[str(path)] = None
    return hashes


def _extraction_document(
    *,
    mode: Literal["performed", "reused"],
    extracted_metadata_path: Path,
    extracted_metadata_provenance_path: Path,
    snapshot_paths: tuple[Path, ...] | None = None,
    acquired_snapshot_files: tuple[str, ...] | None = None,
    elapsed_seconds: float = 0.0,
    extracted_record_count: int | None = None,
    dropped_unlisted_count: int | None = None,
    taxon_assignment_counts: Counter[tuple[TaxonSource, TaxonMatch]] | None = None,
    sra_run_counts: SraRunCounts | None = None,
    selection_counts: dict[str, int] | None = None,
    automatic_rejection_counts: dict[str, dict[str, int]] | None = None,
    unreviewed_count: int | None = None,
    uncertain_count: int | None = None,
    review_worklist_paths: Mapping[str, Path] | None = None,
) -> dict[str, object]:
    if mode not in ("performed", "reused"):
        raise ValueError(f"Unsupported extraction mode: {mode}")
    if (snapshot_paths is None) == (acquired_snapshot_files is None):
        raise ValueError("Exactly one of snapshot_paths or acquired_snapshot_files is required")
    if (mode == "performed") != (snapshot_paths is not None):
        raise ValueError(f"Extraction mode {mode} does not match its provenance input")
    document: dict[str, object] = {"mode": mode}
    if snapshot_paths is not None:
        document["snapshot_paths"] = [str(path) for path in snapshot_paths]
    else:
        document["acquired_snapshot_files"] = list(acquired_snapshot_files or ())
    document.update(
        {
            "extracted_metadata_path": str(extracted_metadata_path),
            "elapsed_seconds": elapsed_seconds,
            "extracted_record_count": extracted_record_count,
            "selection_counts": selection_counts,
            "automatic_rejection_counts": automatic_rejection_counts,
            "unreviewed_count": unreviewed_count,
            "uncertain_count": uncertain_count,
            "review_worklist_paths": {
                name: str(path) for name, path in sorted((review_worklist_paths or {}).items())
            },
            "extracted_metadata_provenance_path": str(extracted_metadata_provenance_path),
        }
    )
    if dropped_unlisted_count is not None:
        document["dropped_unlisted_count"] = dropped_unlisted_count
    if taxon_assignment_counts is not None:
        by_source = {
            source.value: {
                match.value: taxon_assignment_counts[source, match] for match in TaxonMatch
            }
            for source in TaxonSource
        }
        document["taxon_source_counts"] = {
            source: sum(counts.values()) for source, counts in by_source.items()
        }
        document["taxon_match_counts"] = {
            match.value: sum(counts[match.value] for counts in by_source.values())
            for match in TaxonMatch
        }
        document["taxon_source_match_counts"] = by_source
    if sra_run_counts is not None:
        document["sra_library_strategy_counts"] = _stable_json_value(
            sra_run_counts.biosamples_by_strategy
        )
        document["sra_platform_counts"] = _stable_json_value(sra_run_counts.biosamples_by_platform)
        document["sra_runs_with_unknown_value"] = {
            "library_strategy": sra_run_counts.unknown_strategy_runs,
            "platform": sra_run_counts.unknown_platform_runs,
        }
    return document


def _index_snapshot_provenance() -> dict[str, object]:
    provenance: dict[str, object] = {}
    for name, (manifest_type, path) in INDEX_SNAPSHOT_MANIFESTS.items():
        manifest = manifest_type.load(path)
        provenance[name] = {
            "snapshot_id": manifest.snapshot_id,
            "metadata_reference_date": manifest.metadata_reference_date.isoformat(),
        }
    return provenance


def _provenance_document(
    *,
    biosample_snapshot_id: str,
    bioproject_snapshot_id: str,
    metadata_reference_date: date,
) -> dict[str, object]:
    reference_date = metadata_reference_date.isoformat()
    return {
        "biosample": {
            "snapshot_id": biosample_snapshot_id,
            "metadata_reference_date": reference_date,
        },
        "bioproject": {"snapshot_id": bioproject_snapshot_id},
    }


def _diagnostic_error_message(*, error_type: str, status: RunStatus, phase: str) -> str:
    """Build a short failure summary from the exception type, without its message."""
    readable_phase = phase.replace("_", " ")
    return (
        f"{readable_phase.capitalize()} {status.value} with {error_type}; "
        "see the run log for details"
    )
