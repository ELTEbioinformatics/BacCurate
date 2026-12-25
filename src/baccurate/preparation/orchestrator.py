"""Run the preparation steps in dependency order."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from baccurate import snapshots
from baccurate.preparation import (
    ani,
    atb,
    biosample,
    biosample_index,
    sequence_accessions,
)
from baccurate.preparation.record_snapshot import record_snapshot
from baccurate.preparation.scope import ScopeInputs
from baccurate.preparation.step import run_step
from baccurate.provenance.biosample_index import provenance_path_for
from baccurate.snapshots import SNAPSHOTS, PreparationPaths

STEPS: tuple[str, ...] = (
    "taxonomy",
    "atb",
    "ani",
    "biosample",
    "bioproject",
    "accessions",
    "index",
)


@dataclass(frozen=True, slots=True)
class _Step:
    required_files: tuple[Path, ...]
    produced_paths: tuple[Path, ...]
    run: Callable[[], None]


def _build_steps(paths: PreparationPaths, *, no_subset: bool) -> dict[str, _Step]:
    nodes_dmp, names_dmp, merged_dmp = paths.snapshot_paths("taxonomy")
    ani_report, ani_thresholds = paths.snapshot_paths("ani")
    atb_snapshot = paths.snapshot_path("atb")
    biosample_dump = paths.snapshot_path("biosample_dump")
    biosample_subset = paths.snapshot_path("biosample")
    bioproject_snapshot = paths.snapshot_path("bioproject")
    genbank_snapshot = paths.snapshot_path("genbank")

    taxonomy_manifest = paths.manifest_path("taxonomy")
    atb_manifest = paths.manifest_path("atb")
    ani_manifest = paths.manifest_path("ani")
    biosample_manifest = paths.manifest_path("biosample")
    biosample_dump_manifest = paths.manifest_path("biosample_dump")
    bioproject_manifest = paths.manifest_path("bioproject")

    scope_inputs = ScopeInputs(
        ani_path=paths.ani_species_table,
        atb_path=paths.atb_metadata,
        nodes_dmp=nodes_dmp,
        merged_dmp=merged_dmp,
        taxa_yaml_path=paths.taxa_yaml,
    )
    index_provenance = paths.index_provenance or provenance_path_for(paths.index_output)
    id_lists_summary = paths.id_lists_dir / "summary.tsv"
    bulk_snapshots = paths.bulk_report_snapshots()
    bulk_manifests = paths.bulk_report_manifests()
    index_manifests = paths.index_manifests()
    sequence_accession_intermediates = tuple(
        paths.sequence_accessions_dir / filename
        for filename, _ in biosample_index.SEQUENCE_ACCESSION_INTERMEDIATES
    )
    biosample_required = [paths.taxa_yaml, biosample_dump, nodes_dmp]
    biosample_produced = [id_lists_summary, biosample_dump_manifest]
    if not no_subset:
        biosample_required.extend((paths.atb_metadata, paths.ani_species_table))
        biosample_produced.extend((biosample_subset, biosample_manifest))

    return {
        "taxonomy": _Step(
            required_files=(nodes_dmp, names_dmp, merged_dmp),
            produced_paths=(taxonomy_manifest,),
            run=lambda: record_snapshot(
                paths=(nodes_dmp, names_dmp, merged_dmp),
                manifest_path=taxonomy_manifest,
                spec=SNAPSHOTS["taxonomy"],
            ),
        ),
        "atb": _Step(
            required_files=(atb_snapshot,),
            produced_paths=(paths.atb_metadata, atb_manifest),
            run=lambda: atb.build(
                input_path=atb_snapshot,
                output_path=paths.atb_metadata,
                manifest_path=atb_manifest,
            ),
        ),
        "ani": _Step(
            required_files=(ani_report, ani_thresholds, genbank_snapshot),
            produced_paths=(paths.ani_species_table, ani_manifest),
            run=lambda: ani.build(
                report_path=ani_report,
                thresholds_path=ani_thresholds,
                assembly_summary_path=genbank_snapshot,
                output_path=paths.ani_species_table,
                manifest_path=ani_manifest,
            ),
        ),
        "biosample": _Step(
            required_files=tuple(biosample_required),
            produced_paths=tuple(biosample_produced),
            run=lambda: biosample.build(
                dump_path=biosample_dump,
                scope_inputs=scope_inputs,
                id_lists_dir=paths.id_lists_dir,
                subset_path=None if no_subset else biosample_subset,
                manifest_path=biosample_manifest,
                dump_manifest_path=biosample_dump_manifest,
            ),
        ),
        "bioproject": _Step(
            required_files=(bioproject_snapshot,),
            produced_paths=(bioproject_manifest,),
            run=lambda: record_snapshot(
                paths=(bioproject_snapshot,),
                manifest_path=bioproject_manifest,
                spec=SNAPSHOTS["bioproject"],
            ),
        ),
        "accessions": _Step(
            required_files=(
                paths.taxa_yaml,
                paths.atb_metadata,
                paths.ani_species_table,
                nodes_dmp,
                id_lists_summary,
                *bulk_snapshots.values(),
            ),
            produced_paths=(*bulk_manifests.values(), *sequence_accession_intermediates),
            run=lambda: sequence_accessions.build(
                snapshot_paths=bulk_snapshots,
                manifest_paths=bulk_manifests,
                id_lists_dir=paths.id_lists_dir,
                scope_inputs=scope_inputs,
                output_dir=paths.sequence_accessions_dir,
            ),
        ),
        "index": _Step(
            required_files=(
                paths.taxa_yaml,
                paths.atb_metadata,
                paths.ani_species_table,
                nodes_dmp,
                id_lists_summary,
                *index_manifests.values(),
                *sequence_accession_intermediates,
            ),
            produced_paths=(paths.index_output, index_provenance),
            run=lambda: biosample_index.build(
                id_lists_dir=paths.id_lists_dir,
                scope_inputs=scope_inputs,
                sequence_accessions_dir=paths.sequence_accessions_dir,
                output_path=paths.index_output,
                manifest_paths=index_manifests,
                provenance_path=index_provenance,
            ),
        ),
    }


def resolve_steps(
    from_step: str = STEPS[0],
    to_step: str = STEPS[-1],
) -> tuple[str, ...]:
    """Return the inclusive step slice from from_step to to_step."""
    for step_name in (from_step, to_step):
        if step_name not in STEPS:
            raise ValueError(f"unknown step {step_name!r}; expected one of {', '.join(STEPS)}")
    start = STEPS.index(from_step)
    stop = STEPS.index(to_step)
    if start > stop:
        raise ValueError(f"--from {from_step!r} comes after --to {to_step!r}")
    return STEPS[start : stop + 1]


def _missing_prerequisites(
    selected_steps: Sequence[str],
    steps: Mapping[str, _Step],
) -> list[tuple[str, Path]]:
    produced: set[Path] = set()
    reported: set[Path] = set()
    missing: list[tuple[str, Path]] = []
    for step_name in selected_steps:
        step = steps[step_name]
        for path in step.required_files:
            if path not in produced and path not in reported and not path.is_file():
                missing.append((step_name, path))
                reported.add(path)
        produced.update(step.produced_paths)
    return missing


def prepare_all(
    *,
    paths: PreparationPaths | None = None,
    from_step: str = STEPS[0],
    to_step: str = STEPS[-1],
    no_subset: bool = False,
) -> int:
    selected_steps = resolve_steps(from_step, to_step)
    active_paths = snapshots.DEFAULT_PREPARATION_PATHS if paths is None else paths
    steps = _build_steps(active_paths, no_subset=no_subset)
    missing = _missing_prerequisites(selected_steps, steps)
    if missing:
        for step_name, path in missing:
            print(f"error: missing prerequisite for {step_name}: {path}", file=sys.stderr)
        return 1
    log_dir = active_paths.log_dir or active_paths.index_output.parent
    for step_name in selected_steps:
        exit_code = run_step(log_dir / f"prepare_{step_name}.log", steps[step_name].run)
        if exit_code != 0:
            return exit_code
    return 0
