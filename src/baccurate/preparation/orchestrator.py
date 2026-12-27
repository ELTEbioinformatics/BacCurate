"""Run the preparation steps in dependency order."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from baccurate import snapshots
from baccurate.preparation import (
    ani,
    atb,
    biosample,
    biosample_index,
    sequence_accessions,
    sra_libraries,
)
from baccurate.preparation.record_snapshot import record_snapshot
from baccurate.preparation.scope import ScopeInputs
from baccurate.preparation.step import run_step
from baccurate.provenance.biosample_index import provenance_path_for
from baccurate.snapshots import SNAPSHOTS, PreparationPaths


@dataclass(frozen=True, slots=True)
class StepSpec:
    """CLI metadata and behavioral flags for one preparation step."""

    name: str
    help: str
    description: str
    retrieved_on_help: str | None = None
    accepts_no_subset: bool = False
    accepts_reports: bool = False


STEP_SPECS: tuple[StepSpec, ...] = (
    StepSpec(
        name="taxonomy",
        help="record the NCBI Taxonomy dump files in a snapshot manifest",
        description=(
            "Hash nodes.dmp, names.dmp, and merged.dmp from the NCBI Taxonomy dump and write "
            "their multi-file snapshot manifest."
        ),
        retrieved_on_help=(
            "YYYY-MM-DD; defaults to the latest UTC modification date across the .dmp files"
        ),
    ),
    StepSpec(
        name="atb",
        help="build the ATB metadata table and its snapshot manifest",
        description=(
            "Normalize the AllTheBacteria species calls into the ATB metadata table and write "
            "its snapshot manifest."
        ),
        retrieved_on_help="YYYY-MM-DD; defaults to the snapshot's UTC modification date",
    ),
    StepSpec(
        name="ani",
        help="build the ANI species table and its snapshot manifest",
        description=(
            "Build the accepted ANI species table from NCBI's ANI report and GenBank assembly "
            "summary, and write the ANI snapshot manifest."
        ),
        retrieved_on_help=(
            "YYYY-MM-DD; defaults to the latest UTC modification date across the ANI files"
        ),
    ),
    StepSpec(
        name="biosample",
        help="split the BioSample dump into ID lists and a filtered subset",
        description=(
            "Write per-taxon-key ID lists and a filtered subset XML from the BioSample dump, and "
            "write snapshot manifests for the dump and subset. The subset keeps records with a "
            "BioSample taxon, a registered ANI species, or a registered AllTheBacteria species "
            "call."
        ),
        retrieved_on_help="YYYY-MM-DD; defaults to the dump's UTC modification date",
        accepts_no_subset=True,
    ),
    StepSpec(
        name="bioproject",
        help="record the NCBI BioProject XML snapshot in a snapshot manifest",
        description="Hash the NCBI BioProject XML snapshot and write its snapshot manifest.",
        retrieved_on_help="YYYY-MM-DD; defaults to the snapshot's UTC modification date",
    ),
    StepSpec(
        name="accessions",
        help="filter the SRA, GenBank, and RefSeq bulk reports to in-scope BioSamples",
        description=(
            "Write sequence-accession, BioProject, and SRA run-experiment intermediates and a "
            "snapshot manifest for each selected bulk report, keeping BioSamples in an ID list or "
            "with a registered ANI species or AllTheBacteria species call."
        ),
        accepts_reports=True,
    ),
    StepSpec(
        name="sra-libraries",
        help="extract the library strategy, source, and platform of each SRA run",
        description=(
            "Read NCBI's full SRA metadata archive and write the library strategy, library source, "
            "and platform of each public SRA run of an in-scope BioSample, and a snapshot manifest "
            "for the archive."
        ),
        retrieved_on_help="YYYY-MM-DD; defaults to the archive's UTC modification date",
    ),
    StepSpec(
        name="index",
        help="assemble the BioSample index",
        description=(
            "Join ID lists, ANI species, AllTheBacteria species calls, sequence-accession "
            "intermediates, and SRA library fields into one row per BioSample."
        ),
    ),
)

STEPS: tuple[str, ...] = tuple(spec.name for spec in STEP_SPECS)


@dataclass(frozen=True, slots=True)
class _Step:
    required_files: tuple[Path, ...]
    produced_paths: tuple[Path, ...]
    run: Callable[[], None]


def _build_steps(
    paths: PreparationPaths,
    *,
    no_subset: bool = False,
    retrieved_on: date | None = None,
    reports: Sequence[str] | None = None,
) -> dict[str, _Step]:
    nodes_dmp, names_dmp, merged_dmp = paths.snapshot_paths("taxonomy")
    ani_report, ani_thresholds = paths.snapshot_paths("ani")
    atb_snapshot = paths.snapshot_path("atb")
    biosample_dump = paths.snapshot_path("biosample_dump")
    biosample_subset = paths.snapshot_path("biosample")
    bioproject_snapshot = paths.snapshot_path("bioproject")
    sra_metadata_archive = paths.snapshot_path("sra_metadata")
    genbank_snapshot = paths.snapshot_path("genbank")

    taxonomy_manifest = paths.manifest_path("taxonomy")
    atb_manifest = paths.manifest_path("atb")
    ani_manifest = paths.manifest_path("ani")
    biosample_manifest = paths.manifest_path("biosample")
    biosample_dump_manifest = paths.manifest_path("biosample_dump")
    bioproject_manifest = paths.manifest_path("bioproject")
    sra_metadata_manifest = paths.manifest_path("sra_metadata")

    scope_inputs = ScopeInputs(
        ani_path=paths.ani_species_table,
        atb_path=paths.atb_metadata,
        nodes_dmp=nodes_dmp,
        merged_dmp=merged_dmp,
        taxa_yaml_path=paths.taxa_yaml,
    )
    index_provenance = paths.index_provenance or provenance_path_for(paths.index_output)
    id_lists_summary = paths.id_lists_dir / "summary.tsv"
    all_bulk_snapshots = paths.bulk_report_snapshots()
    all_bulk_manifests = paths.bulk_report_manifests()
    selected_reports = tuple(all_bulk_snapshots) if reports is None else tuple(reports)
    bulk_snapshots = {key: all_bulk_snapshots[key] for key in selected_reports}
    bulk_manifests = {key: all_bulk_manifests[key] for key in selected_reports}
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
                retrieved_on=retrieved_on,
            ),
        ),
        "atb": _Step(
            required_files=(atb_snapshot,),
            produced_paths=(paths.atb_metadata, atb_manifest),
            run=lambda: atb.build(
                input_path=atb_snapshot,
                output_path=paths.atb_metadata,
                manifest_path=atb_manifest,
                retrieved_on=retrieved_on,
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
                retrieved_on=retrieved_on,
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
                retrieved_on=retrieved_on,
            ),
        ),
        "bioproject": _Step(
            required_files=(bioproject_snapshot,),
            produced_paths=(bioproject_manifest,),
            run=lambda: record_snapshot(
                paths=(bioproject_snapshot,),
                manifest_path=bioproject_manifest,
                spec=SNAPSHOTS["bioproject"],
                retrieved_on=retrieved_on,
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
            produced_paths=(
                *bulk_manifests.values(),
                *sequence_accession_intermediates,
                paths.sra_run_experiments,
            ),
            run=lambda: sequence_accessions.build(
                snapshot_paths=bulk_snapshots,
                manifest_paths=bulk_manifests,
                id_lists_dir=paths.id_lists_dir,
                scope_inputs=scope_inputs,
                output_dir=paths.sequence_accessions_dir,
            ),
        ),
        "sra-libraries": _Step(
            required_files=(sra_metadata_archive, paths.sra_run_experiments),
            produced_paths=(paths.sra_libraries, sra_metadata_manifest),
            run=lambda: sra_libraries.build(
                archive_path=sra_metadata_archive,
                run_experiments_path=paths.sra_run_experiments,
                output_path=paths.sra_libraries,
                manifest_path=sra_metadata_manifest,
                retrieved_on=retrieved_on,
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
                paths.sra_libraries,
            ),
            produced_paths=(paths.index_output, index_provenance),
            run=lambda: biosample_index.build(
                id_lists_dir=paths.id_lists_dir,
                scope_inputs=scope_inputs,
                sequence_accessions_dir=paths.sequence_accessions_dir,
                sra_libraries_path=paths.sra_libraries,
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


def prepare_step(
    step_name: str,
    *,
    paths: PreparationPaths | None = None,
    no_subset: bool = False,
    retrieved_on: date | None = None,
    reports: Sequence[str] | None = None,
) -> int:
    if step_name not in STEPS:
        raise ValueError(f"unknown step {step_name!r}; expected one of {', '.join(STEPS)}")
    active_paths = snapshots.DEFAULT_PREPARATION_PATHS if paths is None else paths
    steps = _build_steps(
        active_paths,
        no_subset=no_subset,
        retrieved_on=retrieved_on,
        reports=reports,
    )
    log_dir = active_paths.log_dir or active_paths.index_output.parent
    return run_step(log_dir / f"prepare_{step_name}.log", steps[step_name].run)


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
