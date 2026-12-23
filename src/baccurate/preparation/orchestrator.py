"""Run the preparation steps in dependency order."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from baccurate.paths import (
    DEFAULT_ANI_MANIFEST_PATH,
    DEFAULT_ANI_REPORT_PATH,
    DEFAULT_ANI_SPECIES_TABLE,
    DEFAULT_ANI_THRESHOLDS_PATH,
    DEFAULT_ATB_MANIFEST_PATH,
    DEFAULT_ATB_METADATA,
    DEFAULT_ATB_SNAPSHOT_PATH,
    DEFAULT_BIOPROJECT_MANIFEST_PATH,
    DEFAULT_BIOPROJECT_SNAPSHOT_PATH,
    DEFAULT_BIOSAMPLE_DUMP_MANIFEST_PATH,
    DEFAULT_BIOSAMPLE_DUMP_PATH,
    DEFAULT_BIOSAMPLE_MANIFEST_PATH,
    DEFAULT_BIOSAMPLE_SNAPSHOT_PATH,
    DEFAULT_GENBANK_ASSEMBLY_MANIFEST_PATH,
    DEFAULT_GENBANK_ASSEMBLY_SNAPSHOT_PATH,
    DEFAULT_INDEX_TSV,
    DEFAULT_MERGED_DMP,
    DEFAULT_NAMES_DMP,
    DEFAULT_NODES_DMP,
    DEFAULT_REFSEQ_ASSEMBLY_MANIFEST_PATH,
    DEFAULT_REFSEQ_ASSEMBLY_SNAPSHOT_PATH,
    DEFAULT_SRA_MANIFEST_PATH,
    DEFAULT_SRA_SNAPSHOT_PATH,
    DEFAULT_TAXONOMY_MANIFEST_PATH,
    ID_LISTS_DIR,
    SEQUENCE_ACCESSIONS_DIR,
    TAXA_YAML,
)
from baccurate.preparation import (
    ani,
    atb,
    bioproject,
    biosample,
    biosample_index,
    sequence_accessions,
    taxonomy,
)
from baccurate.provenance.biosample_index import provenance_path_for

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
class PreparationPaths:
    """Snapshot, intermediate, output, and manifest paths for preparation."""

    atb_snapshot: Path = DEFAULT_ATB_SNAPSHOT_PATH
    atb_metadata: Path = DEFAULT_ATB_METADATA
    atb_manifest: Path = DEFAULT_ATB_MANIFEST_PATH
    ani_report: Path = DEFAULT_ANI_REPORT_PATH
    ani_thresholds: Path = DEFAULT_ANI_THRESHOLDS_PATH
    ani_species_table: Path = DEFAULT_ANI_SPECIES_TABLE
    ani_manifest: Path = DEFAULT_ANI_MANIFEST_PATH
    biosample_dump: Path = DEFAULT_BIOSAMPLE_DUMP_PATH
    biosample_subset: Path = DEFAULT_BIOSAMPLE_SNAPSHOT_PATH
    biosample_manifest: Path = DEFAULT_BIOSAMPLE_MANIFEST_PATH
    biosample_dump_manifest: Path = DEFAULT_BIOSAMPLE_DUMP_MANIFEST_PATH
    bioproject_snapshot: Path = DEFAULT_BIOPROJECT_SNAPSHOT_PATH
    bioproject_manifest: Path = DEFAULT_BIOPROJECT_MANIFEST_PATH
    taxonomy_manifest: Path = DEFAULT_TAXONOMY_MANIFEST_PATH
    nodes_dmp: Path = DEFAULT_NODES_DMP
    names_dmp: Path = DEFAULT_NAMES_DMP
    merged_dmp: Path = DEFAULT_MERGED_DMP
    id_lists_dir: Path = ID_LISTS_DIR
    sra_snapshot: Path = DEFAULT_SRA_SNAPSHOT_PATH
    sra_manifest: Path = DEFAULT_SRA_MANIFEST_PATH
    genbank_snapshot: Path = DEFAULT_GENBANK_ASSEMBLY_SNAPSHOT_PATH
    genbank_manifest: Path = DEFAULT_GENBANK_ASSEMBLY_MANIFEST_PATH
    refseq_snapshot: Path = DEFAULT_REFSEQ_ASSEMBLY_SNAPSHOT_PATH
    refseq_manifest: Path = DEFAULT_REFSEQ_ASSEMBLY_MANIFEST_PATH
    sequence_accessions_dir: Path = SEQUENCE_ACCESSIONS_DIR
    taxa_yaml: Path = TAXA_YAML
    index_output: Path = DEFAULT_INDEX_TSV
    index_provenance: Path | None = None
    log_dir: Path | None = None

    def bulk_report_snapshots(self) -> dict[str, Path]:
        return {
            "sra": self.sra_snapshot,
            "genbank": self.genbank_snapshot,
            "refseq": self.refseq_snapshot,
        }

    def bulk_report_manifests(self) -> dict[str, Path]:
        return {
            "sra": self.sra_manifest,
            "genbank": self.genbank_manifest,
            "refseq": self.refseq_manifest,
        }

    def index_manifests(self) -> dict[str, Path]:
        return {
            "biosample": self.biosample_manifest,
            "biosample_dump": self.biosample_dump_manifest,
            "taxonomy": self.taxonomy_manifest,
            **self.bulk_report_manifests(),
            "atb": self.atb_manifest,
            "ani": self.ani_manifest,
        }


DEFAULT_PATHS = PreparationPaths()


@dataclass(frozen=True, slots=True)
class _Step:
    required_files: tuple[Path, ...]
    produced_paths: tuple[Path, ...]
    run: Callable[[], int]


def _build_steps(paths: PreparationPaths, *, no_subset: bool) -> dict[str, _Step]:
    log_dir = paths.log_dir or paths.index_output.parent
    index_provenance = paths.index_provenance or provenance_path_for(paths.index_output)
    id_lists_summary = paths.id_lists_dir / "summary.tsv"
    bulk_snapshots = paths.bulk_report_snapshots()
    bulk_manifests = paths.bulk_report_manifests()
    index_manifests = paths.index_manifests()
    accession_outputs = tuple(
        paths.sequence_accessions_dir / filename
        for report in sequence_accessions.BULK_REPORTS.values()
        for filename in (
            (report.sequence_table[0], report.bioproject_table[0])
            if report.bioproject_table
            else (report.sequence_table[0],)
        )
    )
    index_intermediates = tuple(
        paths.sequence_accessions_dir / filename
        for filename, _ in biosample_index.SEQUENCE_ACCESSION_INTERMEDIATES
    )
    biosample_required = [paths.taxa_yaml, paths.biosample_dump, paths.nodes_dmp]
    biosample_produced = [id_lists_summary, paths.biosample_dump_manifest]
    if not no_subset:
        biosample_required.extend((paths.atb_metadata, paths.ani_species_table))
        biosample_produced.extend((paths.biosample_subset, paths.biosample_manifest))

    return {
        "taxonomy": _Step(
            required_files=(paths.nodes_dmp, paths.names_dmp, paths.merged_dmp),
            produced_paths=(paths.taxonomy_manifest,),
            run=lambda: taxonomy.prepare(
                nodes_dmp=paths.nodes_dmp,
                names_dmp=paths.names_dmp,
                merged_dmp=paths.merged_dmp,
                manifest_path=paths.taxonomy_manifest,
                log_dir=log_dir,
            ),
        ),
        "atb": _Step(
            required_files=(paths.atb_snapshot,),
            produced_paths=(paths.atb_metadata, paths.atb_manifest),
            run=lambda: atb.prepare(
                input_path=paths.atb_snapshot,
                output_path=paths.atb_metadata,
                manifest_path=paths.atb_manifest,
                log_dir=log_dir,
            ),
        ),
        "ani": _Step(
            required_files=(paths.ani_report, paths.ani_thresholds, paths.genbank_snapshot),
            produced_paths=(paths.ani_species_table, paths.ani_manifest),
            run=lambda: ani.prepare(
                report_path=paths.ani_report,
                thresholds_path=paths.ani_thresholds,
                assembly_summary_path=paths.genbank_snapshot,
                output_path=paths.ani_species_table,
                manifest_path=paths.ani_manifest,
                log_dir=log_dir,
            ),
        ),
        "biosample": _Step(
            required_files=tuple(biosample_required),
            produced_paths=tuple(biosample_produced),
            run=lambda: biosample.prepare(
                dump_path=paths.biosample_dump,
                ani_path=paths.ani_species_table,
                atb_path=paths.atb_metadata,
                nodes_dmp=paths.nodes_dmp,
                merged_dmp=paths.merged_dmp,
                id_lists_dir=paths.id_lists_dir,
                subset_path=None if no_subset else paths.biosample_subset,
                manifest_path=paths.biosample_manifest,
                dump_manifest_path=paths.biosample_dump_manifest,
                log_dir=log_dir,
                taxa_yaml_path=paths.taxa_yaml,
            ),
        ),
        "bioproject": _Step(
            required_files=(paths.bioproject_snapshot,),
            produced_paths=(paths.bioproject_manifest,),
            run=lambda: bioproject.prepare(
                snapshot_path=paths.bioproject_snapshot,
                manifest_path=paths.bioproject_manifest,
                log_dir=log_dir,
            ),
        ),
        "accessions": _Step(
            required_files=(
                paths.taxa_yaml,
                paths.atb_metadata,
                paths.ani_species_table,
                paths.nodes_dmp,
                id_lists_summary,
                *bulk_snapshots.values(),
            ),
            produced_paths=(*bulk_manifests.values(), *accession_outputs),
            run=lambda: sequence_accessions.prepare(
                snapshot_paths=bulk_snapshots,
                manifest_paths=bulk_manifests,
                id_lists_dir=paths.id_lists_dir,
                ani_path=paths.ani_species_table,
                atb_path=paths.atb_metadata,
                nodes_dmp=paths.nodes_dmp,
                merged_dmp=paths.merged_dmp,
                output_dir=paths.sequence_accessions_dir,
                log_dir=log_dir,
                taxa_yaml_path=paths.taxa_yaml,
            ),
        ),
        "index": _Step(
            required_files=(
                paths.taxa_yaml,
                paths.atb_metadata,
                paths.ani_species_table,
                paths.nodes_dmp,
                id_lists_summary,
                *index_manifests.values(),
                *index_intermediates,
            ),
            produced_paths=(paths.index_output, index_provenance),
            run=lambda: biosample_index.prepare(
                id_lists_dir=paths.id_lists_dir,
                ani_path=paths.ani_species_table,
                atb_path=paths.atb_metadata,
                nodes_dmp=paths.nodes_dmp,
                merged_dmp=paths.merged_dmp,
                sequence_accessions_dir=paths.sequence_accessions_dir,
                output_path=paths.index_output,
                manifest_paths=index_manifests,
                taxa_yaml_path=paths.taxa_yaml,
                provenance_path=index_provenance,
                log_dir=log_dir,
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
    active_paths = DEFAULT_PATHS if paths is None else paths
    steps = _build_steps(active_paths, no_subset=no_subset)
    missing = _missing_prerequisites(selected_steps, steps)
    if missing:
        for step_name, path in missing:
            print(f"error: missing prerequisite for {step_name}: {path}", file=sys.stderr)
        return 1
    for step_name in selected_steps:
        exit_code = steps[step_name].run()
        if exit_code != 0:
            return exit_code
    return 0
