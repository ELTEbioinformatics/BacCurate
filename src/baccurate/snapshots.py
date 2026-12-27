"""Registry of every upstream and derived snapshot and preparation paths."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType

from baccurate.paths import DEFAULT_TAXONOMY_DIR, RAW_DIR, SNAPSHOT_MANIFESTS_DIR, TAXA_YAML


@dataclass(frozen=True, slots=True)
class SnapshotSpec:
    """Fixed metadata for one upstream or derived snapshot."""

    key: str
    label: str
    provider: str
    url: str | None
    files: tuple[str, ...]
    manifest_file: str
    snapshot_id_prefix: str
    snapshot_as_of: date | None = None
    in_index_provenance: bool = True
    run_report_key: str | None = None
    run_report_order: int = 100
    in_taxonomy_dir: bool = False
    download_name: str | None = None
    download_url: str | None = None
    download_is_archive: bool = False

    @property
    def is_multi_file(self) -> bool:
        """Return whether this snapshot records multiple files in its manifest."""
        return len(self.files) > 1

    def manifest_path(self, manifests_dir: Path = SNAPSHOT_MANIFESTS_DIR) -> Path:
        """Return the manifest YAML path under manifests_dir."""
        return manifests_dir / self.manifest_file

    def file_paths(
        self,
        raw_dir: Path = RAW_DIR,
        taxonomy_dir: Path = DEFAULT_TAXONOMY_DIR,
    ) -> tuple[Path, ...]:
        """Return the local file paths for this snapshot."""
        base = taxonomy_dir if self.in_taxonomy_dir else raw_dir
        return tuple(base / relative_path for relative_path in self.files)


SNAPSHOTS: Mapping[str, SnapshotSpec] = MappingProxyType(
    {
        "biosample": SnapshotSpec(
            key="biosample",
            label="BioSample",
            provider="BacCurate",
            url=None,
            files=("biosamples.xml.gz",),
            manifest_file="biosample.yaml",
            snapshot_id_prefix="baccurate-biosample-subset",
        ),
        "biosample_dump": SnapshotSpec(
            key="biosample_dump",
            label="BioSample Dump",
            provider="NCBI BioSample",
            url="https://ftp.ncbi.nlm.nih.gov/biosample/",
            files=("biosample_set.xml.gz",),
            manifest_file="biosample_dump.yaml",
            snapshot_id_prefix="ncbi-biosample",
            download_name="biosample",
            download_url="https://ftp.ncbi.nlm.nih.gov/biosample/biosample_set.xml.gz",
        ),
        "taxonomy": SnapshotSpec(
            key="taxonomy",
            label="NCBI Taxonomy",
            provider="NCBI Taxonomy",
            url="https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/",
            files=("nodes.dmp", "names.dmp", "merged.dmp"),
            manifest_file="taxonomy.yaml",
            snapshot_id_prefix="ncbi-taxonomy",
            run_report_key="taxonomy",
            run_report_order=5,
            in_taxonomy_dir=True,
            download_url="https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdmp.zip",
            download_is_archive=True,
        ),
        "sra": SnapshotSpec(
            key="sra",
            label="SRA",
            provider="NCBI SRA",
            url="https://ftp.ncbi.nlm.nih.gov/sra/reports/Metadata/SRA_Accessions.tab",
            files=("SRA_Accessions.tab",),
            manifest_file="sra.yaml",
            snapshot_id_prefix="ncbi-sra-accessions",
            run_report_key="sra",
            run_report_order=0,
        ),
        "sra_metadata": SnapshotSpec(
            key="sra_metadata",
            label="SRA Metadata Archive",
            provider="NCBI SRA",
            url=(
                "https://ftp.ncbi.nlm.nih.gov/sra/reports/Metadata/"
                "NCBI_SRA_Metadata_Full_20260814.tar.gz"
            ),
            files=("NCBI_SRA_Metadata_Full_20260814.tar.gz",),
            manifest_file="sra_metadata.yaml",
            snapshot_id_prefix="ncbi-sra-metadata-full",
            snapshot_as_of=date(2026, 8, 14),
            run_report_key="sra_metadata",
            run_report_order=6,
        ),
        "genbank": SnapshotSpec(
            key="genbank",
            label="GenBank Assembly",
            provider="NCBI Assembly",
            url="https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/assembly_summary_genbank.txt",
            files=("assembly_summary_genbank.txt",),
            manifest_file="genbank_assembly.yaml",
            snapshot_id_prefix="ncbi-assembly-summary-genbank",
            run_report_key="genbank_assembly",
            run_report_order=1,
        ),
        "refseq": SnapshotSpec(
            key="refseq",
            label="RefSeq Assembly",
            provider="NCBI Assembly",
            url="https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/assembly_summary_refseq.txt",
            files=("assembly_summary_refseq.txt",),
            manifest_file="refseq_assembly.yaml",
            snapshot_id_prefix="ncbi-assembly-summary-refseq",
            run_report_key="refseq_assembly",
            run_report_order=2,
        ),
        "atb": SnapshotSpec(
            key="atb",
            label="AllTheBacteria",
            provider="AllTheBacteria",
            url="https://osf.io/download/699f15825f818865268accd2/",
            files=("atb_2025-05/species_calls.tsv.gz",),
            manifest_file="atb.yaml",
            snapshot_id_prefix="allthebacteria-species-calls",
            run_report_key="atb",
            run_report_order=4,
        ),
        "ani": SnapshotSpec(
            key="ani",
            label="NCBI ANI",
            provider="NCBI Assembly",
            url="https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/",
            files=(
                "ncbi_ani_2026-12-22/ANI_report_prokaryotes.txt",
                "ncbi_ani_2026-12-22/prokaryote_ANI_species_specific_threshold.txt",
            ),
            manifest_file="ncbi_ani.yaml",
            snapshot_id_prefix="ncbi-ani",
            run_report_key="ani",
            run_report_order=3,
        ),
        "bioproject": SnapshotSpec(
            key="bioproject",
            label="NCBI BioProject",
            provider="NCBI BioProject",
            url="https://ftp.ncbi.nlm.nih.gov/bioproject/",
            files=("bioproject.xml.gz",),
            manifest_file="bioproject.yaml",
            snapshot_id_prefix="ncbi-bioproject",
            in_index_provenance=False,
            download_url="https://ftp.ncbi.nlm.nih.gov/bioproject/bioproject.xml.gz",
        ),
    }
)

INDEX_MANIFEST_KEYS: tuple[str, ...] = tuple(
    key for key, spec in SNAPSHOTS.items() if spec.in_index_provenance
)
RUN_REPORT_INDEX_SNAPSHOTS: tuple[SnapshotSpec, ...] = tuple(
    sorted(
        (spec for spec in SNAPSHOTS.values() if spec.run_report_key is not None),
        key=lambda spec: spec.run_report_order,
    )
)
BULK_REPORT_KEYS: tuple[str, ...] = ("sra", "genbank", "refseq")
SRA_RUN_EXPERIMENTS_FILE = "sra_run_experiments.tsv.gz"


def manifest_path(key: str, manifests_dir: Path | None = None) -> Path:
    """Return the manifest YAML path for a registered snapshot."""
    directory = SNAPSHOT_MANIFESTS_DIR if manifests_dir is None else manifests_dir
    return SNAPSHOTS[key].manifest_path(directory)


@dataclass(frozen=True, slots=True)
class PreparationPaths:
    """Snapshot, intermediate, output, and manifest paths for preparation."""

    raw_dir: Path = RAW_DIR
    manifests_dir: Path = SNAPSHOT_MANIFESTS_DIR
    taxonomy_dir: Path = DEFAULT_TAXONOMY_DIR
    taxa_yaml: Path = TAXA_YAML
    index_provenance: Path | None = None
    log_dir: Path | None = None

    def snapshot_paths(self, key: str) -> tuple[Path, ...]:
        """Return all local file paths for a registered snapshot."""
        return SNAPSHOTS[key].file_paths(self.raw_dir, self.taxonomy_dir)

    def snapshot_path(self, key: str) -> Path:
        """Return the single local file path for a single-file snapshot."""
        paths = self.snapshot_paths(key)
        if len(paths) != 1:
            raise ValueError(f"snapshot {key!r} has {len(paths)} files; use snapshot_paths()")
        return paths[0]

    def manifest_path(self, key: str) -> Path:
        """Return the manifest YAML path for a registered snapshot."""
        return SNAPSHOTS[key].manifest_path(self.manifests_dir)

    @property
    def atb_metadata(self) -> Path:
        return self.raw_dir / "atb_2025-05.tsv.gz"

    @property
    def ani_species_table(self) -> Path:
        return self.raw_dir / "ncbi_ani_2026-12-22.tsv.gz"

    @property
    def id_lists_dir(self) -> Path:
        return self.raw_dir / "id_lists"

    @property
    def sequence_accessions_dir(self) -> Path:
        return self.raw_dir / "sequence_accessions"

    @property
    def sra_run_experiments(self) -> Path:
        return self.sequence_accessions_dir / SRA_RUN_EXPERIMENTS_FILE

    @property
    def sra_libraries(self) -> Path:
        return self.raw_dir / "sra_libraries.tsv.gz"

    @property
    def index_output(self) -> Path:
        return self.raw_dir / "biosample_index.tsv.gz"

    def bulk_report_snapshots(self) -> dict[str, Path]:
        return {key: self.snapshot_path(key) for key in BULK_REPORT_KEYS}

    def bulk_report_manifests(self) -> dict[str, Path]:
        return {key: self.manifest_path(key) for key in BULK_REPORT_KEYS}

    def index_manifests(self) -> dict[str, Path]:
        return {key: self.manifest_path(key) for key in INDEX_MANIFEST_KEYS}


DEFAULT_PREPARATION_PATHS = PreparationPaths()
