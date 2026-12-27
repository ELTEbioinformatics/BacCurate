from __future__ import annotations

import csv
import gzip
import hashlib
import shutil
from collections import Counter
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from baccurate.preparation import ani, biosample_index
from baccurate.preparation.cli import main
from baccurate.preparation.scope import ScopeInputs
from baccurate.provenance.biosample_index import (
    BiosampleIndexInputs,
    BiosampleIndexOutput,
    BiosampleIndexProvenance,
    FileDigest,
    ManifestRecord,
    provenance_path_for,
)
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import (
    MultiFileSnapshotManifest,
    SnapshotFile,
    SnapshotManifest,
)
from baccurate.snapshots import INDEX_MANIFEST_KEYS, SNAPSHOTS, PreparationPaths
from baccurate.taxon_registry.registry import load_taxon_registry
from tests.conftest import create_taxonomy_dumps

if TYPE_CHECKING:
    from tests.conftest import StandardizationFixtureResources

_MANIFEST_DATES = {
    "biosample": date(2026, 7, 9),
    "biosample_dump": date(2026, 7, 9),
    "taxonomy": date(2026, 7, 9),
    "sra": date(2026, 7, 10),
    "sra_metadata": date(2026, 8, 14),
    "genbank": date(2026, 7, 10),
    "refseq": date(2026, 7, 10),
    "atb": date(2025, 5, 1),
    "ani": date(2026, 12, 22),
}
_PREDATING_BIOSAMPLE = _MANIFEST_DATES["biosample"] - timedelta(days=1)


@pytest.fixture
def setup_inputs(
    tmp_path: Path,
    write_tsv: Callable[[Path, list[list[str]]], Path],
    standardization_fixture_resources: StandardizationFixtureResources,
) -> Callable[..., PreparationPaths]:
    def build(
        *,
        biosample_derived_from: str | None = "test-biosample_dump",
        taxa_yaml_path: Path | None = None,
        **manifest_dates: date,
    ) -> PreparationPaths:
        if taxa_yaml_path is None:
            taxa_yaml_path = tmp_path / "taxa.yaml"
            shutil.copyfile(standardization_fixture_resources.taxon_registry, taxa_yaml_path)
        paths = PreparationPaths(
            raw_dir=tmp_path / "raw",
            manifests_dir=tmp_path / "manifests",
            taxonomy_dir=tmp_path / "taxonomy",
            taxa_yaml=taxa_yaml_path,
        )
        taxon_keys = load_taxon_registry(taxa_yaml_path).taxon_keys
        write_tsv(
            paths.id_lists_dir / "summary.tsv", [["taxon_key"], *([key] for key in taxon_keys)]
        )
        write_tsv(paths.id_lists_dir / "abaumannii.tsv", [["accession", "taxid", "organism"]])
        write_tsv(
            paths.id_lists_dir / "ecoli.tsv",
            [
                ["accession", "taxid", "organism"],
                *(
                    [accession, "562", "Escherichia coli"]
                    for accession in (
                        "SAMN_NCBI_ONLY",
                        "SAMN_BOTH_REG",
                        "SAMN_BOTH_OUT",
                        "SAMN_BOTH_UNKNOWN",
                    )
                ),
            ],
        )
        write_tsv(
            paths.atb_metadata,
            [
                ["accession", "atb_species", "atb_hq"],
                ["SAMN_BOTH_REG", "Escherichia coli", "true"],
                ["SAMN_BOTH_OUT", "Salmonella enterica", "false"],
                ["SAMN_BOTH_UNKNOWN", "NA", "false"],
                ["SAMN_ATB_ONLY_REG", "Acinetobacter baumannii", "true"],
                ["SAMN_ATB_ONLY_UNREG", "Salmonella enterica", "true"],
                ["SAMN_ANI_ONLY", "Salmonella enterica", "true"],
            ],
        )
        write_tsv(
            paths.ani_species_table,
            [
                list(ani.ANI_SPECIES_COLUMNS),
                ["SAMN_ANI_ONLY", "GCA_2.1", "623", "Shigella flexneri", "98.5"],
                ["SAMN_ANI_UNREG", "GCA_3.1", "28901", "Salmonella enterica", "99"],
                ["SAMN_ATB_ONLY_REG", "GCA_4.1", "28901", "Salmonella enterica", "99"],
            ],
        )
        create_taxonomy_dumps(paths.taxonomy_dir)

        paths.sequence_accessions_dir.mkdir(parents=True, exist_ok=True)
        sequence_rows = {
            "sra_runs.tsv.gz": [
                ["SAMN_ANI_ONLY", "SRR3,SRR4"],
                ["SAMN_BOTH_OUT", "SRR5"],
                ["SAMN_BOTH_REG", "SRR1,SRR2"],
            ],
            "sra_bioprojects.tsv.gz": [["SAMN_BOTH_REG", "PRJNA1"]],
        }
        for filename, column in biosample_index.SEQUENCE_ACCESSION_INTERMEDIATES:
            write_tsv(
                paths.sequence_accessions_dir / filename,
                [["accession", column], *sequence_rows.get(filename, [])],
            )

        write_tsv(
            paths.sra_libraries,
            [
                ["sra_run_accession", "library_strategy", "library_source", "platform"],
                ["SRR1", "WGS", "GENOMIC", "OXFORD_NANOPORE"],
                ["SRR2", "RNA-Seq", "TRANSCRIPTOMIC", "ILLUMINA"],
                ["SRR3", "WGS", "GENOMIC", "ILLUMINA"],
                ["SRR4", "WGS", "GENOMIC", "ILLUMINA"],
                ["SRR5", "unknown", "unknown", "unknown"],
            ],
        )

        paths.manifests_dir.mkdir(parents=True, exist_ok=True)
        for role, retrieved_on in (_MANIFEST_DATES | manifest_dates).items():
            fields = {
                "snapshot_id": f"test-{role}",
                "provider": "test",
                "retrieved_on": retrieved_on,
            }
            file = SnapshotFile(name=f"{role}.dat", sha256="0" * 64)
            manifest = (
                MultiFileSnapshotManifest(**fields, files=(file,))
                if SNAPSHOTS[role].is_multi_file
                else SnapshotManifest(
                    **fields,
                    file=file,
                    derived_from=biosample_derived_from if role == "biosample" else None,
                )
            )
            manifest.write(paths.manifest_path(role))

        return paths

    return build


def test_cli_unifies_taxonomy_and_registered_genome_results(
    setup_inputs: Callable[..., PreparationPaths],
    root_args: Callable[[PreparationPaths], list[str]],
) -> None:
    paths = setup_inputs()
    paths.index_output.write_bytes(b"previous")

    assert main(["index", *root_args(paths)]) == 0

    assert provenance_path_for(paths.index_output).is_file()
    assert (paths.raw_dir / "prepare_index.log").is_file()
    with gzip.open(paths.index_output, "rt", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    columns = biosample_index.COLUMNS
    assert list(rows[0]) == columns
    ecoli = {"taxon_biosample": "ecoli", "taxid": "562", "organism_value": "Escherichia coli"}
    in_atb = {"in_atb": "true"}
    expected = {
        "SAMN_ANI_ONLY": in_atb
        | {
            "ani_species": "Shigella flexneri",
            "ani_taxid": "623",
            "atb_species": "Salmonella enterica",
            "atb_hq": "true",
            "sra_run_accessions": "SRR3,SRR4",
            "sra_library_strategies": "WGS,WGS",
            "sra_platforms": "ILLUMINA,ILLUMINA",
        },
        "SAMN_NCBI_ONLY": ecoli | {"in_atb": "false"},
        "SAMN_BOTH_REG": ecoli
        | in_atb
        | {
            "atb_species": "Escherichia coli",
            "atb_hq": "true",
            "sra_run_accessions": "SRR1,SRR2",
            "sra_library_strategies": "WGS,RNA-Seq",
            "sra_platforms": "OXFORD_NANOPORE,ILLUMINA",
            "sra_bioproject_accessions": "PRJNA1",
        },
        "SAMN_BOTH_OUT": ecoli
        | in_atb
        | {
            "atb_species": "Salmonella enterica",
            "atb_hq": "false",
            "sra_run_accessions": "SRR5",
            "sra_library_strategies": "unknown",
            "sra_platforms": "unknown",
        },
        "SAMN_BOTH_UNKNOWN": ecoli | in_atb | {"atb_hq": "false"},
        "SAMN_ATB_ONLY_REG": in_atb
        | {
            "ani_species": "Salmonella enterica",
            "ani_taxid": "28901",
            "atb_species": "Acinetobacter baumannii",
            "atb_hq": "true",
        },
    }
    assert {row["accession"]: row for row in rows} == {
        accession: dict.fromkeys(columns, "NA") | {"accession": accession} | fields
        for accession, fields in expected.items()
    }


@pytest.mark.parametrize(
    ("setup", "expected_log"),
    [
        ({"sra": _PREDATING_BIOSAMPLE}, "predates BioSample"),
        ({"biosample_derived_from": None}, "does not match BioSample Dump"),
        (
            {"biosample_dump": _PREDATING_BIOSAMPLE},
            "does not match BioSample metadata reference date",
        ),
    ],
)
def test_cli_keeps_the_previous_index_when_manifests_disagree(
    setup_inputs: Callable[..., PreparationPaths],
    root_args: Callable[[PreparationPaths], list[str]],
    setup: dict[str, Any],
    expected_log: str,
) -> None:
    paths = setup_inputs(**setup)
    paths.index_output.write_bytes(b"previous")

    assert main(["index", *root_args(paths)]) == 1

    assert paths.index_output.read_bytes() == b"previous"
    assert expected_log in (paths.raw_dir / "prepare_index.log").read_text(encoding="utf-8")


def test_cli_rejects_an_indexed_run_that_the_library_table_lacks(
    setup_inputs: Callable[..., PreparationPaths],
    root_args: Callable[[PreparationPaths], list[str]],
    write_tsv: Callable[[Path, list[list[str]]], Path],
) -> None:
    paths = setup_inputs()
    write_tsv(
        paths.sequence_accessions_dir / "sra_runs.tsv.gz",
        [["accession", "sra_run_accessions"], ["SAMN_BOTH_REG", "SRR1,SRR_ABSENT"]],
    )

    assert main(["index", *root_args(paths)]) == 1

    assert not paths.index_output.exists()
    log_text = (paths.raw_dir / "prepare_index.log").read_text(encoding="utf-8")
    assert "SRR_ABSENT" in log_text
    assert str(paths.sra_libraries) in log_text


def test_cli_reports_missing_prerequisites_together(
    setup_inputs: Callable[..., PreparationPaths],
    root_args: Callable[[PreparationPaths], list[str]],
) -> None:
    paths = setup_inputs()
    nodes_dmp, _, _ = paths.snapshot_paths("taxonomy")
    missing = [
        paths.taxa_yaml,
        paths.ani_species_table,
        paths.atb_metadata,
        nodes_dmp,
        paths.id_lists_dir / "summary.tsv",
        *paths.index_manifests().values(),
        *paths.sequence_accessions_dir.iterdir(),
        paths.sra_libraries,
    ]
    for path in missing:
        path.unlink()

    assert main(["index", *root_args(paths)]) == 1

    log_text = (paths.raw_dir / "prepare_index.log").read_text(encoding="utf-8")
    reported = log_text.partition("missing prerequisites: ")[2].strip().split(", ")
    assert sorted(reported) == sorted(map(str, missing))


def test_cli_logs_input_digests_and_writes_portable_provenance(
    setup_inputs: Callable[..., PreparationPaths],
    root_args: Callable[[PreparationPaths], list[str]],
) -> None:
    paths = setup_inputs()

    assert main(["index", *root_args(paths)]) == 0

    def digest(path: Path, name: str | None = None) -> FileDigest:
        return FileDigest(name=path.name if name is None else name, sha256=sha256_file(path))

    nodes_dmp, _, merged_dmp = paths.snapshot_paths("taxonomy")
    provenance = BiosampleIndexProvenance.load(provenance_path_for(paths.index_output))
    assert provenance == BiosampleIndexProvenance(
        biosample_index=BiosampleIndexOutput(
            name="biosample_index.tsv.gz", sha256=sha256_file(paths.index_output), rows=6
        ),
        manifests={
            role: ManifestRecord(snapshot_id=f"test-{role}", manifest_sha256=sha256_file(path))
            for role, path in paths.index_manifests().items()
        },
        inputs=BiosampleIndexInputs(
            taxa_yaml_sha256=sha256_file(paths.taxa_yaml),
            atb_metadata=digest(paths.atb_metadata),
            ani_species_table=digest(paths.ani_species_table),
            taxonomy_dumps=(digest(nodes_dmp), digest(merged_dmp)),
            id_lists_summary=digest(paths.id_lists_dir / "summary.tsv", "id_lists/summary.tsv"),
            id_lists=(
                digest(paths.id_lists_dir / "abaumannii.tsv", "id_lists/abaumannii.tsv"),
                digest(paths.id_lists_dir / "ecoli.tsv", "id_lists/ecoli.tsv"),
            ),
            sequence_accessions=tuple(
                digest(paths.sequence_accessions_dir / filename, f"sequence_accessions/{filename}")
                for filename, _ in biosample_index.SEQUENCE_ACCESSION_INTERMEDIATES
            ),
            sra_libraries=digest(paths.sra_libraries),
        ),
    )

    log_text = (paths.raw_dir / "prepare_index.log").read_text(encoding="utf-8")
    logged = [provenance.inputs.id_lists_summary, *provenance.inputs.id_lists]
    assert all(file.sha256 in log_text for file in logged)
    assert all(
        provenance.manifests[role].manifest_sha256 in log_text for role in INDEX_MANIFEST_KEYS
    )


def test_cli_hashes_each_scope_input_once(
    setup_inputs: Callable[..., PreparationPaths],
    root_args: Callable[[PreparationPaths], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = setup_inputs()
    hashed: Counter[Path] = Counter()
    file_digest = hashlib.file_digest

    def count_file_digest(stream: Any, algorithm: str) -> Any:
        hashed[Path(stream.name)] += 1
        return file_digest(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", count_file_digest)

    assert main(["index", *root_args(paths)]) == 0

    nodes_dmp, _, merged_dmp = paths.snapshot_paths("taxonomy")
    scope_paths = [
        paths.ani_species_table,
        paths.atb_metadata,
        nodes_dmp,
        merged_dmp,
    ]
    assert {path: hashed[path] for path in scope_paths} == dict.fromkeys(scope_paths, 1)


def test_cli_rolls_back_index_and_provenance_when_provenance_write_fails(
    setup_inputs: Callable[..., PreparationPaths],
    root_args: Callable[[PreparationPaths], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = setup_inputs()
    provenance_path = provenance_path_for(paths.index_output)
    paths.index_output.write_bytes(b"previous-index")
    provenance_path.write_bytes(b"previous-provenance")

    def _fail_write(self: BiosampleIndexProvenance, path: Path) -> None:
        raise OSError("simulated write failure")

    monkeypatch.setattr(BiosampleIndexProvenance, "write", _fail_write)

    assert main(["index", *root_args(paths)]) == 1

    assert paths.index_output.read_bytes() == b"previous-index"
    assert provenance_path.read_bytes() == b"previous-provenance"
    assert not any(path.name.endswith(".tmp") for path in paths.raw_dir.iterdir())


def test_build_respects_custom_provenance_path(
    tmp_path: Path, setup_inputs: Callable[..., PreparationPaths]
) -> None:
    paths = setup_inputs()
    nodes_dmp, _, merged_dmp = paths.snapshot_paths("taxonomy")
    custom_provenance = tmp_path / "custom" / "index_prov.yaml"

    biosample_index.build(
        id_lists_dir=paths.id_lists_dir,
        scope_inputs=ScopeInputs(
            ani_path=paths.ani_species_table,
            atb_path=paths.atb_metadata,
            nodes_dmp=nodes_dmp,
            merged_dmp=merged_dmp,
            taxa_yaml_path=paths.taxa_yaml,
        ),
        sequence_accessions_dir=paths.sequence_accessions_dir,
        sra_libraries_path=paths.sra_libraries,
        output_path=paths.index_output,
        manifest_paths=paths.index_manifests(),
        provenance_path=custom_provenance,
    )

    provenance = BiosampleIndexProvenance.load(custom_provenance)
    assert provenance.inputs.taxa_yaml_sha256 == sha256_file(paths.taxa_yaml)
    assert not provenance_path_for(paths.index_output).exists()
