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
    MANIFEST_ROLES,
    BiosampleIndexInputs,
    BiosampleIndexOutput,
    BiosampleIndexProvenance,
    FileDigest,
    ManifestRecord,
)
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import (
    MultiFileSnapshotManifest,
    SnapshotFile,
    SnapshotManifest,
)
from baccurate.taxon_registry.registry import load_taxon_registry
from tests.conftest import create_taxonomy_dumps

if TYPE_CHECKING:
    from tests.conftest import StandardizationFixtureResources

_MANIFEST_DATES = {
    "biosample": date(2026, 7, 9),
    "biosample_dump": date(2026, 7, 9),
    "taxonomy": date(2026, 7, 9),
    "sra": date(2026, 7, 10),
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
) -> Callable[..., dict[str, Any]]:
    def build(
        *,
        biosample_derived_from: str | None = "test-biosample_dump",
        taxa_yaml_path: Path | None = None,
        **manifest_dates: date,
    ) -> dict[str, Any]:
        if taxa_yaml_path is None:
            taxa_yaml_path = tmp_path / "taxa.yaml"
            shutil.copyfile(standardization_fixture_resources.taxon_registry, taxa_yaml_path)
        id_lists_dir = tmp_path / "id_lists"
        taxon_keys = load_taxon_registry(taxa_yaml_path).taxon_keys
        write_tsv(id_lists_dir / "summary.tsv", [["taxon_key"], *([key] for key in taxon_keys)])
        write_tsv(id_lists_dir / "abaumannii.tsv", [["accession", "taxid", "organism"]])
        write_tsv(
            id_lists_dir / "ecoli.tsv",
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
        atb_path = write_tsv(
            tmp_path / "atb.tsv.gz",
            [
                ["accession", "atb_species", "atb_hq"],
                ["SAMN_BOTH_REG", "Escherichia coli", "true"],
                ["SAMN_BOTH_OUT", "Salmonella enterica", "false"],
                ["SAMN_BOTH_UNKNOWN", "unknown", "false"],
                ["SAMN_ATB_ONLY_REG", "Acinetobacter baumannii", "true"],
                ["SAMN_ATB_ONLY_UNREG", "Salmonella enterica", "true"],
                ["SAMN_ANI_ONLY", "Salmonella enterica", "true"],
            ],
        )
        ani_path = write_tsv(
            tmp_path / "ani.tsv.gz",
            [
                list(ani.ANI_SPECIES_COLUMNS),
                ["SAMN_ANI_ONLY", "GCA_2.1", "623", "Shigella flexneri", "98.5"],
                ["SAMN_ANI_UNREG", "GCA_3.1", "28901", "Salmonella enterica", "99"],
                ["SAMN_ATB_ONLY_REG", "GCA_4.1", "28901", "Salmonella enterica", "99"],
            ],
        )
        taxonomy = create_taxonomy_dumps(tmp_path / "taxonomy")

        sequence_accessions_dir = tmp_path / "sequence_accessions"
        sequence_accessions_dir.mkdir(exist_ok=True)
        sequence_rows = {
            "sra_runs.tsv.gz": [["SAMN_BOTH_REG", "SRR1,SRR2"]],
            "sra_bioprojects.tsv.gz": [["SAMN_BOTH_REG", "PRJNA1"]],
        }
        for filename, column in biosample_index.SEQUENCE_ACCESSION_INTERMEDIATES:
            write_tsv(
                sequence_accessions_dir / filename,
                [["accession", column], *sequence_rows.get(filename, [])],
            )

        manifest_paths: dict[str, Path] = {}
        for role, retrieved_on in (_MANIFEST_DATES | manifest_dates).items():
            fields = {
                "snapshot_id": f"test-{role}",
                "provider": "test",
                "retrieved_on": retrieved_on,
            }
            file = SnapshotFile(name=f"{role}.dat", sha256="0" * 64)
            manifest = (
                MultiFileSnapshotManifest(**fields, files=(file,))
                if role in biosample_index.MULTI_FILE_MANIFESTS
                else SnapshotManifest(
                    **fields,
                    file=file,
                    derived_from=biosample_derived_from if role == "biosample" else None,
                )
            )
            manifest_paths[role] = tmp_path / f"{role}.yaml"
            manifest.write(manifest_paths[role])

        return {
            "id_lists_dir": id_lists_dir,
            "scope_inputs": ScopeInputs(
                ani_path=ani_path,
                atb_path=atb_path,
                nodes_dmp=taxonomy.nodes_dmp,
                merged_dmp=taxonomy.merged_dmp,
                taxa_yaml_path=taxa_yaml_path,
            ),
            "sequence_accessions_dir": sequence_accessions_dir,
            "output_path": tmp_path / "out" / "biosample_index.tsv.gz",
            "manifest_paths": manifest_paths,
        }

    return build


def _cli_args(inputs: dict[str, Any], *extra: str) -> list[str]:
    scope_inputs = inputs["scope_inputs"]
    args = [
        "index",
        "--id-lists-dir",
        str(inputs["id_lists_dir"]),
        "--ani",
        str(scope_inputs.ani_path),
        "--atb",
        str(scope_inputs.atb_path),
        "--nodes-dmp",
        str(scope_inputs.nodes_dmp),
        "--merged-dmp",
        str(scope_inputs.merged_dmp),
        "--taxa-yaml",
        str(scope_inputs.taxa_yaml_path),
        "--sequence-accessions-dir",
        str(inputs["sequence_accessions_dir"]),
        "--output",
        str(inputs["output_path"]),
        *extra,
    ]
    for role, manifest_path in inputs["manifest_paths"].items():
        args += [f"--{role.replace('_', '-')}-manifest-path", str(manifest_path)]
    return args


def test_cli_unifies_taxonomy_and_registered_genome_results(
    tmp_path: Path, setup_inputs: Callable[..., dict[str, Any]]
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "biosample_index.tsv.gz").write_bytes(b"previous")

    assert main(_cli_args(setup_inputs())) == 0

    assert sorted(path.name for path in out.iterdir()) == [
        "biosample_index.provenance.yaml",
        "biosample_index.tsv.gz",
        "prepare_index.log",
    ]
    with gzip.open(out / "biosample_index.tsv.gz", "rt", encoding="utf-8") as stream:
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
        },
        "SAMN_NCBI_ONLY": ecoli | {"in_atb": "false"},
        "SAMN_BOTH_REG": ecoli
        | in_atb
        | {
            "atb_species": "Escherichia coli",
            "atb_hq": "true",
            "sra_run_accessions": "SRR1,SRR2",
            "sra_bioproject_accessions": "PRJNA1",
        },
        "SAMN_BOTH_OUT": ecoli | in_atb | {"atb_species": "Salmonella enterica", "atb_hq": "false"},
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
        *(
            ({source: _PREDATING_BIOSAMPLE}, "predates BioSample")
            for source in ("sra", "genbank", "refseq")
        ),
        ({"biosample_derived_from": None}, "does not match BioSample Dump"),
        (
            {"biosample_dump": _PREDATING_BIOSAMPLE},
            "does not match BioSample metadata reference date",
        ),
    ],
)
def test_cli_keeps_the_previous_index_when_manifests_disagree(
    tmp_path: Path,
    setup_inputs: Callable[..., dict[str, Any]],
    setup: dict[str, Any],
    expected_log: str,
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "biosample_index.tsv.gz").write_bytes(b"previous")

    assert main(_cli_args(setup_inputs(**setup))) == 1

    assert (out / "biosample_index.tsv.gz").read_bytes() == b"previous"
    assert expected_log in (out / "prepare_index.log").read_text(encoding="utf-8")


def test_prepare_reports_missing_prerequisites_together(
    tmp_path: Path, setup_inputs: Callable[..., dict[str, Any]]
) -> None:
    inputs = setup_inputs()
    scope_inputs = inputs["scope_inputs"]
    missing = [
        scope_inputs.taxa_yaml_path,
        scope_inputs.ani_path,
        scope_inputs.atb_path,
        scope_inputs.nodes_dmp,
        inputs["id_lists_dir"] / "summary.tsv",
        *inputs["manifest_paths"].values(),
        *inputs["sequence_accessions_dir"].iterdir(),
    ]
    for path in missing:
        path.unlink()

    assert biosample_index.prepare(**inputs) == 1

    log_text = (tmp_path / "out" / "prepare_index.log").read_text(encoding="utf-8")
    reported = log_text.partition("missing prerequisites: ")[2].strip().split(", ")
    assert sorted(reported) == sorted(map(str, missing))


def test_prepare_logs_input_digests_and_writes_portable_provenance(
    tmp_path: Path, setup_inputs: Callable[..., dict[str, Any]]
) -> None:
    inputs = setup_inputs()

    assert biosample_index.prepare(**inputs) == 0

    def digest(name: str) -> FileDigest:
        return FileDigest(name=name, sha256=sha256_file(tmp_path / name))

    provenance = BiosampleIndexProvenance.load(tmp_path / "out" / "biosample_index.provenance.yaml")
    assert provenance == BiosampleIndexProvenance(
        biosample_index=BiosampleIndexOutput(
            name="biosample_index.tsv.gz", sha256=sha256_file(inputs["output_path"]), rows=6
        ),
        manifests={
            role: ManifestRecord(snapshot_id=f"test-{role}", manifest_sha256=sha256_file(path))
            for role, path in inputs["manifest_paths"].items()
        },
        inputs=BiosampleIndexInputs(
            taxa_yaml_sha256=sha256_file(inputs["scope_inputs"].taxa_yaml_path),
            atb_metadata=digest("atb.tsv.gz"),
            ani_species_table=digest("ani.tsv.gz"),
            taxonomy_dumps=tuple(
                FileDigest(name=path.name, sha256=sha256_file(path))
                for path in (inputs["scope_inputs"].nodes_dmp, inputs["scope_inputs"].merged_dmp)
            ),
            id_lists_summary=digest("id_lists/summary.tsv"),
            id_lists=(digest("id_lists/abaumannii.tsv"), digest("id_lists/ecoli.tsv")),
            sequence_accessions=tuple(
                digest(f"sequence_accessions/{filename}")
                for filename, _ in biosample_index.SEQUENCE_ACCESSION_INTERMEDIATES
            ),
        ),
    )

    log_text = (tmp_path / "out" / "prepare_index.log").read_text(encoding="utf-8")
    logged = [provenance.inputs.id_lists_summary, *provenance.inputs.id_lists]
    assert all(file.sha256 in log_text for file in logged)
    assert all(provenance.manifests[role].manifest_sha256 in log_text for role in MANIFEST_ROLES)


def test_prepare_hashes_each_scope_input_once(
    setup_inputs: Callable[..., dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = setup_inputs()
    hashed: Counter[Path] = Counter()
    file_digest = hashlib.file_digest

    def count_file_digest(stream: Any, algorithm: str) -> Any:
        hashed[Path(stream.name)] += 1
        return file_digest(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", count_file_digest)

    assert biosample_index.prepare(**inputs) == 0

    scope_inputs = inputs["scope_inputs"]
    scope_paths = [
        scope_inputs.ani_path,
        scope_inputs.atb_path,
        scope_inputs.nodes_dmp,
        scope_inputs.merged_dmp,
    ]
    assert {path: hashed[path] for path in scope_paths} == dict.fromkeys(scope_paths, 1)


def test_prepare_rolls_back_index_and_provenance_when_provenance_write_fails(
    tmp_path: Path,
    setup_inputs: Callable[..., dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = setup_inputs()
    out = tmp_path / "out"
    out.mkdir()
    provenance_path = out / "biosample_index.provenance.yaml"
    inputs["output_path"].write_bytes(b"previous-index")
    provenance_path.write_bytes(b"previous-provenance")

    def _fail_write(self: BiosampleIndexProvenance, path: Path) -> None:
        raise OSError("simulated write failure")

    monkeypatch.setattr(BiosampleIndexProvenance, "write", _fail_write)

    assert biosample_index.prepare(**inputs) == 1

    assert inputs["output_path"].read_bytes() == b"previous-index"
    assert provenance_path.read_bytes() == b"previous-provenance"
    assert sorted(path.name for path in out.iterdir()) == [
        "biosample_index.provenance.yaml",
        "biosample_index.tsv.gz",
        "prepare_index.log",
    ]


def test_cli_respects_custom_taxa_yaml_and_provenance_path(
    tmp_path: Path, setup_inputs: Callable[..., dict[str, Any]]
) -> None:
    custom_taxa = tmp_path / "custom" / "taxa.yaml"
    custom_taxa.parent.mkdir()
    custom_taxa.write_text(
        "schema_version: 1\necoli:\n  scientific_name: Escherichia coli\n  ncbi_taxid: 562\n  rank: species\n",
        encoding="utf-8",
    )
    custom_provenance = tmp_path / "custom" / "index_prov.yaml"
    inputs = setup_inputs(taxa_yaml_path=custom_taxa)

    assert main(_cli_args(inputs, "--provenance-path", str(custom_provenance))) == 0

    provenance = BiosampleIndexProvenance.load(custom_provenance)
    assert provenance.inputs.taxa_yaml_sha256 == sha256_file(custom_taxa)
    assert not (tmp_path / "out" / "biosample_index.provenance.yaml").exists()
