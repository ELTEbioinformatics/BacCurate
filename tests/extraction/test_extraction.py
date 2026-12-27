import csv
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from lxml import etree

from baccurate import paths
from baccurate.extraction import extract
from baccurate.extraction.extract import ExtractionReport
from baccurate.extraction.selection import SelectionConfig
from baccurate.extraction.sra_runs import SRA_RUN_COLUMNS, SraRunCounts
from baccurate.extraction.taxon_assignment import (
    GENOME_RESULT_COLUMNS,
    SEQUENCE_COLUMNS,
    TaxonSource,
)
from baccurate.extraction.taxonomy import TaxonMatch
from baccurate.provenance.extracted_metadata import (
    provenance_path_for,
    validate_extracted_metadata,
)
from baccurate.taxon_registry.registry import Taxon, TaxonRegistry
from tests.conftest import PairedSnapshots, create_taxonomy_dumps, override_manifest_paths

ROOT = Path(__file__).parents[2]


def run_extraction(**kwargs: Any) -> ExtractionReport:
    kwargs.setdefault(
        "selection_config",
        SelectionConfig.load(ROOT / "config" / "selection.yaml"),
    )
    return extract.run_extraction(**kwargs)


def _configure_internal_paths(
    monkeypatch: pytest.MonkeyPatch,
    snapshots: PairedSnapshots,
) -> None:
    taxonomy_dir = snapshots.biosample_snapshot_path.parent / "taxonomy"
    taxonomy = create_taxonomy_dumps(taxonomy_dir)
    monkeypatch.setattr(paths, "DEFAULT_BIOSAMPLE_SNAPSHOT_PATH", snapshots.biosample_snapshot_path)
    monkeypatch.setattr(
        paths, "DEFAULT_BIOPROJECT_SNAPSHOT_PATH", snapshots.bioproject_snapshot_path
    )
    override_manifest_paths(
        monkeypatch,
        biosample=snapshots.biosample_manifest_path,
        bioproject=snapshots.bioproject_manifest_path,
    )
    monkeypatch.setattr(paths, "DEFAULT_NODES_DMP", taxonomy.nodes_dmp)
    monkeypatch.setattr(paths, "DEFAULT_NAMES_DMP", taxonomy.names_dmp)
    monkeypatch.setattr(paths, "DEFAULT_MERGED_DMP", taxonomy.merged_dmp)


def _write_index(
    tmp_path: Path,
    rows: Sequence[tuple[str, ...]] = (),
    *,
    columns: tuple[str, ...] = ("accession", "taxon_biosample"),
) -> Path:
    header = (
        *columns,
        "sra_bioproject_accessions",
        "genbank_bioproject_accessions",
        *(column for column in (*GENOME_RESULT_COLUMNS, *SRA_RUN_COLUMNS) if column not in columns),
    )
    lines = ["\t".join(header)]
    for row in rows:
        padding = ("false" if column == "in_atb" else "NA" for column in header[len(row) :])
        lines.append("\t".join((*row, *padding)))
    index = tmp_path / "biosample_index.tsv"
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return index


def _biosample_xml(samples: Sequence[tuple[str, str]]) -> bytes:
    body = "".join(
        f'<BioSample accession="{accession}">'
        '<Attributes><Attribute attribute_name="isolation_source">soil</Attribute></Attributes>'
        f"<Links>{links}</Links></BioSample>"
        for accession, links in samples
    )
    return f"<BioSampleSet>{body}</BioSampleSet>".encode()


def _bioproject_xml(*projects: tuple[str, str | None]) -> bytes:
    packages = "".join(
        f'<Package><ArchiveID id="{project_id}"'
        + (f' accession="{accession}"' if accession is not None else "")
        + " /></Package>"
        for project_id, accession in projects
    )
    return f"<PackageSet>{packages}</PackageSet>".encode()


def _read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["accession"]: row for row in csv.DictReader(stream, delimiter="\t")}


def test_extraction_validates_snapshot_pair_before_other_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    snapshots.bioproject_snapshot_path.unlink()
    _configure_internal_paths(monkeypatch, snapshots)
    output = tmp_path / "extracted.tsv"

    with pytest.raises(FileNotFoundError):
        run_extraction(
            output_path=output,
            index_path=tmp_path / "missing-index.tsv.gz",
        )

    assert not output.exists()


def test_extraction_report_carries_both_validated_snapshot_identities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(tmp_path)

    report = run_extraction(
        output_path=tmp_path / "extracted.tsv",
        index_path=index,
    )

    assert report.biosample_snapshot_id == "biosample-test"
    assert report.bioproject_snapshot_id == "bioproject-test"
    assert report.metadata_reference_date == date(2026, 7, 19)
    assert report.snapshot_paths == (
        snapshots.biosample_snapshot_path,
        snapshots.bioproject_snapshot_path,
    )


def test_extraction_assigns_the_taxon_of_the_first_available_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    registry = TaxonRegistry(
        included_taxa={
            "ecoli": Taxon("ecoli", "Escherichia coli", 562, "species", also_taxids=(623,)),
            "klebsiella": Taxon("klebsiella", "Klebsiella", 570, "genus"),
        },
        containers={},
    )
    ecoli, salmonella = "Escherichia coli", "Salmonella enterica"
    results = {
        "ani-over-atb": ("klebsiella", "Klebsiella pneumoniae", "573", "true", ecoli),
        "ani-also-taxid": ("ecoli", "Shigella flexneri", "623", "false", "NA"),
        "ani-unlisted": ("ecoli", salmonella, "28901", "true", ecoli),
        "atb": ("NA", "NA", "NA", "true", ecoli),
        "atb-unlisted": ("ecoli", "NA", "NA", "true", "Salmonella_B enterica"),
        "submitted": ("ecoli", "NA", "NA", "false", "NA"),
        "dropped": ("NA", salmonella, "28901", "true", ecoli),
    }
    assigned = {
        "ani-over-atb": ("Klebsiella", "ncbi_ani", "agree"),
        "ani-also-taxid": (ecoli, "ncbi_ani", "agree"),
        "ani-unlisted": (salmonella, "ncbi_ani", "unlisted_taxon"),
        "atb": (ecoli, "atb", "refinement"),
        "atb-unlisted": (salmonella, "atb", "unlisted_taxon"),
        "submitted": (ecoli, "submitted", "not_checked"),
    }
    paired_snapshots.replace_contents(
        biosample_xml=_biosample_xml([(accession, "") for accession in results]),
        bioproject_xml=b"<PackageSet />",
    )
    _configure_internal_paths(monkeypatch, paired_snapshots)
    index = _write_index(
        tmp_path,
        [
            *((accession, *result) for accession, result in results.items()),
            ("absent-from-xml", *results["dropped"]),
        ],
        columns=("accession", "taxon_biosample", *GENOME_RESULT_COLUMNS),
    )
    extracted = tmp_path / "extracted.tsv"

    report = run_extraction(output_path=extracted, index_path=index, taxon_registry=registry)

    columns = ("ani_species", "atb_species", "taxon", "taxon_source", "taxon_match")
    assert {
        accession: tuple(row[column] for column in columns)
        for accession, row in _read_rows(extracted).items()
    } == {
        accession: (results[accession][1], results[accession][4], *taxon)
        for accession, taxon in assigned.items()
    }
    assert report.dropped_unlisted_count == 1
    assert report.taxon_assignment_counts == Counter(
        (TaxonSource(source), TaxonMatch(match)) for _, source, match in assigned.values()
    )


def test_extraction_report_preserves_production_selection_review_counters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    biosample_xml = b"""\
<BioSampleSet>
  <BioSample accession="SAMN1"><Attributes>
    <Attribute attribute_name="host">unknown</Attribute>
  </Attributes></BioSample>
  <BioSample accession="SAMN2"><Attributes>
    <Attribute attribute_name="collection_date">missing</Attribute>
  </Attributes></BioSample>
  <BioSample accession="SAMN3"><Attributes>
    <Attribute attribute_name="isolation_source">GENOMIC</Attribute>
  </Attributes></BioSample>
  <BioSample accession="SAMN4"><Attributes>
    <Attribute attribute_name="host">unkmowm</Attribute>
  </Attributes></BioSample>
  <BioSample accession="SAMN5"><Attributes>
    <Attribute attribute_name="host_environment">human</Attribute>
  </Attributes></BioSample>
  <BioSample accession="SAMN6"><Attributes>
    <Attribute attribute_name="collection_date">aerobic</Attribute>
  </Attributes></BioSample>
  <BioSample accession="SAMN7"><Attributes>
    <Attribute attribute_name="nat-host" harmonized_name="host">unknown</Attribute>
  </Attributes></BioSample>
</BioSampleSet>
"""
    snapshots.replace_contents(
        biosample_xml=biosample_xml,
        bioproject_xml=b"<PackageSet />",
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(tmp_path, [(f"SAMN{i}", "ecoli") for i in range(1, 8)])

    report = run_extraction(
        output_path=tmp_path / "extracted.tsv",
        index_path=index,
    )

    assert report.unreviewed_count == 2
    assert report.uncertain_count == 1
    assert report.automatic_rejection_counts == {
        "date": {"non_date_evidence": 1, "universal_missing": 1},
        "host": {"universal_missing": 2},
        "iso": {"non_discriminative_process": 1},
    }
    assert not (tmp_path / "uncertain_rejections.tsv").exists()
    with (tmp_path / "unreviewed_attributes.tsv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    counts_by_kind: Counter[str] = Counter()
    for row in rows:
        counts_by_kind[row["kind"]] += int(row["count"])
    assert counts_by_kind == {
        "unreviewed_attribute": report.unreviewed_count,
        "uncertain_rejection": report.uncertain_count,
    }


def test_extraction_scopes_counters_and_worklists_to_assigned_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    snapshots.replace_contents(
        biosample_xml=b"""\
<BioSampleSet>
  <BioSample accession="kept"><Attributes>
    <Attribute attribute_name="isolation_source">soil</Attribute>
  </Attributes></BioSample>
  <BioSample accession="dropped"><Attributes>
    <Attribute attribute_name="host">unknown</Attribute>
    <Attribute attribute_name="host_environment">human</Attribute>
    <Attribute attribute_name="host">unkmowm</Attribute>
  </Attributes></BioSample>
  <BioSample accession="unrequested"><Attributes>
    <Attribute attribute_name="collection_date">missing</Attribute>
    <Attribute attribute_name="weird_attr">value</Attribute>
    <Attribute attribute_name="host">unkmowm</Attribute>
  </Attributes></BioSample>
</BioSampleSet>
""",
        bioproject_xml=b"<PackageSet />",
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(
        tmp_path,
        [
            ("kept", "ecoli", "false", "NA"),
            ("dropped", "NA", "true", "Salmonella enterica"),
            ("unrequested", "kpneumoniae", "false", "NA"),
        ],
        columns=("accession", "taxon_biosample", "in_atb", "atb_species"),
    )

    report = run_extraction(
        output_path=tmp_path / "extracted.tsv",
        index_path=index,
        taxon_keys=["ecoli"],
    )

    assert report.extracted_record_count == 1
    assert report.counters.inspected == 1
    assert report.automatic_rejection_counts == {}
    with (tmp_path / "unreviewed_attributes.tsv").open(encoding="utf-8") as stream:
        assert list(csv.DictReader(stream, delimiter="\t")) == []


def test_universal_missing_prefix_matches_only_at_value_start() -> None:
    config = SelectionConfig.load(ROOT / "config" / "selection.yaml")

    rejected = config.evaluate(
        attribute="collection_date",
        value=' " MISSING: unavailable from submitter " ',
    )
    assert rejected.matches == ()
    assert rejected.events[0].family == "universal_missing"

    for value in ("missing-control sample", "record missing: control sample"):
        kept = config.evaluate(attribute="collection_date", value=value)
        assert [match.target for match in kept.matches] == ["date"]
        assert kept.events == ()


def test_extraction_writes_extracted_metadata_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    biosample_xml = b"""\
<BioSampleSet>
  <BioSample accession="SAMN00000001" last_update="2025-06-30T12:34:56.000">
    <Attributes>
      <Attribute attribute_name="isolation_source">farm soil</Attribute>
      <Attribute attribute_name="strain" harmonized_name="strain">K-12 MG1655</Attribute>
    </Attributes>
    <Links><Link target="bioproject">1050647</Link></Links>
  </BioSample>
</BioSampleSet>
"""
    snapshots.replace_contents(
        biosample_xml=biosample_xml,
        bioproject_xml=_bioproject_xml(("1050647", "PRJNA1050647")),
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(
        tmp_path,
        [("SAMN00000001", "ecoli", "SRR1,SRR2", "WGS,WGS", "ILLUMINA,unknown", "GCA_1.1")],
        columns=("accession", "taxon_biosample", *SEQUENCE_COLUMNS),
    )
    extracted = tmp_path / "custom_metadata.tsv"

    report = run_extraction(
        output_path=extracted,
        index_path=index,
    )

    provenance = provenance_path_for(extracted)
    assert report.extracted_metadata_provenance_path == provenance
    assert provenance.name == "custom_metadata.provenance.yaml"

    rows = _read_rows(extracted)
    assert list(rows) == ["SAMN00000001"]
    row = rows["SAMN00000001"]
    assert row["bioproject_accession"] == "PRJNA1050647"
    assert row["sra_run_accessions"] == "SRR1||SRR2"
    assert row["sra_library_strategies"] == "WGS||WGS"
    assert row["sra_platforms"] == "ILLUMINA||unknown"
    assert report.sra_run_counts == SraRunCounts(
        biosamples_by_strategy=Counter({"WGS": 1}),
        biosamples_by_platform=Counter({"ILLUMINA": 1, "unknown": 1}),
        unknown_strategy_runs=0,
        unknown_platform_runs=1,
    )
    assert row["genbank_assembly_accessions"] == "GCA_1.1"
    assert row["refseq_assembly_accessions"] == ""
    assert row["biosample_last_update"] == "2025-06-30T12:34:56.000"
    assert row["strain"] == "K-12 MG1655"

    snapshot_pair = validate_extracted_metadata(
        extracted,
        snapshots.biosample_manifest_path,
        snapshots.bioproject_manifest_path,
    )
    assert snapshot_pair.biosample.snapshot_id == "biosample-test"
    assert snapshot_pair.bioproject.snapshot_id == "bioproject-test"


def test_failed_extraction_keeps_the_previous_output_and_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    samples = _biosample_xml([("SAMN00000001", "")])
    paired_snapshots.replace_contents(biosample_xml=samples, bioproject_xml=b"<PackageSet />")
    _configure_internal_paths(monkeypatch, paired_snapshots)
    index = _write_index(tmp_path, [("SAMN00000001", "ecoli")])
    output_dir = tmp_path / "output"
    extracted = output_dir / "extracted.tsv"
    run_extraction(output_path=extracted, index_path=index)
    previous = {path.name: path.read_bytes() for path in output_dir.iterdir()}

    paired_snapshots.replace_contents(
        biosample_xml=samples.replace(b"soil", b"water").replace(b"</BioSampleSet>", b"<"),
        bioproject_xml=b"<PackageSet />",
    )
    with pytest.raises(etree.XMLSyntaxError):
        run_extraction(output_path=extracted, index_path=index)

    assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == previous


def test_extraction_preserves_linked_project_sets_and_logs_resolution_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    samples_xml = _biosample_xml(
        [
            (
                "SAMN00000001",
                '<Link target="bioproject">3</Link><Link target="bioproject">2</Link>'
                '<Link target="bioproject">2</Link><Link target="bioproject">1</Link>',
            ),
            (
                "SAMN00000002",
                '<Link target="bioproject">99</Link><Link target="bioproject">2</Link>'
                '<Link target="bioproject">99</Link>',
            ),
            ("SAMN00000003", '<Link target="bioproject">98</Link>'),
            ("SAMN00000004", ""),
        ]
    ).replace(
        b"</BioSampleSet>",
        b'<BioSample accession="SAMN00000005">'
        b'<Links><Link target="bioproject">1</Link><Link target="bioproject">99</Link></Links>'
        b"</BioSample></BioSampleSet>",
    )
    snapshots.replace_contents(
        biosample_xml=samples_xml,
        bioproject_xml=_bioproject_xml(
            ("3", "PRJNA300"), ("1", "PRJNA100"), ("2", "PRJNA200"), ("98", None)
        ),
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(tmp_path, [(f"SAMN0000000{i}", "ecoli") for i in range(1, 6)])
    extracted = tmp_path / "linked_sets.tsv"

    with caplog.at_level("INFO", logger="baccurate.extraction.extract"):
        run_extraction(output_path=extracted, index_path=index)

    assert {acc: row["bioproject_accession"] for acc, row in _read_rows(extracted).items()} == {
        "SAMN00000001": "PRJNA100||PRJNA200||PRJNA300",
        "SAMN00000002": "PRJNA200",
        "SAMN00000003": "",
        "SAMN00000004": "",
    }
    assert [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Linked BioProjects")
    ] == [
        "Linked BioProjects resolved by ID: 4, by label: 0, by submission_id: 0, dropped: 2",
    ]


def test_extraction_falls_back_to_link_attributes_for_unresolved_bioproject_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    snapshots.replace_contents(
        biosample_xml=_biosample_xml(
            [
                ("SAMN00000001", '<Link target="bioproject" label="PRJNA900">900</Link>'),
                (
                    "SAMN00000002",
                    '<Link target="bioproject" label="299923" submission_id="PRJNA299923">0</Link>',
                ),
                ("SAMN00000003", '<Link target="bioproject" label="PRJNA999">1</Link>'),
                ("SAMN00000004", '<Link target="bioproject" label="unlabelled">7</Link>'),
                (
                    "SAMN00000005",
                    '<Link target="bioproject" label="299923" submission_id="PRJNA299923">0</Link>'
                    '<Link target="bioproject" label="299981" submission_id="PRJNA299981">0</Link>',
                ),
                ("SAMN00000006", '<Link target="bioproject" label="PRJNA800">2</Link>'),
            ]
        ),
        bioproject_xml=_bioproject_xml(("1", "PRJNA100"), ("2", "not-an-accession")),
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(tmp_path, [(f"SAMN0000000{i}", "ecoli") for i in range(1, 7)])
    extracted = tmp_path / "link_attributes.tsv"

    with caplog.at_level("INFO", logger="baccurate.extraction.extract"):
        run_extraction(output_path=extracted, index_path=index)

    assert {acc: row["bioproject_accession"] for acc, row in _read_rows(extracted).items()} == {
        "SAMN00000001": "PRJNA900",
        "SAMN00000002": "PRJNA299923",
        "SAMN00000003": "PRJNA100",
        "SAMN00000004": "",
        "SAMN00000005": "PRJNA299923||PRJNA299981",
        "SAMN00000006": "PRJNA800",
    }
    assert [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Linked BioProjects")
    ] == [
        "Linked BioProjects resolved by ID: 1, by label: 2, by submission_id: 3, dropped: 1",
    ]


def test_extraction_includes_bulk_report_projects_beside_the_linked_ones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    snapshots.replace_contents(
        biosample_xml=_biosample_xml(
            [
                ("SAMN00000001", '<Link target="bioproject">1</Link>'),
                ("SAMN00000002", '<Link target="bioproject">1</Link>'),
                ("SAMEA00000003", ""),
                ("SAMEA00000004", ""),
                ("SAMD00000005", ""),
                ("SAMN00000006", '<Link target="bioproject">1</Link>'),
            ]
        ),
        bioproject_xml=_bioproject_xml(
            ("1", "PRJNA100"), ("2", "PRJNA200"), ("3", "PRJEB300"), ("9", "PRJNA900")
        ),
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(
        tmp_path,
        [
            ("SAMN00000001", "ecoli", "PRJNA200,PRJEB300", "NA"),
            ("SAMN00000002", "ecoli", "NA", "PRJNA900"),
            ("SAMEA00000003", "ecoli", "PRJEB300", "PRJNA900"),
            ("SAMEA00000004", "ecoli", "NA", "PRJNA900"),
            ("SAMD00000005", "ecoli"),
            ("SAMN00000006", "ecoli", "PRJNA100", "NA"),
        ],
    )
    extracted = tmp_path / "submission_projects.tsv"

    with caplog.at_level("INFO", logger="baccurate.extraction.extract"):
        run_extraction(output_path=extracted, index_path=index)

    rows = _read_rows(extracted)
    assert {acc: row["bioproject_accession"] for acc, row in rows.items()} == {
        "SAMN00000001": "PRJEB300||PRJNA100||PRJNA200",
        "SAMN00000002": "PRJNA100",
        "SAMEA00000003": "PRJEB300",
        "SAMEA00000004": "PRJNA900",
        "SAMD00000005": "",
        "SAMN00000006": "PRJNA100",
    }
    assert "sra_bioproject_accessions" not in rows["SAMN00000001"]
    assert [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("BioProject route")
    ] == [
        "BioProject route xml only: SAMN: 2, SAMEA: 0, SAMD: 0, other: 0",
        "BioProject route xml plus runs: SAMN: 1, SAMEA: 0, SAMD: 0, other: 0",
        "BioProject route runs only: SAMN: 0, SAMEA: 1, SAMD: 0, other: 0",
        "BioProject route genbank fallback: SAMN: 0, SAMEA: 1, SAMD: 0, other: 0",
        "BioProject route empty: SAMN: 0, SAMEA: 0, SAMD: 1, other: 0",
    ]


def test_extraction_counts_extracted_projects_the_snapshot_lacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    snapshots.replace_contents(
        biosample_xml=_biosample_xml(
            [
                ("SAMN00000001", ""),
                ("SAMN00000002", ""),
                ("SAMN00000003", ""),
                ("SAMN00000004", '<Link target="bioproject">1</Link>'),
                ("SAMN00000005", '<Link target="bioproject" label="PRJNA555">5</Link>'),
                ("SAMN00000006", ""),
            ]
        ),
        bioproject_xml=_bioproject_xml(("1", "PRJNA100")),
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(
        tmp_path,
        [
            ("SAMN00000001", "ecoli", "PRJNA777", "NA"),
            ("SAMN00000002", "ecoli", "PRJNA100", "NA"),
            ("SAMN00000003", "ecoli", "NA", "PRJNA888"),
            ("SAMN00000004", "ecoli", "NA", "PRJNA999"),
            ("SAMN00000005", "ecoli"),
            ("SAMN00000006", "ecoli", "PRJNA777", "NA"),
        ],
    )
    extracted = tmp_path / "absent_projects.tsv"

    with caplog.at_level("INFO", logger="baccurate.extraction.extract"):
        run_extraction(output_path=extracted, index_path=index)

    assert {acc: row["bioproject_accession"] for acc, row in _read_rows(extracted).items()} == {
        "SAMN00000001": "PRJNA777",
        "SAMN00000002": "PRJNA100",
        "SAMN00000003": "PRJNA888",
        "SAMN00000004": "PRJNA100",
        "SAMN00000005": "PRJNA555",
        "SAMN00000006": "PRJNA777",
    }
    assert [
        record.getMessage() for record in caplog.records if "absent from" in record.getMessage()
    ] == [
        "Extracted BioProjects absent from the BioProject snapshot: 3, on 4 records",
    ]


def test_extraction_flags_how_each_location_pair_matched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    snapshots.replace_contents(
        biosample_xml=b"""\
<BioSampleSet>
  <BioSample accession="matched"><Attributes>
    <Attribute attribute_name="note">Germany: Berlin</Attribute>
    <Attribute attribute_name="geo_loc_name">USA: CA</Attribute>
  </Attributes></BioSample>
</BioSampleSet>
""",
        bioproject_xml=b"<PackageSet />",
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(tmp_path, [("matched", "ecoli")])
    extracted = tmp_path / "extracted.tsv"

    run_extraction(output_path=extracted, index_path=index)

    row = _read_rows(extracted)["matched"]
    assert row["loc_attr_orig"] == "note||geo_loc_name"
    assert row["loc_matched_by"] == "value||name"


def test_a_quoted_duplicate_pair_is_yielded_once() -> None:
    from baccurate.extraction.xml import _iter_biosample_pairs_with_xml_element

    record = etree.fromstring(
        "<BioSample><Attributes>"
        "<Attribute attribute_name='geo_loc_name'>USA: Madison, WI</Attribute>"
        "<Attribute attribute_name=\"'geo_loc_name'\">USA: Madison, WI</Attribute>"
        "<Attribute attribute_name=\"'*host'\">Homo sapiens</Attribute>"
        "<Attribute attribute_name='collection_date'>2020-01-02</Attribute>"
        "<Attribute attribute_name='collection_date'>2021-03-04</Attribute>"
        "</Attributes></BioSample>"
    )

    pairs = [(name, value) for name, value, _ in _iter_biosample_pairs_with_xml_element(record)]

    assert pairs == [
        ("geo_loc_name", "USA: Madison, WI"),
        ("'*host'", "Homo sapiens"),
        ("collection_date", "2020-01-02"),
        ("collection_date", "2021-03-04"),
    ]


def test_record_level_dates_are_not_counted_as_submitted_pairs() -> None:
    from baccurate.extraction.xml import SelectionCounters, parse_xml

    record = etree.fromstring(
        '<BioSample accession="SAMN1"'
        ' submission_date="2026-08-15T14:07:09.233"'
        ' last_update="2026-08-13T13:04:31.000"'
        ' publication_date="2026-08-13T00:00:00.000">'
        "<Attributes>"
        "<Attribute attribute_name='collection_date'>2020-01-02</Attribute>"
        "</Attributes></BioSample>"
    )
    config = SelectionConfig.load(ROOT / "config" / "selection.yaml")
    counters = SelectionCounters()

    decisions = parse_xml(record, config.evaluate, check_root_attributes=True, counters=counters)

    assert len(decisions) == 4
    assert counters.inspected == 1
    assert counters.selected == 1
    assert counters.identified == 1


def test_extraction_compares_unregistered_organisms_through_ncbi_taxonomy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    registry = TaxonRegistry(
        included_taxa={"ecoli": Taxon("ecoli", "Escherichia coli", 562, "species")},
        containers={},
    )
    cases = (
        ("missing-taxid", None, "Unknown", "refinement"),
        ("unknown-taxid", "9999999", "Unknown", "refinement"),
        ("unclassified", "1869227", "bacterium", "refinement"),
        ("environmental", "77133", "uncultured bacterium", "refinement"),
        ("genus-only", "561", "Escherichia", "refinement"),
        ("same-genus-strain", "208964", "Escherichia albertii strain X", "same_genus_override"),
        ("merged-same-genus", "990002", "Escherichia albertii", "same_genus_override"),
        ("wrong-genus-sp", "576", "Klebsiella sp.", "cross_genus_override"),
        ("cross-genus", "28901", "Salmonella enterica", "cross_genus_override"),
    )
    sample_xml = "".join(
        f'<BioSample accession="{accession}"><Description>'
        + (
            f'<Organism taxonomy_id="{taxid}" taxonomy_name="{name}" />'
            if taxid is not None
            else f'<Organism taxonomy_name="{name}" />'
        )
        + '</Description><Attributes><Attribute attribute_name="isolation_source">soil</Attribute>'
        "</Attributes></BioSample>"
        for accession, taxid, name, _ in cases
    )
    paired_snapshots.replace_contents(
        biosample_xml=f"<BioSampleSet>{sample_xml}</BioSampleSet>".encode(),
        bioproject_xml=b"<PackageSet />",
    )
    _configure_internal_paths(monkeypatch, paired_snapshots)
    index = _write_index(
        tmp_path,
        [(accession, "NA", "true", "Escherichia coli") for accession, _, _, _ in cases],
        columns=("accession", "taxon_biosample", "in_atb", "atb_species"),
    )
    extracted = tmp_path / "extracted.tsv"

    run_extraction(output_path=extracted, index_path=index, taxon_registry=registry)

    assert {acc: row["taxon_match"] for acc, row in _read_rows(extracted).items()} == {
        accession: expected for accession, _, _, expected in cases
    }


def test_extraction_classifies_registered_overrides_using_ncbi_genus_ancestors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
    write_taxonomy_dumps,
) -> None:
    registry = TaxonRegistry(
        included_taxa={
            "alpha": Taxon("alpha", "Alpha one", 101, "species", also_taxids=(202,)),
            "beta": Taxon("beta", "Beta two", 201, "species"),
            "gamma_a": Taxon("gamma_a", "Gamma one", 301, "species"),
            "gamma_b": Taxon("gamma_b", "Gamma two", 401, "species"),
        },
        containers={},
    )
    taxonomy = write_taxonomy_dumps(
        tmp_path / "custom_taxonomy",
        nodes=(
            (1, 1, "no rank", "root"),
            (2, 1, "domain", "Bacteria"),
            (100, 2, "genus", "Alpha"),
            (101, 100, "species", "Alpha one"),
            (200, 2, "genus", "Beta"),
            (201, 200, "species", "Beta two"),
            (202, 200, "species", "Beta three"),
            (300, 2, "genus", "GammaA"),
            (301, 300, "species", "Gamma one"),
            (400, 2, "genus", "GammaB"),
            (401, 400, "species", "Gamma two"),
        ),
        merged=(),
    )
    snapshots = paired_snapshots
    snapshots.replace_contents(
        biosample_xml=_biosample_xml([("shared-genus-via-tree", ""), ("split-genus-via-tree", "")]),
        bioproject_xml=b"<PackageSet />",
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(
        tmp_path,
        [
            ("shared-genus-via-tree", "beta", "true", "Alpha one"),
            ("split-genus-via-tree", "gamma_a", "true", "Gamma two"),
        ],
        columns=("accession", "taxon_biosample", "in_atb", "atb_species"),
    )
    extracted = tmp_path / "extracted.tsv"

    run_extraction(
        output_path=extracted,
        index_path=index,
        taxon_registry=registry,
        nodes_dmp=taxonomy.nodes_dmp,
        names_dmp=taxonomy.names_dmp,
    )

    rows = _read_rows(extracted)
    assert rows["shared-genus-via-tree"]["taxon_match"] == "same_genus_override"
    assert rows["split-genus-via-tree"]["taxon_match"] == "cross_genus_override"


def test_extraction_warns_when_merged_dmp_is_not_beside_nodes_dmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    paired_snapshots,
    write_taxonomy_dumps,
) -> None:
    snapshots = paired_snapshots
    snapshots.replace_contents(
        biosample_xml=b"""\
<BioSampleSet>
  <BioSample accession="retired">
    <Description><Organism taxonomy_id="990002" taxonomy_name="Escherichia albertii" /></Description>
    <Attributes><Attribute attribute_name="isolation_source">soil</Attribute></Attributes>
  </BioSample>
</BioSampleSet>
""",
        bioproject_xml=b"<PackageSet />",
    )
    _configure_internal_paths(monkeypatch, snapshots)
    taxonomy_without_merged = write_taxonomy_dumps(tmp_path / "no_merged_tax", merged=None)
    index = _write_index(
        tmp_path,
        [("retired", "NA", "true", "Escherichia coli")],
        columns=("accession", "taxon_biosample", "in_atb", "atb_species"),
    )

    no_merged_output = tmp_path / "no_merged.tsv"
    with caplog.at_level("WARNING", logger="baccurate.extraction.taxonomy"):
        run_extraction(
            output_path=no_merged_output,
            index_path=index,
            nodes_dmp=taxonomy_without_merged.nodes_dmp,
            names_dmp=taxonomy_without_merged.names_dmp,
        )

    assert _read_rows(no_merged_output)["retired"]["taxon_match"] == "refinement"
    assert any("merged.dmp not found" in record.getMessage() for record in caplog.records)
