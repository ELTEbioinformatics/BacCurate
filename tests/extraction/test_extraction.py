"""BioSample metadata extraction and publication contracts."""

import csv
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import pytest

from baccurate import paths
from baccurate.extraction import extract
from baccurate.extraction.extract import ExtractionReport
from baccurate.extraction.selection import SelectionConfig
from baccurate.extraction.taxon_assignment import (
    GENOME_RESULT_COLUMNS,
    SEQUENCE_ACCESSION_COLUMNS,
    TaxonSource,
)
from baccurate.extraction.taxonomy import TaxonMatch
from baccurate.provenance.extracted_metadata import (
    provenance_path_for,
    validate_extracted_metadata,
)
from baccurate.taxon_registry.registry import Taxon, TaxonRegistry
from tests.conftest import create_taxonomy_dumps

ROOT = Path(__file__).parents[2]


class _PairedSnapshotPaths(Protocol):
    biosample_snapshot_path: Path
    bioproject_snapshot_path: Path
    biosample_manifest_path: Path
    bioproject_manifest_path: Path


def run_extraction(**kwargs: Any) -> ExtractionReport:
    """Call extraction through its injected selection-config interface."""
    kwargs.setdefault(
        "selection_config",
        SelectionConfig.load(ROOT / "config" / "selection.yaml"),
    )
    return extract.run_extraction(**kwargs)


def _configure_internal_paths(
    monkeypatch: pytest.MonkeyPatch,
    snapshots: _PairedSnapshotPaths,
) -> None:
    taxonomy_dir = snapshots.biosample_snapshot_path.parent / "taxonomy"
    taxonomy = create_taxonomy_dumps(taxonomy_dir)
    monkeypatch.setattr(paths, "DEFAULT_BIOSAMPLE_SNAPSHOT_PATH", snapshots.biosample_snapshot_path)
    monkeypatch.setattr(
        paths, "DEFAULT_BIOPROJECT_SNAPSHOT_PATH", snapshots.bioproject_snapshot_path
    )
    monkeypatch.setattr(paths, "DEFAULT_BIOSAMPLE_MANIFEST_PATH", snapshots.biosample_manifest_path)
    monkeypatch.setattr(
        paths, "DEFAULT_BIOPROJECT_MANIFEST_PATH", snapshots.bioproject_manifest_path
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
        *(column for column in GENOME_RESULT_COLUMNS if column not in columns),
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


def test_extraction_uses_internal_snapshots_without_raw_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    index = _write_index(tmp_path)
    _configure_internal_paths(monkeypatch, snapshots)

    report = run_extraction(
        output_path=tmp_path / "extracted.tsv",
        index_path=index,
    )

    assert report.prepared_input_paths == (
        snapshots.biosample_snapshot_path,
        snapshots.bioproject_snapshot_path,
    )
    assert report.biosample_snapshot_id == "biosample-test"
    assert report.bioproject_snapshot_id == "bioproject-test"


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


def test_extraction_report_carries_both_validated_source_identities(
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
    assert report.prepared_input_paths == (
        snapshots.biosample_snapshot_path,
        snapshots.bioproject_snapshot_path,
    )


def test_extraction_assigns_the_taxon_of_the_first_available_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    registry = TaxonRegistry(
        schema_version=1,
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
        selection_config=SelectionConfig.load(ROOT / "config" / "selection.yaml"),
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
        names=["ecoli"],
    )

    assert report.extracted_record_count == 1
    assert report.counters.inspected == 1
    assert report.automatic_rejection_counts == {}
    with (tmp_path / "unreviewed_attributes.tsv").open(encoding="utf-8") as stream:
        assert list(csv.DictReader(stream, delimiter="\t")) == []


@pytest.mark.parametrize(
    "value",
    [
        "missing:",
        "missing: control sample",
        ' " MISSING: unavailable from submitter " ',
    ],
)
def test_universal_missing_marker_rejects_the_whole_value(value: str) -> None:
    config = SelectionConfig.load(ROOT / "config" / "selection.yaml")

    decision = config.evaluate(attribute="collection_date", value=value)

    assert decision.matches == ()
    assert decision.events[0].family == "universal_missing"


@pytest.mark.parametrize(
    "value",
    [
        "missingness: control sample",
        "missing-control sample",
        "record missing: control sample",
    ],
)
def test_universal_missing_marker_does_not_match_nearby_syntax(value: str) -> None:
    config = SelectionConfig.load(ROOT / "config" / "selection.yaml")

    decision = config.evaluate(attribute="collection_date", value=value)

    assert [match.target for match in decision.matches] == ["date"]
    assert decision.events == ()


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
    bioproject_xml = b"""\
<PackageSet>
  <Package>
    <Project>
      <Project>
        <ProjectID>
          <ArchiveID accession="PRJNA1050647" archive="NCBI" id="1050647" />
        </ProjectID>
        <ProjectDescr>
          <Title>&lt;b&gt;One &amp;amp; Health&lt;/b&gt; study</Title>
          <Description>&lt;p&gt;Farm &amp;amp;&lt;/p&gt;&lt;p&gt;soil context.&lt;/p&gt;</Description>
          <Relevance>
            <Agricultural>yes</Agricultural>
            <Environmental>Yes</Environmental>
            <Veterinary>no</Veterinary>
            <Medical>yes</Medical>
            <Evolution>yes</Evolution>
          </Relevance>
        </ProjectDescr>
      </Project>
    </Project>
  </Package>
</PackageSet>
"""
    snapshots.replace_contents(
        biosample_xml=biosample_xml,
        bioproject_xml=bioproject_xml,
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(
        tmp_path,
        [("SAMN00000001", "ecoli", "SRR1,SRR2", "GCA_1.1")],
        columns=("accession", "taxon_biosample", *SEQUENCE_ACCESSION_COLUMNS),
    )
    extracted = tmp_path / "custom_metadata.tsv"

    report = run_extraction(
        output_path=extracted,
        index_path=index,
    )

    provenance = provenance_path_for(extracted)
    assert report.extracted_metadata_provenance_path == provenance
    assert provenance.name == "custom_metadata.provenance.yaml"

    with extracted.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == 1
    assert rows[0]["bioproject_accession"] == "PRJNA1050647"
    assert "bioproject_links" not in rows[0]
    assert rows[0]["sra_run_accessions"] == "SRR1||SRR2"
    assert rows[0]["genbank_assembly_accessions"] == "GCA_1.1"
    assert rows[0]["refseq_assembly_accessions"] == ""
    assert rows[0]["biosample_last_update"] == "2025-06-30T12:34:56.000"
    assert rows[0]["strain"] == "K-12 MG1655"
    assert "title" not in rows[0]
    assert "description" not in rows[0]

    snapshot_pair = validate_extracted_metadata(
        extracted,
        snapshots.biosample_manifest_path,
        snapshots.bioproject_manifest_path,
    )
    assert snapshot_pair.biosample.snapshot_id == "biosample-test"
    assert snapshot_pair.bioproject.snapshot_id == "bioproject-test"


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
        report = run_extraction(output_path=extracted, index_path=index)

    rows = _read_rows(extracted)
    assert rows["SAMN00000001"]["bioproject_accession"] == "PRJNA100||PRJNA200||PRJNA300"
    assert rows["SAMN00000002"]["bioproject_accession"] == "PRJNA200"
    assert rows["SAMN00000003"]["bioproject_accession"] == ""
    assert rows["SAMN00000004"]["bioproject_accession"] == ""
    assert "SAMN00000005" not in rows
    assert not (tmp_path / "unresolved_bioproject_links.tsv").exists()
    assert "unresolved_bioproject_links" not in report.review_worklist_paths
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

    rows = _read_rows(extracted)
    assert rows["SAMN00000001"]["bioproject_accession"] == "PRJNA900"
    assert rows["SAMN00000002"]["bioproject_accession"] == "PRJNA299923"
    assert rows["SAMN00000003"]["bioproject_accession"] == "PRJNA100"
    assert rows["SAMN00000004"]["bioproject_accession"] == ""
    assert rows["SAMN00000005"]["bioproject_accession"] == "PRJNA299923||PRJNA299981"
    assert rows["SAMN00000006"]["bioproject_accession"] == "PRJNA800"
    assert [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Linked BioProjects")
    ] == [
        "Linked BioProjects resolved by ID: 1, by label: 2, by submission_id: 3, dropped: 1",
    ]


def test_extraction_publishes_bulk_report_projects_beside_the_linked_ones(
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
    assert rows["SAMN00000001"]["bioproject_accession"] == "PRJEB300||PRJNA100||PRJNA200"
    assert rows["SAMN00000002"]["bioproject_accession"] == "PRJNA100"
    assert rows["SAMEA00000003"]["bioproject_accession"] == "PRJEB300"
    assert rows["SAMEA00000004"]["bioproject_accession"] == "PRJNA900"
    assert rows["SAMD00000005"]["bioproject_accession"] == ""
    assert rows["SAMN00000006"]["bioproject_accession"] == "PRJNA100"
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


def test_extraction_counts_published_projects_the_snapshot_lacks(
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

    rows = _read_rows(extracted)
    assert rows["SAMN00000001"]["bioproject_accession"] == "PRJNA777"
    assert rows["SAMN00000003"]["bioproject_accession"] == "PRJNA888"
    assert rows["SAMN00000004"]["bioproject_accession"] == "PRJNA100"
    assert rows["SAMN00000005"]["bioproject_accession"] == "PRJNA555"
    assert [
        record.getMessage() for record in caplog.records if "absent from" in record.getMessage()
    ] == [
        "Published BioProjects absent from the BioProject snapshot: 3, on 4 records",
    ]


def test_equivalent_link_and_project_order_produces_byte_stable_data_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(tmp_path, [("SAMN00000001", "ecoli")])
    sample_template = """\
<BioSampleSet><BioSample accession="SAMN00000001">
  <Attributes><Attribute attribute_name="isolation_source">soil</Attribute></Attributes>
  <Links>{links}</Links>
</BioSample></BioSampleSet>
"""
    long_tail = "Z" * 5000
    project_one = f"""\
<Package><ArchiveID accession="PRJNA1" id="1" /><ProjectDescr>
  <Title>Mixed <i>Case</i> &amp; complete</Title>
  <Description><p>Alpha &amp; beta</p><ul><li>Gamma</li><li>Delta</li></ul> {long_tail}</Description>
</ProjectDescr></Package>
"""
    project_two = """\
<Package><ArchiveID accession="PRJNA2" id="2" /><ProjectDescr>
  <Title>Second</Title><Description />
  <Relevance><Agricultural>true</Agricultural><Medical>yes</Medical></Relevance>
</ProjectDescr></Package>
"""

    outputs = []
    for stem, links, projects in (
        (
            "ordered_a",
            '<Link target="bioproject">2</Link><Link target="bioproject">1</Link>',
            project_two + project_one,
        ),
        (
            "ordered_b",
            '<Link target="bioproject">1</Link><Link target="bioproject">2</Link>',
            project_one + project_two,
        ),
    ):
        snapshots.replace_contents(
            biosample_xml=sample_template.format(links=links).encode(),
            bioproject_xml=f"<PackageSet>{projects}</PackageSet>".encode(),
        )
        extracted = tmp_path / f"{stem}.tsv"
        run_extraction(output_path=extracted, index_path=index)
        outputs.append(extracted.read_bytes())

    assert outputs[0] == outputs[1]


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

    with extracted.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    assert row["loc_attr_orig"] == "note||geo_loc_name"
    assert row["loc_matched_by"] == "value||name"


@pytest.mark.parametrize(
    "attribute",
    [
        "geographic location (latitude)",
        "geographic location (longitude)",
        "original geographic location (latitude)",
        "original geographic location (longitude)",
        "latitude",
        "longitude",
        "lat",
        "lon",
    ],
)
def test_coordinate_halves_are_selected_for_location(attribute: str) -> None:
    config = SelectionConfig.load(ROOT / "config" / "selection.yaml")

    decision = config.evaluate(attribute=attribute, value="51.34")

    assert [match.target for match in decision.matches] == ["loc"]


@pytest.mark.parametrize(
    "attribute",
    ["latitude start", "latitude end", "longitude start", "longitude end"],
)
def test_transect_endpoints_are_not_selected_for_location(attribute: str) -> None:
    config = SelectionConfig.load(ROOT / "config" / "selection.yaml")

    decision = config.evaluate(attribute=attribute, value="51.34")

    assert decision.matches == ()


def test_a_quoted_duplicate_pair_is_yielded_once() -> None:
    from lxml import etree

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
    from lxml import etree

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
    snapshots = paired_snapshots
    cases = (
        ("atb-bacterium", "1869227", "bacterium", "Escherichia coli", "refinement"),
        ("atb-genus-only", "561", "Escherichia", "Escherichia coli", "refinement"),
        ("atb-genus-sp", "576", "Klebsiella sp.", "Klebsiella pneumoniae", "refinement"),
        (
            "atb-environmental",
            "77133",
            "uncultured bacterium",
            "Escherichia coli",
            "refinement",
        ),
        ("atb-family", "543", "Enterobacteriaceae", "Escherichia coli", "refinement"),
        (
            "atb-group",
            "2890311",
            "Klebsiella/Raoultella group",
            "Klebsiella pneumoniae",
            "refinement",
        ),
        ("atb-mixed", "1427524", "mixed sample", "Escherichia coli", "refinement"),
        ("atb-missing-taxid", None, "Unknown", "Escherichia coli", "refinement"),
        ("atb-unknown-taxid", "9999999", "Unknown", "Escherichia coli", "refinement"),
        (
            "atb-merged-refinement",
            "990001",
            "Klebsiella sp.",
            "Klebsiella pneumoniae",
            "refinement",
        ),
        (
            "atb-same-genus",
            "208962",
            "Escherichia albertii",
            "Escherichia coli",
            "same_genus_override",
        ),
        (
            "atb-same-genus-also-taxid",
            "623",
            "Shigella flexneri",
            "Escherichia coli",
            "same_genus_override",
        ),
        (
            "atb-same-genus-below-species",
            "208964",
            "Escherichia albertii strain X",
            "Escherichia coli",
            "same_genus_override",
        ),
        (
            "atb-merged-same-genus",
            "990002",
            "Escherichia albertii",
            "Escherichia coli",
            "same_genus_override",
        ),
        (
            "atb-cross-genus",
            "28901",
            "Salmonella enterica",
            "Escherichia coli",
            "cross_genus_override",
        ),
        (
            "atb-wrong-genus-sp",
            "576",
            "Klebsiella sp.",
            "Escherichia coli",
            "cross_genus_override",
        ),
        (
            "atb-wrong-domain-env",
            "100272",
            "uncultured eukaryote",
            "Escherichia coli",
            "cross_genus_override",
        ),
        (
            "atb-merged-cross-genus",
            "990003",
            "Salmonella enterica",
            "Escherichia coli",
            "cross_genus_override",
        ),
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
        for accession, taxid, name, _, _ in cases
    )
    snapshots.replace_contents(
        biosample_xml=f"<BioSampleSet>{sample_xml}</BioSampleSet>".encode(),
        bioproject_xml=b"<PackageSet />",
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(
        tmp_path,
        [(accession, "NA", "true", atb_species) for accession, _, _, atb_species, _ in cases],
        columns=("accession", "taxon_biosample", "in_atb", "atb_species"),
    )
    extracted = tmp_path / "extracted.tsv"

    run_extraction(output_path=extracted, index_path=index)

    rows = _read_rows(extracted)
    for accession, _, _, _, expected_match in cases:
        assert rows[accession]["taxon_match"] == expected_match, accession


def test_extraction_classifies_registered_overrides_using_ncbi_genus_ancestors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
    write_taxonomy_dumps,
) -> None:
    registry = TaxonRegistry(
        schema_version=1,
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


def test_extraction_resolves_merged_dmp_fallback_and_warns_when_absent(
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

    fallback_output = tmp_path / "fallback.tsv"
    run_extraction(
        output_path=fallback_output,
        index_path=index,
        nodes_dmp=taxonomy_without_merged.nodes_dmp,
        names_dmp=taxonomy_without_merged.names_dmp,
    )
    assert _read_rows(fallback_output)["retired"]["taxon_match"] == "same_genus_override"

    missing_merged = tmp_path / "missing_merged.dmp"
    monkeypatch.setattr(paths, "DEFAULT_MERGED_DMP", missing_merged)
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
