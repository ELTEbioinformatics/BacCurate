"""BioSample metadata extraction and publication contracts."""

import csv
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import pytest

import baccurate.extraction as extraction
from baccurate import paths
from baccurate.extraction import (
    SEQUENCE_ACCESSION_COLUMNS,
    ExtractionReport,
    SelectionConfig,
)
from baccurate.provenance.extracted_metadata import (
    provenance_path_for,
    validate_extracted_metadata,
)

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
    return extraction.run_extraction(**kwargs)


def _configure_internal_paths(
    monkeypatch: pytest.MonkeyPatch,
    snapshots: _PairedSnapshotPaths,
) -> None:
    monkeypatch.setattr(paths, "DEFAULT_BIOSAMPLE_SNAPSHOT_PATH", snapshots.biosample_snapshot_path)
    monkeypatch.setattr(
        paths, "DEFAULT_BIOPROJECT_SNAPSHOT_PATH", snapshots.bioproject_snapshot_path
    )
    monkeypatch.setattr(paths, "DEFAULT_BIOSAMPLE_MANIFEST_PATH", snapshots.biosample_manifest_path)
    monkeypatch.setattr(
        paths, "DEFAULT_BIOPROJECT_MANIFEST_PATH", snapshots.bioproject_manifest_path
    )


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
        *(column for column in ("in_atb", "atb_species") if column not in columns),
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


def test_extraction_reports_inclusion_routes_for_records_present_in_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paired_snapshots,
) -> None:
    snapshots = paired_snapshots
    snapshots.replace_contents(
        biosample_xml=b"""\
<BioSampleSet>
  <BioSample accession="taxonomy">
    <Description><Organism taxonomy_name="Escherichia coli" /></Description>
    <Attributes><Attribute attribute_name="isolation_source">soil</Attribute></Attributes>
  </BioSample>
  <BioSample accession="atb">
    <Description><Organism taxonomy_name="Escherichia coli O157" /></Description>
    <Attributes><Attribute attribute_name="isolation_source">water</Attribute></Attributes>
  </BioSample>
  <BioSample accession="reassigned">
    <Description><Organism taxonomy_name="Enterococcus faecium" /></Description>
    <Attributes><Attribute attribute_name="isolation_source">blood</Attribute></Attributes>
  </BioSample>
  <BioSample accession="agreeing"><Attributes>
    <Attribute attribute_name="isolation_source">stool</Attribute>
  </Attributes></BioSample>
</BioSampleSet>
""",
        bioproject_xml=b"<PackageSet />",
    )
    _configure_internal_paths(monkeypatch, snapshots)
    index = _write_index(
        tmp_path,
        [
            ("taxonomy", "ecoli", "Escherichia coli", "false", "NA"),
            ("atb", "NA", "NA", "true", "Escherichia coli"),
            ("reassigned", "efaecium", "Enterococcus faecium", "true", "Escherichia coli"),
            ("agreeing", "ecoli", "Escherichia coli", "true", "Escherichia coli"),
            ("absent-from-snapshot", "NA", "NA", "true", "Escherichia coli"),
        ],
        columns=("accession", "taxon_biosample", "organism_value", "in_atb", "atb_species"),
    )
    extracted = tmp_path / "extracted.tsv"

    report = run_extraction(
        output_path=extracted,
        index_path=index,
    )

    # The agreeing record reassigns nothing, so it counts against the NCBI taxonomy route.
    assert report.extracted_record_count == 4
    assert report.inclusion_route_counts == {
        "biosample_taxonomy": 2,
        "allthebacteria": 2,
    }
    published = _read_rows(extracted)
    assert published["reassigned"]["taxon_key"] == "ecoli"
    assert published["reassigned"]["ncbi_organism"] == "Enterococcus faecium"
    assert published["reassigned"]["in_atb"] == "true"
    assert published["reassigned"]["atb_species"] == "Escherichia coli"
    assert published["taxonomy"]["in_atb"] == "false"
    assert published["taxonomy"]["atb_species"] == "NA"
    assert published["atb"]["ncbi_organism"] == "Escherichia coli O157"
    assert published["agreeing"]["ncbi_organism"] == "NA"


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
    index = _write_index(tmp_path)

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
