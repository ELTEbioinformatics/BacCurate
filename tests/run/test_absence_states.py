"""Protect the distinct absence states serialized in the standardized dataset."""

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from instructor.core import InstructorRetryException
from pydantic import BaseModel, ValidationError

from baccurate.adapters.llm.client import LLMSettings
from baccurate.extraction.selection import SelectionConfig, SelectionDecision, SelectionEvent
from baccurate.extraction.taxon_assignment import SEQUENCE_COLUMNS, TAXON_COLUMNS
from baccurate.run.dataset_builder import (
    DatasetBuilder,
    DatasetBuildRequest,
)
from baccurate.run.statistics import DatasetBuildStatistics, InventedLabelStatistics
from baccurate.standardization.host import HostConfig, HostStandardizer
from baccurate.standardization.host_lineage import HostLineage
from baccurate.standardization.isolation_source import (
    IsolationSourceDiagnostic,
    IsolationSourceStandardizer,
)
from baccurate.standardization.isolation_source_config import (
    IsolationSourceConfig,
)
from baccurate.standardization.isolation_source_ontology import IsolationSourceOntology
from baccurate.standardization.location import (
    LocationConfig,
    LocationDiagnostic,
    LocationStandardizer,
)
from baccurate.targets import (
    LOCATION_NAME_MATCH,
    StandardizationTarget,
)
from baccurate.taxon_registry.registry import load_taxon_registry
from tests.conftest import SUBMITTED_ECOLI, UNLISTED_SUBMITTED_AS_ECOLI

ROOT = Path(__file__).parents[2]
SELECTION_CONFIG_PATH = ROOT / "config" / "selection.yaml"
LOCATION_CONFIG_PATH = ROOT / "config" / "location.yaml"
ISOLATION_SOURCE_CONFIG_PATH = ROOT / "config" / "isolation_source.yaml"

DATE_COLUMNS = (
    "date_attr_orig",
    "date_val_orig",
    "date_start",
    "date_end",
    "date_record",
    "date_precision",
    "date_structure",
    "date_diagnostics",
)
LOCATION_COLUMNS = (
    "loc_attr_orig",
    "loc_val_orig",
    "loc_country",
    "loc_un_region",
    "loc_sublocation",
    "loc_latitude",
    "loc_longitude",
    "loc_resolution",
    "loc_diagnostics",
)
LOCATION_ANSWER_COLUMNS = LOCATION_COLUMNS[2:-1]
ISOLATION_SOURCE_COLUMNS = (
    "iso_attr_orig",
    "iso_val_orig",
    "iso_source_type",
    "iso_body_product",
    "iso_body_site",
    "iso_lesion",
    "iso_environmental_material",
    "iso_facility",
    "iso_sampled_object",
    "iso_food_type",
    "iso_host_disease",
    "iso_term_ids",
    "iso_external_ids",
    "iso_match_route",
)
ISOLATION_SOURCE_FACET_COLUMNS = ISOLATION_SOURCE_COLUMNS[2:-3]
HOST_COLUMNS = (
    "host_attr_orig",
    "host_val_orig",
    "host_taxid",
    "host_scientific_name",
    "host_rank",
    "host_common_names",
    "host_lineage_names",
    "host_lineage_taxids",
    "host_lineage_ranks",
    "host_match_route",
    "host_diagnostics",
)


@dataclass(frozen=True, slots=True)
class _BuiltDataset:
    columns: tuple[str, ...]
    records: tuple[dict[str, str], ...]
    statistics: DatasetBuildStatistics
    content: bytes


@pytest.fixture(scope="module")
def selection_config() -> SelectionConfig:
    return SelectionConfig.load(SELECTION_CONFIG_PATH)


@pytest.fixture
def build_dataset(
    make_extracted_metadata_files,
) -> Callable[..., _BuiltDataset]:
    def build(
        rows: Sequence[Mapping[str, str]],
        targets: tuple[StandardizationTarget, ...],
        *,
        name: str = "extracted",
        location_config: LocationConfig | None = None,
        host_config: HostConfig | None = None,
        isolation_source_config: IsolationSourceConfig | None = None,
        location_standardizer_factory: Callable[..., LocationStandardizer] | None = None,
        host_standardizer_factory: Callable[..., HostStandardizer] | None = None,
        isolation_source_standardizer_factory: Callable[..., IsolationSourceStandardizer]
        | None = None,
    ) -> _BuiltDataset:
        files = make_extracted_metadata_files(name, rows)
        destination = files.extracted_metadata_path.parent / "final.tsv"
        statistics = DatasetBuilder(
            location_standardizer_factory=location_standardizer_factory,
            host_standardizer_factory=host_standardizer_factory,
            host_lineage_factory=lambda *_paths: SimpleNamespace(
                enrich=lambda _taxid: HostLineage(
                    common_names="",
                    lineage_names="",
                    lineage_taxids="",
                    lineage_ranks="",
                    rank="",
                ),
                is_descendant_or_self=lambda _taxid, _ancestor: False,
            ),
            isolation_source_standardizer_factory=isolation_source_standardizer_factory,
        ).build(
            DatasetBuildRequest(
                extracted_metadata=files.extracted_metadata_path,
                biosample_manifest_path=files.biosample_manifest_path,
                bioproject_manifest_path=files.bioproject_manifest_path,
                requested_taxa=("ecoli",),
                requested_targets=targets,
                final_destination=destination,
                taxon_registry=load_taxon_registry(),
                host_config=host_config,
                location_config=location_config,
                isolation_source_config=isolation_source_config,
                isolation_source_reasoning_destination=destination.with_name("reasoning.jsonl"),
                llm_settings=LLMSettings(None, None, "test-model"),
                disable_progress=True,
            )
        )
        with destination.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="	")
            records = tuple(dict(record) for record in reader)
            columns = tuple(reader.fieldnames or ())
        return _BuiltDataset(columns, records, statistics, destination.read_bytes())

    return build


def _dated_record(accession: str, **metadata: str) -> dict[str, str]:
    return {
        **SUBMITTED_ECOLI,
        "accession": accession,
        "bioproject_accession": "",
        "date_attr_orig": "collection_date",
        "date_val_orig": "2020-01-02",
        "date_category": "c",
        "loc_matched_by": _name_match_flags(metadata.get("loc_attr_orig", "")),
        **metadata,
    }


def _name_match_flags(loc_attr_orig: str) -> str:
    """Flag every location pair as matched by its attribute name."""
    if not loc_attr_orig:
        return ""
    return "||".join(LOCATION_NAME_MATCH for _ in loc_attr_orig.split("||"))


def test_taxon_columns_pass_through_from_extracted_metadata(
    build_dataset,
) -> None:
    passed_through = {
        "taxon": "Salmonella enterica",
        "ncbi_organism": "Escherichia coli",
        "ani_species": "Salmonella enterica",
        "in_atb": "true",
        "atb_species": "Escherichia coli",
        "taxon_source": "ncbi_ani",
        "taxon_match": "unlisted_taxon",
    }
    built = build_dataset(
        [_dated_record("UNLISTED", **passed_through)],
        (StandardizationTarget.DATE,),
    )

    assert {column: built.records[0][column] for column in passed_through} == passed_through


def test_sequence_columns_pass_through_from_extracted_metadata(build_dataset) -> None:
    passed_through = {
        "sra_run_accessions": "SRR1||SRR2",
        "sra_library_strategies": "WGS||WGS",
        "sra_platforms": "OXFORD_NANOPORE||unknown",
        "refseq_assembly_accessions": "GCF_1.1",
    }
    built = build_dataset(
        [_dated_record("LINKED", **passed_through), _dated_record("UNLINKED")],
        (StandardizationTarget.DATE,),
    )

    absent = dict.fromkeys(SEQUENCE_COLUMNS, "")
    assert [
        {column: record[column] for column in SEQUENCE_COLUMNS} for record in built.records
    ] == [
        absent | passed_through,
        absent,
    ]


def _location_config() -> LocationConfig:
    return LocationConfig.load(LOCATION_CONFIG_PATH)


def _location_standardizer(config: LocationConfig, _logger: object) -> LocationStandardizer:
    return LocationStandardizer(config)


def _minimal_host_components(tmp_path: Path) -> tuple[HostConfig, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    taxonomy_path = tmp_path / "taxonomy.tsv"
    taxonomy_path.write_text(
        "taxid\trank\tscientific_name\tsynonym\tgenbank_common_name\tcommon_name\tcomments\n"
        "9606\tspecies\tHomo sapiens\t\t\t\t\n",
        encoding="utf-8",
    )
    return (
        HostConfig(
            schema_version=3,
            ignored_substrings=(),
            isolation_source_keywords=(),
            curated_taxa=(),
            value_rejection_entries=(),
            value_rejections=(),
        ),
        taxonomy_path,
    )


def test_published_dates_separate_the_collection_date_from_the_record_date(
    build_dataset,
) -> None:
    built = build_dataset(
        [
            _dated_record(
                "RECORD_DATE_ONLY",
                date_attr_orig="submission_date||publication_date",
                date_val_orig="2019||2019",
                date_category="f||f",
            ),
            _dated_record("COLLECTION_DATE_ONLY"),
            _dated_record(
                "BOTH_DATES",
                date_attr_orig="collection_date||submission_date",
                date_val_orig="2020-01-02||2019",
                date_category="c||f",
            ),
            _dated_record(
                "NO_USABLE_DATE",
                date_attr_orig="collection_date",
                date_val_orig="circa 2019",
                date_category="c",
            ),
        ],
        (StandardizationTarget.DATE,),
    )

    published = {record["accession"]: record for record in built.records}
    assert "NO_USABLE_DATE" not in published
    assert tuple(published["RECORD_DATE_ONLY"][column] for column in DATE_COLUMNS) == (
        "submission_date||publication_date",
        "2019||2019",
        "",
        "",
        "2019-01-01",
        "",
        "",
        "",
    )
    assert tuple(published["COLLECTION_DATE_ONLY"][column] for column in DATE_COLUMNS) == (
        "collection_date",
        "2020-01-02",
        "2020-01-02",
        "2020-01-02",
        "",
        "day",
        "single_value",
        "",
    )
    assert tuple(published["BOTH_DATES"][column] for column in DATE_COLUMNS) == (
        "collection_date||submission_date",
        "2020-01-02||2019",
        "2020-01-02",
        "2020-01-02",
        "2019-01-01",
        "day",
        "single_value",
        "",
    )


def _isolation_source_config(tmp_path: Path) -> IsolationSourceConfig:
    tmp_path.mkdir(parents=True, exist_ok=True)
    return replace(
        IsolationSourceConfig.load(
            ROOT / "tests" / "fixtures" / "standardization" / "isolation_source.yaml"
        ),
        cache_db_path=tmp_path / "isolation-source-cache.db",
    )


def _build_isolation_source_dataset(
    build_dataset,
    tmp_path: Path,
    rows: Sequence[Mapping[str, str]],
) -> _BuiltDataset:
    host_config, taxonomy_path = _minimal_host_components(tmp_path)
    isolation_source_config = _isolation_source_config(tmp_path)
    return build_dataset(
        rows,
        (StandardizationTarget.DATE, StandardizationTarget.ISOLATION_SOURCE),
        host_config=host_config,
        isolation_source_config=isolation_source_config,
        host_standardizer_factory=lambda config, _logger: HostStandardizer(
            config,
            taxonomy_path,
        ),
        isolation_source_standardizer_factory=(
            lambda config, logger: IsolationSourceStandardizer(
                config,
                client=None,
                llm_settings=LLMSettings(None, None, "test-model"),
                result_logger=logger,
            )
        ),
    )


def test_isolation_source_outcome_projects_every_column_in_facet_order(
    tmp_path: Path,
    build_dataset,
) -> None:
    host_config, taxonomy_path = _minimal_host_components(tmp_path)
    isolation_source_config = replace(
        IsolationSourceConfig.load(ISOLATION_SOURCE_CONFIG_PATH),
        cache_db_path=tmp_path / "faceted-isolation-source-cache.db",
    )
    built = build_dataset(
        [
            _dated_record(
                "FACETED_SOURCE",
                iso_attr_orig="material||site||lesion",
                iso_val_orig="pus||liver||abscess",
            )
        ],
        (StandardizationTarget.DATE, StandardizationTarget.ISOLATION_SOURCE),
        host_config=host_config,
        isolation_source_config=isolation_source_config,
        host_standardizer_factory=lambda config, _logger: HostStandardizer(
            config,
            taxonomy_path,
        ),
        isolation_source_standardizer_factory=(
            lambda config, logger: IsolationSourceStandardizer(
                config,
                client=None,
                llm_settings=LLMSettings(None, None, "test-model"),
                result_logger=logger,
            )
        ),
    )

    assert tuple(column for column in built.columns if column.startswith("iso_")) == (
        "iso_attr_orig",
        "iso_val_orig",
        "iso_source_type",
        "iso_body_product",
        "iso_body_site",
        "iso_lesion",
        "iso_environmental_material",
        "iso_facility",
        "iso_sampled_object",
        "iso_food_type",
        "iso_host_disease",
        "iso_term_ids",
        "iso_external_ids",
        "iso_match_route",
    )
    assert tuple(built.records[0][column] for column in ISOLATION_SOURCE_COLUMNS[:-2]) == (
        "material||site||lesion",
        "pus||liver||abscess",
        "host-associated",
        "body fluid||pus",
        "digestive system||liver",
        "abscess",
        "NA",
        "NA",
        "NA",
        "NA",
        "NA",
        ("BACC:0000001||BACC:0000009||BACC:0000017||BACC:0000113||BACC:0000057||BACC:0000063"),
    )
    assert built.records[0]["iso_match_route"] == "direct_match"
    facet_labels = tuple(
        label
        for column in ISOLATION_SOURCE_FACET_COLUMNS
        for label in built.records[0][column].split("||")
        if label != "NA"
    )
    term_id_by_label = {
        term.label: term.term_id for term in isolation_source_config.ontology.terms.values()
    }
    assert tuple(term_id_by_label[label] for label in facet_labels) == tuple(
        built.records[0]["iso_term_ids"].split("||")
    )
    exact_match_ids = isolation_source_config.ontology.exact_match_ids
    assert built.records[0]["iso_external_ids"].split("||") == [
        exact_match_ids[term_id]
        for term_id in built.records[0]["iso_term_ids"].split("||")
        if term_id in exact_match_ids
    ]


def test_equivalent_vocabulary_order_produces_byte_stable_dataset(
    tmp_path: Path, build_dataset
) -> None:
    source_ontology = ROOT / "tests" / "fixtures" / "standardization" / "ontology"
    built_datasets: list[_BuiltDataset] = []

    for name, reverse_order in (("ordered_a", False), ("ordered_b", True)):
        build_root = tmp_path / name
        ontology_directory = build_root / "ontology"
        shutil.copytree(source_ontology, ontology_directory)
        if reverse_order:
            terms_path = ontology_directory / "terms.tsv"
            lines = terms_path.read_text(encoding="utf-8").splitlines()
            terms_path.write_text(
                "\n".join((lines[0], *reversed(lines[1:]))) + "\n",
                encoding="utf-8",
            )
            facets_path = ontology_directory / "facets.yaml"
            facet_document = yaml.safe_load(facets_path.read_text(encoding="utf-8"))
            facet_document["facets"] = dict(reversed(tuple(facet_document["facets"].items())))
            facets_path.write_text(
                yaml.safe_dump(facet_document, sort_keys=False),
                encoding="utf-8",
            )

        host_config, taxonomy_path = _minimal_host_components(build_root)
        isolation_source_config = replace(
            _isolation_source_config(build_root),
            ontology_directory=ontology_directory,
            ontology=IsolationSourceOntology.load(ontology_directory),
        )
        built_datasets.append(
            build_dataset(
                [
                    _dated_record(
                        "DETERMINISTIC_TERM_DERIVATION",
                        iso_attr_orig="specimen||isolation_source||anatomical_site",
                        iso_val_orig="blood||stool||rectal swab",
                    )
                ],
                (StandardizationTarget.DATE, StandardizationTarget.ISOLATION_SOURCE),
                name=f"{name}_extracted",
                host_config=host_config,
                isolation_source_config=isolation_source_config,
                host_standardizer_factory=lambda config, _logger, taxonomy_path=taxonomy_path: (
                    HostStandardizer(
                        config,
                        taxonomy_path,
                    )
                ),
                isolation_source_standardizer_factory=(
                    lambda config, logger: IsolationSourceStandardizer(
                        config,
                        client=None,
                        llm_settings=LLMSettings(None, None, "test-model"),
                        result_logger=logger,
                    )
                ),
            )
        )

    assert built_datasets[0].content == built_datasets[1].content


@pytest.fixture
def fake_llm_isolation_source_factory(
    fake_llm_client,
) -> Callable[..., IsolationSourceStandardizer]:
    def build(config: IsolationSourceConfig, logger: object) -> IsolationSourceStandardizer:
        standardizer = IsolationSourceStandardizer(
            config,
            client=None,
            llm_settings=LLMSettings(None, None, "test-model"),
            result_logger=logger,
        )
        standardizer.pipeline.client = fake_llm_client
        return standardizer

    return build


def test_failed_isolation_source_classification_skips_record_and_continues(
    tmp_path: Path,
    build_dataset,
    fake_llm_client,
    fake_llm_isolation_source_factory,
) -> None:
    invalid_answer = fake_llm_client.answer(
        reasoning="The sample names an unsupported anatomical site.",
        evidence_level="sample",
        source_type="animal host",
        body_site=["nasal cavity"],
    )
    valid_answer = fake_llm_client.answer(
        reasoning="The second response is valid.",
        evidence_level="sample",
        source_type="environmental",
    )

    def respond(response_model: type[BaseModel]) -> object:
        if len(fake_llm_client.calls) == 1:
            for _ in range(3):
                with pytest.raises(ValidationError):
                    response_model.model_validate(invalid_answer)
            raise InstructorRetryException(
                "invalid structured response",
                n_attempts=4,
                total_usage=0,
            )
        with pytest.raises(ValidationError):
            response_model.model_validate(invalid_answer)
        return response_model.model_validate(valid_answer)

    fake_llm_client.behavior = respond
    host_config, taxonomy_path = _minimal_host_components(tmp_path)
    isolation_source_config = _isolation_source_config(tmp_path)

    built = build_dataset(
        [
            _dated_record(
                "FAILED_CLASSIFICATION",
                iso_attr_orig="isolation_source",
                iso_val_orig="unresolved material",
            ),
            _dated_record(
                "RECOVERED_CLASSIFICATION",
                iso_attr_orig="isolation_source",
                iso_val_orig="unresolved material",
            ),
        ],
        (StandardizationTarget.DATE, StandardizationTarget.ISOLATION_SOURCE),
        host_config=host_config,
        isolation_source_config=isolation_source_config,
        host_standardizer_factory=lambda config, _logger: HostStandardizer(
            config,
            taxonomy_path,
        ),
        isolation_source_standardizer_factory=fake_llm_isolation_source_factory,
    )

    records = {record["accession"]: record for record in built.records}
    assert tuple(records) == ("FAILED_CLASSIFICATION", "RECOVERED_CLASSIFICATION")
    assert tuple(
        records["FAILED_CLASSIFICATION"][column] for column in ISOLATION_SOURCE_COLUMNS
    ) == ("",) * len(ISOLATION_SOURCE_COLUMNS)
    assert records["RECOVERED_CLASSIFICATION"]["iso_source_type"] == "environmental"
    assert records["RECOVERED_CLASSIFICATION"]["iso_term_ids"] == "BACC:0000004"
    assert [call["max_retries"] for call in fake_llm_client.calls] == [3, 3]
    assert built.statistics.isolation_source is not None
    assert built.statistics.isolation_source.by_taxon.keys() == {"ecoli"}
    assert built.statistics.isolation_source.aggregate.rejected == 1
    assert built.statistics.isolation_source.aggregate.standardized == 1
    assert built.statistics.isolation_source.aggregate.diagnostics == {
        IsolationSourceDiagnostic.CLASSIFICATION_FAILURE: 1,
        IsolationSourceDiagnostic.LLM_CALL: 1,
    }
    assert built.statistics.isolation_source.aggregate.invented_labels == {
        "body_site": {
            "nasal cavity": InventedLabelStatistics(
                occurrences=4,
                accessions={
                    "FAILED_CLASSIFICATION": 3,
                    "RECOVERED_CLASSIFICATION": 1,
                },
            )
        }
    }


def test_unlisted_records_are_counted_apart_and_keep_their_values(
    tmp_path: Path,
    build_dataset,
    fake_llm_client,
    fake_llm_isolation_source_factory,
) -> None:
    def respond(response_model: type[BaseModel]) -> object:
        answer = fake_llm_client.answer(evidence_level="sample", source_type="environmental")
        with pytest.raises(ValidationError):
            response_model.model_validate({**answer, "body_site": ["nasal cavity"]})
        return response_model.model_validate(answer)

    fake_llm_client.behavior = respond
    host_config, taxonomy_path = _minimal_host_components(tmp_path)
    built = build_dataset(
        [
            _dated_record(
                accession,
                loc_attr_orig="geo_loc_name",
                loc_val_orig="Germany",
                host_attr_orig="host",
                host_val_orig="Homo sapiens",
                iso_attr_orig="isolation_source",
                iso_val_orig=f"material {accession}",
                **taxon_values,
            )
            for accession, taxon_values in (
                ("REGISTERED", {}),
                ("UNLISTED", UNLISTED_SUBMITTED_AS_ECOLI),
            )
        ],
        tuple(StandardizationTarget),
        location_config=_location_config(),
        host_config=host_config,
        isolation_source_config=_isolation_source_config(tmp_path),
        location_standardizer_factory=_location_standardizer,
        host_standardizer_factory=lambda config, _logger: HostStandardizer(config, taxonomy_path),
        isolation_source_standardizer_factory=fake_llm_isolation_source_factory,
    )

    statistics = built.statistics
    for target in (
        statistics.date,
        statistics.location,
        statistics.host,
        statistics.isolation_source,
    ):
        assert {
            group: (counts.processed, counts.standardized)
            for group, counts in target.by_taxon.items()
        } == {"ecoli": (1, 1), "unlisted": (1, 1)}
    for group, accession in (("ecoli", "REGISTERED"), ("unlisted", "UNLISTED")):
        labels = statistics.isolation_source.by_taxon[group].invented_labels
        assert labels["body_site"]["nasal cavity"].accessions == {accession: 1}

    ignored = {"accession", *TAXON_COLUMNS, "iso_val_orig"}
    registered, unlisted = (
        {column: value for column, value in record.items() if column not in ignored}
        for record in built.records
    )
    assert unlisted == registered

    reasoning = (tmp_path / "extracted" / "reasoning.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["taxon_key"] for line in reasoning.splitlines()] == ["ecoli"] * 2


def test_unrequested_targets_omit_columns_instead_of_serializing_empty(
    build_dataset,
) -> None:
    built = build_dataset(
        [_dated_record("DATE_ONLY")],
        (StandardizationTarget.DATE,),
    )

    assert built.columns == (
        "accession",
        "bioproject",
        *SEQUENCE_COLUMNS,
        *TAXON_COLUMNS,
        *DATE_COLUMNS,
    )
    unrequested_columns = LOCATION_COLUMNS + ISOLATION_SOURCE_COLUMNS + HOST_COLUMNS
    assert not (set(unrequested_columns) & set(built.columns))


def test_absent_bioproject_link_serializes_as_empty_not_na(build_dataset) -> None:
    built = build_dataset(
        [_dated_record("NO_BIOPROJECT")],
        (StandardizationTarget.DATE,),
    )

    assert built.records[0]["bioproject"] == ""


def test_absent_sublocation_serializes_as_na_not_empty(build_dataset) -> None:
    built = build_dataset(
        [
            _dated_record(
                "NO_SUBLOCATION",
                loc_attr_orig="geo_loc_name",
                loc_val_orig="Germany",
            ),
            _dated_record(
                "WITH_SUBLOCATION",
                loc_attr_orig="geo_loc_name",
                loc_val_orig="Germany: Berlin",
            ),
        ],
        (StandardizationTarget.DATE, StandardizationTarget.LOCATION),
        location_config=_location_config(),
        location_standardizer_factory=_location_standardizer,
    )
    records = {record["accession"]: record for record in built.records}

    assert records["NO_SUBLOCATION"]["loc_sublocation"] == "NA"
    assert records["WITH_SUBLOCATION"]["loc_sublocation"] == "Berlin"


def test_absent_un_region_serializes_as_na_not_empty_for_resolved_country(
    build_dataset,
) -> None:
    """A reviewed mapping may name a water body, which has no UN region."""
    built = build_dataset(
        [
            _dated_record(
                "NO_UN_REGION",
                loc_attr_orig="geo_loc_name",
                loc_val_orig="Baltic Sea",
            )
        ],
        (StandardizationTarget.DATE, StandardizationTarget.LOCATION),
        location_config=_location_config(),
        location_standardizer_factory=_location_standardizer,
    )

    assert built.records[0]["loc_country"] == "Baltic Sea"
    assert built.records[0]["loc_un_region"] == "NA"


def test_a_submitted_pair_with_an_empty_value_keeps_its_slot(build_dataset) -> None:
    built = build_dataset(
        [
            _dated_record(
                "EMPTY_FIRST_VALUE",
                loc_attr_orig="collection_site||geo_loc_name",
                loc_val_orig="||Germany",
            )
        ],
        (StandardizationTarget.DATE, StandardizationTarget.LOCATION),
        location_config=_location_config(),
        location_standardizer_factory=_location_standardizer,
    )

    record = built.records[0]
    assert record["loc_attr_orig"] == "collection_site||geo_loc_name"
    assert record["loc_val_orig"] == "||Germany"


def test_rejected_locations_publish_evidence_and_diagnostics_with_empty_answer_columns(
    build_dataset,
) -> None:
    built = build_dataset(
        [
            _dated_record(
                "UNRESOLVED",
                loc_attr_orig="lat_lon",
                loc_val_orig="999, 999",
            ),
            _dated_record("ABSENT", loc_attr_orig="", loc_val_orig=""),
            _dated_record(
                "OUTSIDE_INSDC",
                loc_attr_orig="geo_loc_name",
                loc_val_orig="Vatican",
            ),
        ],
        (StandardizationTarget.DATE, StandardizationTarget.LOCATION),
        location_config=_location_config(),
        location_standardizer_factory=_location_standardizer,
    )

    assert len(built.records) == 3
    records = {record["accession"]: record for record in built.records}

    for record in built.records:
        assert tuple(record[column] for column in LOCATION_ANSWER_COLUMNS) == ("",) * len(
            LOCATION_ANSWER_COLUMNS
        )
        assert record["date_start"] == "2020-01-02"

    # A rejected record keeps its selected pairs and its diagnostics.
    assert records["UNRESOLVED"]["loc_attr_orig"] == "lat_lon"
    assert records["UNRESOLVED"]["loc_val_orig"] == "999, 999"
    assert records["UNRESOLVED"]["loc_diagnostics"] == "unresolved_place"

    assert records["ABSENT"]["loc_attr_orig"] == ""
    assert records["ABSENT"]["loc_val_orig"] == ""
    assert records["ABSENT"]["loc_diagnostics"] == ""

    assert records["OUTSIDE_INSDC"]["loc_attr_orig"] == "geo_loc_name"
    assert records["OUTSIDE_INSDC"]["loc_val_orig"] == "Vatican"
    assert records["OUTSIDE_INSDC"]["loc_diagnostics"] == "unmappable_result||unresolved_place"

    assert built.statistics.location is not None
    assert built.statistics.location.aggregate.rejected == 3
    assert built.statistics.location.aggregate.diagnostics == {
        LocationDiagnostic.UNMAPPABLE_RESULT: 1,
        LocationDiagnostic.UNRESOLVED_PLACE: 2,
    }


def test_standardized_location_publishes_its_diagnostics_in_the_same_column(
    build_dataset,
) -> None:
    built = build_dataset(
        [
            _dated_record(
                "STANDARDIZED_WITH_CONFLICT",
                loc_attr_orig="geo_loc_name||collection_site",
                loc_val_orig="Germany||unreviewed site 8841",
            )
        ],
        (StandardizationTarget.DATE, StandardizationTarget.LOCATION),
        location_config=_location_config(),
        location_standardizer_factory=_location_standardizer,
    )

    record = built.records[0]
    assert record["loc_country"] == "Germany"
    assert record["loc_diagnostics"] == "unresolved_place"


def test_standardized_location_reports_a_pair_resolved_outside_the_insdc_list(
    build_dataset,
) -> None:
    # The coordinate lies inside the Vatican map unit. The Vatican is not a valid
    # INSDC location, so standardization uses `geo_loc_name` alone.
    built = build_dataset(
        [
            _dated_record(
                "STANDARDIZED_WITH_UNMAPPABLE_PAIR",
                loc_attr_orig="geo_loc_name||lat_lon",
                loc_val_orig="Italy: Milan||41.9038 N 12.4536 E",
            )
        ],
        (StandardizationTarget.DATE, StandardizationTarget.LOCATION),
        location_config=_location_config(),
        location_standardizer_factory=_location_standardizer,
    )

    record = built.records[0]
    assert record["loc_resolution"] == "insdc_term"
    assert (record["loc_country"], record["loc_sublocation"]) == ("Italy", "Milan")
    assert (record["loc_latitude"], record["loc_longitude"]) == ("41.9038", "12.4536")
    assert record["loc_diagnostics"] == "unmappable_result||unresolved_place"


def test_unfilled_isolation_source_facets_serialize_as_na_not_empty(
    tmp_path: Path,
    build_dataset,
) -> None:
    built = _build_isolation_source_dataset(
        build_dataset,
        tmp_path,
        [
            _dated_record(
                "NO_IDENTIFIER",
                iso_attr_orig="isolation_source",
                iso_val_orig="environmental",
            )
        ],
    )

    assert built.records[0]["iso_source_type"] == "environmental"
    assert (
        tuple(built.records[0][column] for column in ISOLATION_SOURCE_FACET_COLUMNS[1:])
        == ("NA",) * 8
    )
    assert built.records[0]["iso_term_ids"] == "BACC:0000004"


def test_classified_source_with_no_applicable_facet_serializes_as_na(
    tmp_path: Path,
    build_dataset,
) -> None:
    built = _build_isolation_source_dataset(
        build_dataset,
        tmp_path,
        [
            _dated_record(
                "EMPTY_FACETS",
                iso_attr_orig="isolation_source",
                iso_val_orig="unmapped submitted material",
            )
        ],
    )

    assert tuple(built.records[0][column] for column in ISOLATION_SOURCE_FACET_COLUMNS) == (
        "NA",
    ) * len(ISOLATION_SOURCE_FACET_COLUMNS)
    assert built.records[0]["iso_term_ids"] == "NA"
    assert built.records[0]["iso_external_ids"] == "NA"
    assert built.records[0]["iso_match_route"] == "NA"
    assert built.statistics.isolation_source is not None
    assert built.statistics.isolation_source.aggregate.diagnostics == {
        IsolationSourceDiagnostic.UNSPECIFIED: 1,
    }


def test_host_absence_and_non_resolution_share_empty_columns_but_run_report_separates_them(
    tmp_path: Path,
    build_dataset,
) -> None:
    host_config, taxonomy_path = _minimal_host_components(tmp_path)
    built = build_dataset(
        [
            _dated_record(
                "HOST_ABSENT",
                host_attr_orig="",
                host_val_orig="",
            ),
            _dated_record(
                "HOST_UNRESOLVED",
                host_attr_orig="host",
                host_val_orig="zzzxxyy submitted host",
            ),
        ],
        (StandardizationTarget.DATE, StandardizationTarget.HOST),
        host_config=host_config,
        host_standardizer_factory=lambda config, _logger: HostStandardizer(
            config,
            taxonomy_path,
        ),
    )

    assert len(built.records) == 2
    assert all(
        tuple(record[column] for column in HOST_COLUMNS) == ("",) * len(HOST_COLUMNS)
        for record in built.records
    )
    assert built.statistics.host is not None
    assert built.statistics.host.aggregate.rejected == 1
    assert built.statistics.host.aggregate.overflow == 1


def test_missing_metadata_is_rejected_before_selection_not_serialized_as_absence(
    selection_config: SelectionConfig,
) -> None:
    decision = selection_config.evaluate(attribute="host", value="unknown")

    assert decision == SelectionDecision(
        "host",
        "unknown",
        (),
        (SelectionEvent("rejected_value", "host", "universal_missing", "host", "unknown"),),
    )
