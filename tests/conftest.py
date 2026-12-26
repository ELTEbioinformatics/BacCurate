"""Shared, fixture-sized resources for BacCurate behavior tests."""

from __future__ import annotations

import csv
import gzip
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from baccurate import snapshots as snapshot_registry
from baccurate.extraction.tables import COLUMNS
from baccurate.provenance.extracted_metadata import (
    ExtractedMetadataProvenance,
    provenance_path_for,
    validate_extracted_metadata,
)
from baccurate.provenance.sha256 import sha256_file
from baccurate.provenance.snapshot_manifest import SnapshotManifest
from baccurate.run.dataset_builder import DatasetBuilder
from baccurate.standardization.host import HostConfig, HostStandardizer
from baccurate.standardization.host_lineage import HostLineage
from baccurate.standardization.isolation_source_config import (
    IsolationSourceConfig,
)
from baccurate.standardization.location import LocationConfig
from baccurate.taxon_registry.registry import TaxonRegistry, load_taxon_registry

CLASSIFIER_FACETS = (
    "source_type",
    "body_product",
    "body_site",
    "lesion",
    "environmental_material",
    "facility",
    "sampled_object",
    "food_type",
    "host_disease",
)

FACET_BY_LABEL = {
    "host-associated": "source_type",
    "animal host": "source_type",
    "environmental": "source_type",
    "blood": "body_product",
    "feces": "body_product",
    "wound": "lesion",
    "soil": "environmental_material",
    "meat product": "food_type",
}

# --- Fixture data structures ---


@dataclass(frozen=True, slots=True)
class StandardizationFixtureResources:
    """Paths to the compact reference and config resources shared by tests."""

    root: Path

    @property
    def ncbi_taxonomy_reference_table(self) -> Path:
        return self.root / "taxonomy.tsv"

    @property
    def isolation_source_ontology_directory(self) -> Path:
        return self.root / "ontology"

    @property
    def geographic_locations(self) -> Path:
        return self.root / "geo_loc_list.txt"

    @property
    def taxon_registry(self) -> Path:
        return self.root / "taxa.yaml"

    @property
    def host_config(self) -> Path:
        return self.root / "host.yaml"

    @property
    def location_config(self) -> Path:
        return self.root / "location.yaml"

    @property
    def isolation_source_config(self) -> Path:
        return self.root / "isolation_source.yaml"

    @property
    def extracted_metadata(self) -> Path:
        return self.root / "extracted.tsv"


@dataclass(frozen=True, slots=True)
class ExtractedMetadataFiles:
    """An extracted metadata TSV, its provenance file and the two manifests it records."""

    extracted_metadata_path: Path
    biosample_manifest_path: Path
    bioproject_manifest_path: Path
    provenance_path: Path

    def replace_contents(self, content: str) -> None:
        """Replace the extracted metadata TSV and rewrite its provenance file to match."""
        self.extracted_metadata_path.write_text(content, encoding="utf-8")
        ExtractedMetadataProvenance.create(
            biosample_manifest_path=self.biosample_manifest_path,
            bioproject_manifest_path=self.bioproject_manifest_path,
            extracted_metadata_path=self.extracted_metadata_path,
        ).write(self.provenance_path)


@dataclass(frozen=True, slots=True)
class PairedSnapshots:
    """Valid BioSample and BioProject snapshots with their manifests."""

    biosample_snapshot_path: Path
    bioproject_snapshot_path: Path
    biosample_manifest_path: Path
    bioproject_manifest_path: Path

    def replace_contents(self, *, biosample_xml: bytes, bioproject_xml: bytes) -> None:
        """Replace both snapshots and rewrite their manifests to match."""
        _write_compressed_snapshot(self.biosample_snapshot_path, biosample_xml)
        _write_compressed_snapshot(self.bioproject_snapshot_path, bioproject_xml)
        _write_manifest(
            self.biosample_manifest_path,
            snapshot_id="biosample-test",
            snapshot_path=self.biosample_snapshot_path,
            retrieved_on=date(2026, 7, 19),
        )
        _write_manifest(
            self.bioproject_manifest_path,
            snapshot_id="bioproject-test",
            snapshot_path=self.bioproject_snapshot_path,
            retrieved_on=date(2026, 7, 19),
        )


class FakeLLMClient:
    """Answer every structured-output request with one scripted behavior and record the request.

    The behavior is a classifier answer, an exception to raise, or a callable that receives the
    response model.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.behavior: object | None = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        behavior = self.behavior
        if behavior is None:
            raise AssertionError("LLM create() was called unexpectedly")
        if isinstance(behavior, Exception):
            raise behavior
        if callable(behavior):
            return behavior(kwargs["response_model"])
        return kwargs["response_model"].model_validate(behavior)

    @staticmethod
    def answer(
        *,
        reasoning: str = "because",
        evidence_level: str = "none",
        **facets: str | list[str] | None,
    ) -> dict[str, object]:
        """Return a classifier answer with an empty list for every facet that is not given."""
        if unknown := facets.keys() - set(CLASSIFIER_FACETS):
            raise TypeError(f"unknown classifier facets: {sorted(unknown)}")
        answer: dict[str, object] = {"reasoning": reasoning, "evidence_level": evidence_level}
        for facet in CLASSIFIER_FACETS:
            labels = facets.get(facet) or []
            answer[facet] = [labels] if isinstance(labels, str) else list(labels)
        return answer

    def respond_with_facets(self, **answer: object) -> None:
        self.behavior = self.answer(**answer)

    def respond_with(self, labels: Sequence[str], **answer: object) -> None:
        facets: dict[str, list[str]] = {}
        for label in labels:
            facets.setdefault(FACET_BY_LABEL[label], []).append(label)
        self.respond_with_facets(**facets, **answer)

    def close(self) -> None:
        pass


@pytest.fixture
def fake_llm_client() -> FakeLLMClient:
    """Return a fake LLM client that fails the test if a request reaches it unscripted."""
    return FakeLLMClient()


# --- Reference and config fixtures ---


@pytest.fixture(scope="session")
def standardization_fixture_resources() -> StandardizationFixtureResources:
    """Return the compact resources used by standardization and dataset-build tests."""
    return StandardizationFixtureResources(Path(__file__).parent / "fixtures" / "standardization")


@pytest.fixture(scope="session")
def fixture_taxon_registry(
    standardization_fixture_resources: StandardizationFixtureResources,
) -> TaxonRegistry:
    """Load the fixture-sized target-taxon registry through its public loader."""
    return load_taxon_registry(standardization_fixture_resources.taxon_registry)


@pytest.fixture(scope="session")
def fixture_host_config(
    standardization_fixture_resources: StandardizationFixtureResources,
    fixture_taxon_registry: TaxonRegistry,
) -> HostConfig:
    """Load fixture host config through the same validation boundary as production config."""
    return HostConfig.load(
        standardization_fixture_resources.host_config,
        fixture_taxon_registry,
    )


@pytest.fixture
def fixture_location_config(
    tmp_path: Path,
    standardization_fixture_resources: StandardizationFixtureResources,
) -> LocationConfig:
    """Load geographic-location config against the fixture INSDC location vocabulary."""
    path = _write_runtime_config(
        standardization_fixture_resources.location_config,
        tmp_path / "location.yaml",
        geo_loc_list_path=standardization_fixture_resources.geographic_locations,
    )
    return LocationConfig.load(path)


@pytest.fixture
def fixture_isolation_source_config(
    tmp_path: Path,
    standardization_fixture_resources: StandardizationFixtureResources,
) -> IsolationSourceConfig:
    """Load isolation-source config against the fixture ontology and a temporary cache."""
    path = _write_runtime_config(
        standardization_fixture_resources.isolation_source_config,
        tmp_path / "isolation_source.yaml",
        ontology_directory=standardization_fixture_resources.isolation_source_ontology_directory,
        cache_db_path=tmp_path / "isolation-source-cache.db",
    )
    return IsolationSourceConfig.load(path)


# --- Extracted metadata fixtures ---


@pytest.fixture
def paired_snapshots(tmp_path: Path) -> PairedSnapshots:
    """Return the default valid snapshot pair on disk."""
    snapshots = PairedSnapshots(
        biosample_snapshot_path=tmp_path / "biosamples.xml.gz",
        bioproject_snapshot_path=tmp_path / "bioproject.xml.gz",
        biosample_manifest_path=tmp_path / "biosample.yaml",
        bioproject_manifest_path=tmp_path / "bioproject.yaml",
    )
    snapshots.replace_contents(
        biosample_xml=b"<BioSampleSet />",
        bioproject_xml=b"<PackageSet />",
    )
    return snapshots


@pytest.fixture
def make_extracted_metadata_files(
    tmp_path: Path,
    standardization_fixture_resources: StandardizationFixtureResources,
    fixture_isolation_source_config: IsolationSourceConfig,
) -> Callable[..., ExtractedMetadataFiles]:
    """Build deterministic extracted metadata files with a valid provenance file."""

    def build(
        name: str = "extracted",
        extracted_rows: Sequence[Mapping[str, object]] | None = None,
    ) -> ExtractedMetadataFiles:
        files_dir = tmp_path / name
        files_dir.mkdir()
        extracted_metadata = files_dir / "extracted.tsv"

        if extracted_rows is None:
            shutil.copyfile(
                standardization_fixture_resources.extracted_metadata,
                extracted_metadata,
            )
        else:
            _write_extracted_metadata(extracted_metadata, extracted_rows)
        biosample_snapshot_path = files_dir / "biosample.xml.gz"
        biosample_snapshot_path.write_bytes(b"fixture BioSample source\n")
        bioproject_snapshot_path = files_dir / "bioproject.xml.gz"
        bioproject_snapshot_path.write_bytes(b"fixture BioProject source\n")
        biosample_manifest_path = _write_manifest(
            files_dir / "biosample.yaml",
            snapshot_id="fixture-biosample-2026-01-01",
            snapshot_path=biosample_snapshot_path,
        )
        bioproject_manifest_path = _write_manifest(
            files_dir / "bioproject.yaml",
            snapshot_id="fixture-bioproject-2026-01-01",
            snapshot_path=bioproject_snapshot_path,
        )
        provenance_path = provenance_path_for(extracted_metadata)
        ExtractedMetadataProvenance.create(
            biosample_manifest_path=biosample_manifest_path,
            bioproject_manifest_path=bioproject_manifest_path,
            extracted_metadata_path=extracted_metadata,
        ).write(provenance_path)
        validate_extracted_metadata(
            extracted_metadata,
            biosample_manifest_path,
            bioproject_manifest_path,
        )
        return ExtractedMetadataFiles(
            extracted_metadata_path=extracted_metadata,
            biosample_manifest_path=biosample_manifest_path,
            bioproject_manifest_path=bioproject_manifest_path,
            provenance_path=provenance_path,
        )

    return build


@pytest.fixture
def extracted_metadata_files(
    make_extracted_metadata_files: Callable[..., ExtractedMetadataFiles],
) -> ExtractedMetadataFiles:
    """Return the default one-record extracted metadata files."""
    return make_extracted_metadata_files()


SUBMITTED_ECOLI = {
    "taxon_key": "ecoli",
    "taxon": "Escherichia coli",
    "in_atb": "false",
    "taxon_source": "submitted",
    "taxon_match": "not_checked",
}

UNLISTED_SUBMITTED_AS_ECOLI = {
    **SUBMITTED_ECOLI,
    "taxon": "Salmonella enterica",
    "ani_species": "Salmonella enterica",
    "taxon_source": "ncbi_ani",
    "taxon_match": "unlisted_taxon",
}


# --- DatasetBuilder fixture ---


@pytest.fixture
def fixture_dataset_builder_factory(
    standardization_fixture_resources: StandardizationFixtureResources,
) -> Callable[..., DatasetBuilder]:
    """Build DatasetBuilder instances with compact defaults and optional collaborators."""
    lineage_by_taxid = {
        9606: HostLineage(
            common_names="human",
            lineage_names="Eukaryota||Metazoa||Homo sapiens",
            lineage_taxids="2759||33208||9606",
            lineage_ranks="domain||kingdom||species",
            rank="species",
        ),
        9031: HostLineage(
            common_names="chicken",
            lineage_names="Eukaryota||Metazoa||Gallus gallus",
            lineage_taxids="2759||33208||9031",
            lineage_ranks="domain||kingdom||species",
            rank="species",
        ),
    }

    class FixtureHostLineageEnricher:
        def enrich(self, taxid: int) -> HostLineage:
            return lineage_by_taxid[taxid]

        @staticmethod
        def is_descendant_or_self(taxid: int, ancestor_taxid: int) -> bool:
            return (taxid, ancestor_taxid) in {(9606, 9606), (9606, 33208), (9031, 33208)}

    def build() -> DatasetBuilder:
        return DatasetBuilder(
            host_standardizer_factory=lambda config, result_logger: HostStandardizer(
                config,
                ncbi_table_path=standardization_fixture_resources.ncbi_taxonomy_reference_table,
                result_logger=result_logger,
            ),
            host_lineage_factory=lambda _names, _nodes: FixtureHostLineageEnricher(),
        )

    return build


@pytest.fixture
def fixture_dataset_builder(fixture_dataset_builder_factory) -> DatasetBuilder:
    """Return a DatasetBuilder wired only to fixture-sized host references."""
    return fixture_dataset_builder_factory()


# --- Artifact writers ---


DEFAULT_TEST_TAXONOMY_NODES: tuple[tuple[int, int, str, str], ...] = (
    (1, 1, "no rank", "root"),
    (131567, 1, "cellular root", "cellular organisms"),
    (2, 131567, "domain", "Bacteria"),
    (2759, 131567, "domain", "Eukaryota"),
    (1224, 2, "phylum", "Pseudomonadota"),
    (1236, 1224, "class", "Gammaproteobacteria"),
    (91347, 1236, "order", "Enterobacterales"),
    (543, 91347, "family", "Enterobacteriaceae"),
    (561, 543, "genus", "Escherichia"),
    (562, 561, "species", "Escherichia coli"),
    (208962, 561, "species", "Escherichia albertii"),
    (208963, 208962, "no rank", "unclassified Escherichia albertii"),
    (208964, 208963, "strain", "Escherichia albertii strain X"),
    (620, 543, "genus", "Shigella"),
    (623, 620, "species", "Shigella flexneri"),
    (570, 543, "genus", "Klebsiella"),
    (573, 570, "species", "Klebsiella pneumoniae"),
    (244366, 570, "species", "Klebsiella variicola"),
    (2026240, 570, "species", "Klebsiella quasivariicola"),
    (2489010, 570, "species", "Klebsiella africana"),
    (2608929, 570, "no rank", "unclassified Klebsiella"),
    (576, 2608929, "species", "Klebsiella sp."),
    (2890311, 543, "no rank", "Klebsiella/Raoultella group"),
    (590, 543, "genus", "Salmonella"),
    (28901, 590, "species", "Salmonella enterica"),
    (1350, 2, "genus", "Enterococcus"),
    (1352, 1350, "species", "Enterococcus faecium"),
    (49928, 2, "no rank", "unclassified Bacteria"),
    (1869227, 49928, "species", "bacterium"),
    (48479, 2, "no rank", "environmental samples"),
    (77133, 48479, "species", "uncultured bacterium"),
    (100271, 2759, "no rank", "environmental samples"),
    (100272, 100271, "species", "uncultured eukaryote"),
    (2787823, 1, "no rank", "unclassified entries"),
    (12908, 2787823, "no rank", "unclassified sequences"),
    (1427524, 12908, "species", "mixed sample"),
)

DEFAULT_TEST_TAXONOMY_MERGED: tuple[tuple[int, int], ...] = (
    (990001, 576),
    (990002, 208962),
    (990003, 28901),
)


@dataclass(frozen=True, slots=True)
class TaxonomyDumps:
    """Compact synthetic NCBI Taxonomy .dmp files for hermetic tests."""

    nodes_dmp: Path
    names_dmp: Path
    merged_dmp: Path


def create_taxonomy_dumps(
    directory: Path,
    *,
    nodes: Sequence[tuple[int, int, str, str]] = DEFAULT_TEST_TAXONOMY_NODES,
    merged: Sequence[tuple[int, int]] | None = DEFAULT_TEST_TAXONOMY_MERGED,
) -> TaxonomyDumps:
    """Write compact synthetic nodes.dmp, names.dmp, and optional merged.dmp files."""
    directory.mkdir(parents=True, exist_ok=True)
    nodes_dmp = directory / "nodes.dmp"
    names_dmp = directory / "names.dmp"
    merged_dmp = directory / "merged.dmp"
    nodes_dmp.write_text(
        "".join(f"{taxid}\t|\t{parent}\t|\t{rank}\t|\n" for taxid, parent, rank, _ in nodes),
        encoding="utf-8",
    )
    names_dmp.write_text(
        "".join(f"{taxid}\t|\t{name}\t|\t\t|\tscientific name\t|\n" for taxid, _, _, name in nodes),
        encoding="utf-8",
    )
    if merged is not None:
        merged_dmp.write_text(
            "".join(f"{old}\t|\t{new}\t|\n" for old, new in merged),
            encoding="utf-8",
        )
    return TaxonomyDumps(nodes_dmp=nodes_dmp, names_dmp=names_dmp, merged_dmp=merged_dmp)


@pytest.fixture
def write_taxonomy_dumps() -> Callable[..., TaxonomyDumps]:
    """Return the helper that writes compact synthetic NCBI Taxonomy .dmp files."""
    return create_taxonomy_dumps


def _write_extracted_metadata(
    destination: Path,
    rows: Sequence[Mapping[str, object]],
) -> None:
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def override_manifest_paths(monkeypatch: pytest.MonkeyPatch, **overrides: Path) -> None:
    """Redirect default manifest lookups for the named snapshot keys."""
    original_manifest_path = snapshot_registry.manifest_path
    monkeypatch.setattr(
        snapshot_registry,
        "manifest_path",
        lambda key, manifests_dir=None: (
            overrides[key]
            if manifests_dir is None and key in overrides
            else original_manifest_path(key, manifests_dir)
        ),
    )


def _write_manifest(
    destination: Path,
    *,
    snapshot_id: str,
    snapshot_path: Path,
    retrieved_on: date = date(2026, 1, 1),
) -> Path:
    manifest = SnapshotManifest(
        snapshot_id=snapshot_id,
        provider="BacCurate test fixture",
        retrieved_on=retrieved_on,
        file={"name": snapshot_path.name, "sha256": sha256_file(snapshot_path)},
    )
    manifest.write(destination)
    return destination


def _write_compressed_snapshot(destination: Path, contents: bytes) -> None:
    with (
        destination.open("wb") as raw_stream,
        gzip.GzipFile(fileobj=raw_stream, mode="wb", mtime=0) as stream,
    ):
        stream.write(contents)


def _write_runtime_config(source: Path, destination: Path, **paths: Path) -> Path:
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config.update({key: value.as_posix() for key, value in paths.items()})
    destination.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return destination
