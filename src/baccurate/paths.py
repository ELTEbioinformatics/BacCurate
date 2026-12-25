"""Default filesystem paths."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = REPO_ROOT / "config"
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "output"

TAXA_YAML = CONFIG_DIR / "taxa.yaml"
SNAPSHOT_MANIFESTS_DIR = CONFIG_DIR / "snapshot_manifests"

RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
REFERENCE_DIR = DATA_DIR / "reference"

DEFAULT_BIOSAMPLE_SNAPSHOT_PATH = RAW_DIR / "biosamples.xml.gz"
DEFAULT_BIOPROJECT_SNAPSHOT_PATH = RAW_DIR / "bioproject.xml.gz"
DEFAULT_INDEX_TSV = RAW_DIR / "biosample_index.tsv.gz"

DEFAULT_EXTRACTED_TSV = OUTPUT_DIR / "extracted_metadata.tsv"

DEFAULT_TAXONOMY_DIR = REFERENCE_DIR / "taxonomy"
DEFAULT_TAXIDS_NCBI = DEFAULT_TAXONOMY_DIR / "taxids_ncbi.tsv"
DEFAULT_NAMES_DMP = DEFAULT_TAXONOMY_DIR / "names.dmp"
DEFAULT_NODES_DMP = DEFAULT_TAXONOMY_DIR / "nodes.dmp"
DEFAULT_MERGED_DMP = DEFAULT_TAXONOMY_DIR / "merged.dmp"
DEFAULT_ISOLATION_SOURCE_ONTOLOGY_DIRECTORY = REFERENCE_DIR / "ontology"
DEFAULT_GEO_LOC_LIST = REFERENCE_DIR / "geo_loc_list.txt"
DEFAULT_MAP_UNIT_BOUNDARIES = REFERENCE_DIR / "ne_10m_admin_0_map_units.geojson"

DEFAULT_ISOLATION_SOURCE_CACHE_DB = CACHE_DIR / "llm_iso_cache.db"
