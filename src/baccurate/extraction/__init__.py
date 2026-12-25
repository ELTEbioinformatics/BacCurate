"""BioSample XML metadata extraction stage."""

from baccurate.extraction.extract import ExtractionReport, run_extraction
from baccurate.extraction.io import (
    SEQUENCE_ACCESSION_COLUMNS,
    TAXON_COLUMNS,
    TaxonSource,
    require_columns,
    validate_taxon_values,
)
from baccurate.extraction.metadata_types import TargetMatch
from baccurate.extraction.selection import (
    SelectionConfig,
    SelectionConfigError,
    SelectionDecision,
    SelectionEvent,
)
from baccurate.extraction.tables import COLUMNS
from baccurate.extraction.taxonomy import TaxonMatch
from baccurate.extraction.xml import SelectionCounters

__all__ = [
    "COLUMNS",
    "SEQUENCE_ACCESSION_COLUMNS",
    "TAXON_COLUMNS",
    "ExtractionReport",
    "SelectionConfig",
    "SelectionConfigError",
    "SelectionCounters",
    "SelectionDecision",
    "SelectionEvent",
    "TargetMatch",
    "TaxonMatch",
    "TaxonSource",
    "require_columns",
    "run_extraction",
    "validate_taxon_values",
]
