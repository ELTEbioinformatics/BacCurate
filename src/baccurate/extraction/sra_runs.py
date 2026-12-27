"""Check and count the per-run SRA values of each BioSample."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

from baccurate.preparation.sra_libraries import UNKNOWN

SRA_RUN_COLUMNS = ("sra_run_accessions", "sra_library_strategies", "sra_platforms")


def validate_sra_run_values(
    extracted_record: Mapping[str, str | None], *, record_id: str
) -> tuple[list[str], list[str]]:
    """Check that a record has one library strategy and one platform per run.

    Return the strategies and the platforms, in run order.
    """
    runs, strategies, platforms = (
        value.split("||") if (value := extracted_record[column]) else []
        for column in SRA_RUN_COLUMNS
    )
    if not len(runs) == len(strategies) == len(platforms):
        lengths = zip(SRA_RUN_COLUMNS, map(len, (runs, strategies, platforms)), strict=True)
        raise ValueError(
            f"Record {record_id} has SRA run lists of different lengths: "
            + ", ".join(f"{column}: {length}" for column, length in lengths)
        )
    return strategies, platforms


@dataclass(slots=True)
class SraRunCounts:
    """BioSample counts per distinct strategy/platform, plus per-run unknown counts."""

    biosamples_by_strategy: Counter[str] = field(default_factory=Counter)
    biosamples_by_platform: Counter[str] = field(default_factory=Counter)
    unknown_strategy_runs: int = 0
    unknown_platform_runs: int = 0

    def observe(self, extracted_record: Mapping[str, str | None], *, record_id: str) -> None:
        strategies, platforms = validate_sra_run_values(extracted_record, record_id=record_id)
        self.biosamples_by_strategy.update(set(strategies))
        self.biosamples_by_platform.update(set(platforms))
        self.unknown_strategy_runs += strategies.count(UNKNOWN)
        self.unknown_platform_runs += platforms.count(UNKNOWN)
