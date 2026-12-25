import re

BIOPROJECT_ACCESSION_PATTERN = re.compile(r"PRJ[DEN][A-Z][0-9]+")


def well_formed_bioproject_accession(value: str | None) -> str:
    candidate = (value or "").strip()
    return candidate if BIOPROJECT_ACCESSION_PATTERN.fullmatch(candidate) else ""
