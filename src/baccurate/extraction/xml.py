"""BioSample XML streaming and attribute extraction helpers."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Container, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from lxml import etree

from baccurate.adapters.compressed_io import open_binary
from baccurate.extraction.bioproject import well_formed_bioproject_accession
from baccurate.extraction.selection import _normalize
from baccurate.taxon_registry.species_label_matching import NA

if TYPE_CHECKING:
    from baccurate.extraction.selection import SelectionDecision

logger = logging.getLogger(__name__)

ROOT_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


class BioProjectLink(NamedTuple):
    """label and submission_id are validated accessions, or empty."""

    project_id: str
    label: str
    submission_id: str


class BioSampleRecord(NamedTuple):
    """Parsed fields streamed from one BioSample XML element."""

    accession: str
    decisions: list[SelectionDecision]
    bioproject_links: tuple[BioProjectLink, ...]
    organism_name: str
    organism_taxid: int | None


@dataclass(slots=True)
class SelectionCounters:
    """
    Count each submitted BioSample attribute-value pair, excluding record-level
    dates on the ``BioSample`` element.

    A pair may inform several standardization targets. The counters preserve
    the invariant ``inspected == selected + unselected``.
    """

    inspected: int = 0
    identified: int = 0
    automatically_rejected: int = 0
    unreviewed: int = 0
    selected: int = 0
    unselected: int = 0
    multiply_matched: int = 0

    def record(self, decision: SelectionDecision) -> None:
        if decision.xml_element == "biosample_root":
            return
        self.inspected += 1
        event_kinds = {event.kind for event in decision.events}
        if decision.matches or "rejected_value" in event_kinds:
            self.identified += 1
        if "rejected_value" in event_kinds:
            self.automatically_rejected += 1
        if "unreviewed_attribute" in event_kinds:
            self.unreviewed += 1
        if decision.matches:
            self.selected += 1
        else:
            self.unselected += 1
        if len(decision.matches) > 1:
            self.multiply_matched += 1

    def summary(self) -> str:
        return (
            f"inspected={self.inspected}, identified={self.identified}, "
            f"selected={self.selected}, automatically_rejected={self.automatically_rejected}, "
            f"unreviewed={self.unreviewed}, unselected={self.unselected}, "
            f"multiply_matched={self.multiply_matched}"
        )


def _iter_biosample_pairs_with_xml_element(
    biosample_record: etree._Element,
    *,
    include_root_dates: bool = False,
) -> Iterator[tuple[str, str, str]]:
    """Yield BioSample attribute-value pairs with their XML structural origin."""
    seen: set[tuple[str, str]] = set()

    if include_root_dates:
        for attr_name, value in biosample_record.attrib.items():
            if value and ROOT_DATE_PATTERN.match(str(value)):
                yield attr_name, str(value), "biosample_root"

    attributes_container = biosample_record.find("Attributes")
    if attributes_container is None:
        return

    for attr_elem in attributes_container.findall("Attribute"):
        attr_name = attr_elem.get("harmonized_name") or attr_elem.get("attribute_name")
        if any(isinstance(node, etree._Entity) for node in attr_elem.iterdescendants()):
            logger.warning("Skipping attribute %r containing an unresolved XML entity", attr_name)
            continue
        value = attr_elem.text
        if attr_name and value:
            key = (_normalize(attr_name), _normalize(value))
            if key not in seen:
                seen.add(key)
                yield attr_name, value, "attribute"


def _clear_biosample_record(biosample_record: etree._Element) -> None:
    """Release a streamed BioSample record and previously processed siblings."""
    biosample_record.clear()
    parent = biosample_record.getparent()
    if parent is not None:
        while biosample_record.getprevious() is not None:
            del parent[0]


def iter_biosample_records(input_file: str | Path) -> Iterator[etree._Element]:
    """Stream BioSample elements with bounded memory."""
    with open_binary(input_file) as stream:
        context = etree.iterparse(
            stream,
            events=("end",),
            tag="BioSample",
            load_dtd=False,
            no_network=True,
            resolve_entities=False,
            huge_tree=True,
            collect_ids=False,
        )
        try:
            for _event, biosample_record in context:
                try:
                    yield biosample_record
                finally:
                    _clear_biosample_record(biosample_record)
        finally:
            del context


def parse_xml(
    biosample_record: etree._Element,
    evaluate_function: Callable[..., SelectionDecision],
    check_root_attributes: bool = False,
    counters: SelectionCounters | None = None,
) -> list[SelectionDecision]:
    decisions = []

    for attr_name, value, xml_element in _iter_biosample_pairs_with_xml_element(
        biosample_record,
        include_root_dates=check_root_attributes,
    ):
        decision = replace(
            evaluate_function(attribute=attr_name, value=value),
            xml_element=xml_element,
        )
        if counters is not None:
            counters.record(decision)
        decisions.append(decision)

    return decisions


def _extract_bioproject_links(elem: etree._Element) -> tuple[BioProjectLink, ...]:
    links: set[BioProjectLink] = set()
    for link in elem.findall("./Links/Link"):
        if link.get("target") != "bioproject":
            continue
        project_id = (link.text or "").strip()
        if not project_id:
            continue
        links.add(
            BioProjectLink(
                project_id=project_id,
                label=well_formed_bioproject_accession(link.get("label")),
                submission_id=well_formed_bioproject_accession(link.get("submission_id")),
            )
        )
    return tuple(sorted(links))


def _extract_organism(elem: etree._Element) -> tuple[str, int | None]:
    organism = elem.find("Description/Organism")
    if organism is None:
        return NA, None
    name = (organism.get("taxonomy_name") or "").strip() or NA
    raw_taxid = (organism.get("taxonomy_id") or "").strip()
    taxid = int(raw_taxid) if raw_taxid.isascii() and raw_taxid.isdigit() else None
    return name, taxid or None


def process_biosample_xml(
    input_file: str | Path,
    evaluate_function: Callable[..., SelectionDecision],
    counters: SelectionCounters | None = None,
    *,
    included_accessions: Container[str] | None = None,
    on_skipped_accession: Callable[[str], None] | None = None,
) -> Iterator[BioSampleRecord]:
    """Yield one BioSampleRecord per included BioSample element."""
    for elem in iter_biosample_records(input_file):
        accession = elem.get("accession", "unknown")
        if included_accessions is not None and accession not in included_accessions:
            if on_skipped_accession is not None:
                on_skipped_accession(accession)
            continue

        bioproject_links = _extract_bioproject_links(elem)
        organism_name, organism_taxid = _extract_organism(elem)

        decisions = parse_xml(
            elem,
            evaluate_function,
            check_root_attributes=True,
            counters=counters,
        )
        yield BioSampleRecord(
            accession=accession,
            decisions=decisions,
            bioproject_links=bioproject_links,
            organism_name=organism_name,
            organism_taxid=organism_taxid,
        )
