"""Streaming access to the elements of an XML file."""

from collections.abc import Iterator
from typing import IO, Any

from lxml import etree


def iter_xml_elements(
    stream: IO[bytes], tag: str, **parser_options: Any
) -> Iterator[etree._Element]:
    """Yield each element named tag. Its content is cleared when the next one is requested."""
    for _event, element in etree.iterparse(stream, tag=tag, **parser_options):
        try:
            yield element
        finally:
            element.clear()
            parent = element.getparent()
            if parent is not None:
                while element.getprevious() is not None:
                    del parent[0]
