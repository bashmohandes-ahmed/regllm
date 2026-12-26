"""UK legislation from legislation.gov.uk (Crown copyright, Open Government Licence v3.0).

Give the adapter ordinary legislation.gov.uk URLs (a section, a part or a
whole act); it appends ``/data.xml`` to fetch the Crown Legislation Markup
Language (CLML) form and turns each section (``P1`` element) into one
provision.

The adapter keeps to at most 1,500 requests per 5 minutes and honours the
5 second ``Crawl-delay`` in legislation.gov.uk's robots.txt: by default it
waits 5 seconds between requests. A shorter delay can be configured, but
never one faster than the 1,500-per-5-minutes ceiling.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from pathlib import Path
from urllib.parse import urlsplit

from regllm.errors import SourceError
from regllm.schema import Provision
from regllm.sources._util import (
    Clock,
    clean,
    iso_date,
    local_name,
    parse_xml,
    tidy,
    user_files,
    utc_now,
)
from regllm.sources.http import HttpClient

#: Redistribution position (docs/legal-positions.md).
POSITION = "ships"
ATTRIBUTION = "Contains public sector information licensed under the Open Government Licence v3.0."
HOST = "www.legislation.gov.uk"
CRAWL_DELAY = 5.0
#: 1,500 requests per 300 seconds.
MIN_INTERVAL_FLOOR = 300 / 1500

_REGULATORS = {
    "ukpga": "UK Parliament",
    "uksi": "UK Government (statutory instrument)",
    "asp": "Scottish Parliament",
    "ssi": "Scottish Government (statutory instrument)",
    "nia": "Northern Ireland Assembly",
    "asc": "Senedd Cymru",
    "anaw": "National Assembly for Wales",
    "wsi": "Welsh Government (statutory instrument)",
    "nisr": "Northern Ireland statutory rule",
}
_KIND_WORDS = {"section", "regulation", "article", "rule", "paragraph", "schedule"}
_SKIP = {"CommentaryRef", "Commentaries", "Pnumber", "Title", "Footnote", "FootnoteRef"}


def data_url(url: str) -> tuple[str, str]:
    """Return ``(page_url, data_xml_url)`` for a legislation.gov.uk URL."""
    parts = urlsplit(url.strip())
    try:
        port = parts.port
    except ValueError:  # a port that is not a number, or out of range
        port = -1
    if (
        parts.scheme not in ("https", "http")
        or parts.hostname not in (HOST, "legislation.gov.uk")
        or port not in (None, 443, 80)
    ):
        raise SourceError(f"not a legislation.gov.uk URL: {url!r}")
    path = parts.path.rstrip("/")
    for suffix in ("/data.xml", "/data.htm", "/data.html"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
    if not re.match(r"^/[a-z]+/\d{4}/\d+", path) and not re.match(r"^/[a-z]+/[^/]+/\d+", path):
        raise SourceError(f"not a legislation item URL (expected /type/year/number...): {url!r}")
    page = f"https://{HOST}{path}"
    return page, f"{page}/data.xml"


def _label(p1_id: str, number: str) -> str:
    """``section-19`` -> ``section 19``; ``regulation-5`` -> ``regulation 5``."""
    kind = p1_id.split("-", 1)[0]
    if kind in _KIND_WORDS and number:
        return f"{kind} {number}"
    return p1_id.replace("-", " ") if p1_id else f"provision {number}"


def _lines(el: ET.Element) -> list[str]:
    """Render a P1 as lines, prefixing subsection / paragraph numbers."""
    lines: list[str] = []
    pending: list[str] = []

    def text_of(node: ET.Element) -> str:
        parts: list[str] = []

        def walk(n: ET.Element) -> None:
            if local_name(n.tag) in ("CommentaryRef", "FootnoteRef"):
                if n.tail:
                    parts.append(n.tail)
                return
            if n.text:
                parts.append(n.text)
            for c in n:
                walk(c)
            if n.tail and n is not node:
                parts.append(n.tail)

        walk(node)
        return tidy("".join(parts))

    def walk(node: ET.Element, depth: int) -> None:
        for child in node:
            tag = local_name(child.tag)
            if tag in _SKIP:
                continue
            if re.match(r"^P[2-7]$", tag):
                num = child.find("{*}Pnumber")
                label = text_of(num) if num is not None else ""
                if label:
                    pending.append(f"({label})")
                walk(child, depth + 1)
            elif tag == "Text":
                text = text_of(child)
                if text:
                    lines.append(" ".join([*pending, text]))
                    pending.clear()
            else:
                walk(child, depth)

    walk(el, 0)
    return lines


def identifier_url(xml: bytes, where: str) -> str:
    """The page URL recorded in a saved ``data.xml`` (its ``dc:identifier``)."""
    root = parse_xml(xml, where)
    for el in root.iter():
        if local_name(el.tag) == "identifier" and el.tag.startswith("{http://purl.org/dc/"):
            return data_url(clean(el.text or ""))[0]
    raise SourceError(f"{where}: no dc:identifier in the CLML metadata")


def parse_clml(xml: bytes, page_url: str, retrieved_at: str | None = None) -> list[Provision]:
    """Turn a legislation.gov.uk ``data.xml`` document into section provisions."""
    root = parse_xml(xml, page_url)
    act = ""
    for el in root.iter():
        if local_name(el.tag) == "title" and el.tag.startswith("{http://purl.org/dc/"):
            act = clean(el.text or "")
            break
    if not act:
        raise SourceError(f"{page_url}: no dc:title in the CLML metadata")
    doc_type = urlsplit(page_url).path.strip("/").split("/", 1)[0]
    regulator = _REGULATORS.get(doc_type, "UK legislature")
    parents = {child: parent for parent in root.iter() for child in parent}
    out: list[Provision] = []
    for p1 in root.iter():
        if local_name(p1.tag) != "P1" or not p1.get("id"):
            continue
        num_el = p1.find("{*}Pnumber")
        number = clean("".join(num_el.itertext())) if num_el is not None else ""
        parent = parents.get(p1)
        title_el = parent.find("{*}Title") if parent is not None else None
        title = clean("".join(title_el.itertext())).rstrip(".") if title_el is not None else ""
        label = _label(p1.get("id", ""), number)
        text = "\n".join(_lines(p1))
        if not text:
            continue
        uri = p1.get("DocumentURI") or page_url
        out.append(
            Provision(
                jurisdiction="UK",
                regulator=regulator,
                instrument=act,
                provision_id=f"{act}, {label}",
                title=title or label.capitalize(),
                source_url=uri.replace("http://", "https://", 1),
                source_licence=ATTRIBUTION,
                position=POSITION,
                text=text,
                retrieved_at=retrieved_at,
            )
        )
    return out


class UkLegislationAdapter:
    """Fetch sections from legislation.gov.uk by URL."""

    name = "uk-legislation"
    redistribution_warning = None

    def __init__(
        self,
        urls: Iterable[str] = (),
        *,
        path: str | Path | None = None,
        crawl_delay: float = CRAWL_DELAY,
        client: HttpClient | None = None,
        clock: Clock = utc_now,
    ) -> None:
        self.urls = [data_url(u) for u in urls]
        self.path = Path(path) if path else None
        if not self.urls and self.path is None:
            raise SourceError("uk-legislation: give at least one legislation.gov.uk URL")
        interval = max(crawl_delay, MIN_INTERVAL_FLOOR)
        if client is None:
            client = HttpClient(min_interval=interval)
        else:
            client.min_interval = max(client.min_interval, interval)
        self.client = client
        self.clock = clock

    def _documents(self) -> Iterator[tuple[str, bytes, str | None]]:
        """(page_url, data_xml, retrieved_at) from saved files or from the site."""
        if self.path is not None:
            for file in user_files(self.path, (".xml",)):
                body = file.read_bytes()
                yield identifier_url(body, str(file)), body, None
            return
        retrieved = iso_date(self.clock)
        for page, xml_url in self.urls:
            resp = self.client.get(xml_url, {"Accept": "application/xml"})
            yield page, resp.body, retrieved

    def provisions(self) -> Iterator[Provision]:
        seen: set[str] = set()
        for page, body, retrieved in self._documents():
            provs = parse_clml(body, page, retrieved)
            if not provs:
                raise SourceError(f"no sections parsed from {page}")
            for prov in provs:
                if prov.provision_id not in seen:
                    seen.add(prov.provision_id)
                    yield prov
