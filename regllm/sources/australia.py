"""Australian Commonwealth law from the Federal Register of Legislation (CC BY 4.0).

The register's OData API (``https://api.prod.legislation.gov.au/v1/``) answers
without a key. For each title id (``C2004A00818``, the Corporations Act 2001)
the adapter makes two requests::

    versions/Find(titleId='C2004A00818',asAtSpecification='Latest')
    documents/find(titleId='C2004A00818',asAtSpecification='Latest',type='Primary',format='Epub',...)

The first names the compilation and the day it starts, the second returns its
text. For the compilation in force on a given date both take
``asAt=2020-01-01T00:00:00Z`` instead of ``asAtSpecification``. The register
offers no XML; the EPUB's XHTML (one file per volume) keeps the drafting styles
of the Word original, such as ``ActHead5`` for a section heading.

Every section is one provision, cited like
``Corporations Act 2001 (Cth) s 911A``; its subsections, paragraphs, notes and
tables stay in the text, one per line. Provisions of a schedule are cited with
it (``sch 4 cl 1``, ``sch 2 s 90-15``), and so are those of a Part that numbers
its own sections from 1 (``pt 1.5 s 8``). Tables of contents, part headings,
schedules without numbered clauses and the endnotes are left out.

The register asks for a prescribed attribution with the download date. It is
"Sourced from ..." for unchanged content and "Based on content from ..." for
changed content. regllm splits the text into sections and normalises
whitespace, so it uses the second form.
"""

from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date as Date
from typing import Any
from urllib.parse import unquote, urlsplit

from regllm.errors import SourceError
from regllm.schema import Provision
from regllm.sources._util import Clock, clean, iso_date, local_name, parse_xml, utc_now
from regllm.sources.http import HttpClient, HttpResponse

#: Redistribution position (docs/legal-positions.md).
POSITION = "ships"
ATTRIBUTION = (
    "Based on content from the Federal Register of Legislation at {date}. "
    "For the latest information on Australian Government law please go to "
    "https://www.legislation.gov.au. Licensed under CC BY 4.0."
)
API_HOST = "api.prod.legislation.gov.au"
SITE_HOST = "www.legislation.gov.au"
API = f"https://{API_HOST}/v1"
#: No rate limit is published for the API; regllm keeps to one request a second.
MIN_INTERVAL = 1.0
#: The website's robots.txt asks for this delay. The adapter reads the API only,
#: but any request to the website would wait this long.
CRAWL_DELAY = 10.0
_INTERVALS = {API_HOST: MIN_INTERVAL, SITE_HOST: CRAWL_DELAY}

_TITLE_ID = re.compile(r"^[CF]\d{4}[A-Z]\d{5}\Z")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\Z")
#: ``status`` of a version whose text is (or was) law. The API writes enum values
#: by name in some replies and by number in others.
_IN_FORCE = ("InForce", 0)

_SCHEDULE = re.compile(r"^(?:The )?Schedule(?:\s+(?P<num>\d+[A-Z]*))?\b")
_PART = re.compile(r"^Part\s+(?P<num>\d[\w.]*|[IVXLC]+[A-Z]?)\b")
_SECTION_NUM = re.compile(r"^\d[\w.\-\u2011]*")
_VOLUME = re.compile(r"document_(\d+)")
_BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6"}
_SPACED_TAGS = _BLOCK_TAGS | {"td", "th", "tr", "div", "br"}


def full_date(iso: str) -> str:
    """``2026-12-20`` -> ``20 December 2026``."""
    day = Date.fromisoformat(iso)
    return f"{day.day} {day:%B %Y}"


def _text(el: ET.Element) -> str:
    """Text of an element on one line; a formula image gives its alt text."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        tag = local_name(node.tag)
        if tag == "img":
            parts.append(f" {node.get('alt') or ''} ")
        parts.append(node.text or "")
        for child in node:
            walk(child)
            parts.append(child.tail or "")
        if tag in _SPACED_TAGS:
            parts.append(" ")

    walk(el)
    return clean(" ".join("".join(parts).split()))


def _blocks(el: ET.Element) -> Iterator[tuple[str, ET.Element]]:
    """``(drafting style, element)`` for each paragraph and table row, in order."""
    for child in el:
        tag = local_name(child.tag)
        if tag == "tr":
            yield "TableRow", child
        elif tag in _BLOCK_TAGS:
            yield child.get("class", ""), child
        elif tag != "head":
            yield from _blocks(child)


def _heading(el: ET.Element) -> tuple[str, str]:
    """Number and title of a section heading (``CharSectno`` marks the number)."""
    text = _text(el)
    num = "".join(
        "".join(span.itertext()) for span in el.iter() if span.get("class") == "CharSectno"
    ).strip()
    if not num or not text.startswith(num):
        m = _SECTION_NUM.match(text)
        num = m.group() if m else ""
    # Numbers such as 90-15 are printed with a non-breaking hyphen.
    return num.replace("\u2011", "-"), text[len(num) :].strip()


def _unit(title_id: str, name: str) -> str:
    """Citation word for a numbered provision: ``s``, or ``reg`` / ``r`` in regulations / rules."""
    if title_id.startswith("F"):
        if re.search(r"\bRegulations?\s+\d{4}", name):
            return "reg"
        if re.search(r"\bRules\s+\d{4}", name):
            return "r"
    return "s"


def _label(schedule: str, part: str, num: str, unit: str) -> str:
    """``s 911A``, ``sch 4 cl 1`` or, where a schedule numbers sections, ``sch 2 s 90-15``."""
    if schedule:
        unit = "s" if "-" in num else "cl"
    return " ".join(x for x in (schedule, part, unit, num) if x)


def epub_documents(epub: bytes, where: str) -> list[ET.Element]:
    """The XHTML documents of an EPUB, in volume order."""

    def volume(name: str) -> tuple[int, str]:
        m = _VOLUME.search(name)
        return (int(m[1]) if m else 0, name)

    try:
        with zipfile.ZipFile(io.BytesIO(epub)) as z:
            names = [n for n in z.namelist() if n.lower().endswith((".html", ".xhtml", ".htm"))]
            return [parse_xml(z.read(n), f"{where}: {n}") for n in sorted(names, key=volume)]
    except zipfile.BadZipFile as exc:
        raise SourceError(f"{where}: not an EPUB ({exc})") from exc


@dataclass
class _Section:
    """One numbered section and where it sits (``schedule`` and ``part`` only if cited)."""

    schedule: str
    part: str
    num: str
    title: str
    lines: list[str] = field(default_factory=list)


def _sections(documents: Iterable[ET.Element]) -> Iterator[_Section]:
    """Every section of a compilation, in order."""
    schedule = ""  # a schedule can run over several volumes
    part = ""  # the open Part
    own_numbers = False  # the open Part starts again at 1 (Corporations Act Part 1.5)
    started: set[str] = set()  # schedules ("" for the body) whose section 1 has been read
    for doc in documents:
        section: _Section | None = None
        for style, el in _blocks(doc):
            if style.startswith(("ActHead", "ENotes")):
                if section:
                    yield section
                section = None
                if style.startswith("ENotes"):
                    break  # the endnotes run to the end of the volume
                if style in ("ActHead1", "ActHead2"):
                    heading = _text(el)
                    own_numbers = False
                    m = _PART.match(heading)
                    part = f"pt {m['num']}" if m else ""
                    m = _SCHEDULE.match(heading)
                    if style == "ActHead1" and m:
                        schedule = f"sch {m['num']}" if m["num"] else "sch"
                elif style == "ActHead5":
                    num, title = _heading(el)
                    if not num:
                        continue
                    if num == "1":
                        own_numbers = own_numbers or schedule in started
                        started.add(schedule)
                    section = _Section(schedule, part if own_numbers else "", num, title)
            elif section and style != "Header":
                line = _text(el)
                if line:
                    section.lines.append(line)
        if section:
            yield section


def parse_epub(
    epub: bytes, title_id: str, name: str, start: str, retrieved_at: str
) -> list[Provision]:
    """Turn a compilation's EPUB into one provision per section."""
    instrument = f"{name} (Cth)"
    unit = _unit(title_id, name)
    regulator = (
        "Parliament of Australia"
        if title_id.startswith("C")
        else "Australian Government (legislative instrument)"
    )
    out: list[Provision] = []
    seen: set[str] = set()
    for sec in _sections(epub_documents(epub, title_id)):
        label = _label(sec.schedule, sec.part, sec.num, unit)
        if not sec.lines or label in seen:
            continue
        seen.add(label)
        out.append(
            Provision(
                jurisdiction="AU",
                regulator=regulator,
                instrument=instrument,
                provision_id=f"{instrument} {label}",
                title=sec.title or label,
                source_url=f"https://{SITE_HOST}/{title_id}/{start}/text",
                source_licence=ATTRIBUTION.format(date=full_date(retrieved_at)),
                position=POSITION,
                text="\n".join(sec.lines),
                retrieved_at=retrieved_at,
                language="en",
                translation=False,
            )
        )
    return out


def _refuse_assets(url: str) -> None:
    if "/assets/" in unquote(urlsplit(url).path).lower():
        raise SourceError(f"{url}: robots.txt for {SITE_HOST} disallows /assets/")


def _rectification(version: dict[str, Any], title_id: str) -> int:
    """Newest rectification (corrected re-issue) of a compilation's EPUB.

    Replies to ``asAt`` list the compilation's documents; replies to
    ``asAtSpecification='Latest'`` do not, and then the original (0) is read.
    """
    documents = version.get("documents")
    if not documents:
        return 0
    epubs = [
        d.get("rectificationVersionNumber") or 0
        for d in documents
        if d.get("type") in ("Primary", 0) and d.get("format") in ("Epub", 3)
    ]
    if not epubs:
        raise SourceError(
            f"{title_id}: the register has no EPUB of the compilation that started on "
            f"{version['start'][:10]}"
        )
    return max(epubs)


class FrlAdapter:
    """Sections of Commonwealth Acts and instruments from the Federal Register of Legislation."""

    name = "au-frl"
    redistribution_warning = None

    def __init__(
        self,
        titles: Iterable[str],
        *,
        date: str | None = None,
        client: HttpClient | None = None,
        clock: Clock = utc_now,
    ) -> None:
        self.titles = [t.strip().upper() for t in titles]
        if not self.titles:
            raise SourceError("au-frl: give at least one title id, e.g. C2004A00818")
        for title in self.titles:
            if not _TITLE_ID.match(title):
                raise SourceError(f"au-frl title id must look like C2004A00818, got {title!r}")
        if date is not None:
            try:
                valid = bool(_DATE_RE.match(date) and Date.fromisoformat(date))
            except ValueError:
                valid = False
            if not valid:
                raise SourceError(f"au-frl date must be YYYY-MM-DD, got {date!r}")
        self.date = date
        self.client = client or HttpClient(min_interval=MIN_INTERVAL)
        self._base_interval = self.client.min_interval
        self.clock = clock

    def get(self, url: str, accept: str) -> HttpResponse:
        """GET from the register: its two hosts only, at each host's pace, never ``/assets/``."""
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc not in _INTERVALS:
            raise SourceError(f"not a Federal Register of Legislation URL: {url!r}")
        _refuse_assets(url)
        self.client.min_interval = max(self._base_interval, _INTERVALS[parts.netloc])
        resp = self.client.get(url, {"Accept": accept})
        _refuse_assets(resp.url)  # after redirects
        return resp

    def _point_in_time(self) -> str:
        if self.date:
            return f"asAt={self.date}T00:00:00Z"
        return "asAtSpecification='Latest'"

    def version(self, title_id: str) -> dict[str, Any]:
        """The register's entry for the compilation to read."""
        url = f"{API}/versions/Find(titleId='{title_id}',{self._point_in_time()})"
        try:
            resp = self.get(url, "application/json")
        except SourceError as exc:
            if "HTTP 404" in str(exc) or "HTTP 204" in str(exc):
                when = f" in force on {self.date}" if self.date else ""
                raise SourceError(
                    f"{exc}: the register has no version of {title_id}{when}"
                ) from exc
            raise
        try:
            data = json.loads(resp.body)
            start = Date.fromisoformat(data["start"][:10]).isoformat()
            end = (data.get("end") or "")[:10]
            name = data["name"].strip()
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise SourceError(f"{url}: reply was not in the expected form: {exc!r}") from exc
        if not name:
            raise SourceError(f"{url}: the version has no name")
        if self.date and (self.date < start or (end and self.date > end)):
            raise SourceError(
                f"{title_id}: asked for {self.date}, but the register returned the compilation "
                f"in force from {start} to {end or 'now'}"
            )
        if data.get("status") not in _IN_FORCE:
            raise SourceError(
                f"{name} ({title_id}) is not in force (status {data.get('status')}); "
                "pass --date with a day on which it was"
            )
        return data

    def epub_url(self, title_id: str, rectification: int = 0) -> str:
        return (
            f"{API}/documents/find(titleId='{title_id}',{self._point_in_time()},type='Primary',"
            "format='Epub',uniqueTypeNumber=0,volumeNumber=0,"
            f"rectificationVersionNumber={rectification})"
        )

    def provisions(self) -> Iterator[Provision]:
        for title_id in dict.fromkeys(self.titles):
            version = self.version(title_id)
            url = self.epub_url(title_id, _rectification(version, title_id))
            epub = self.get(url, "application/epub+zip")
            retrieved = iso_date(self.clock)
            name, start = clean(version["name"]), version["start"][:10]
            provs = parse_epub(epub.body, title_id, name, start, retrieved)
            if not provs:
                raise SourceError(
                    f"{name} ({title_id}): no numbered sections (style ActHead5) in the EPUB"
                )
            yield from provs
