"""EU legislation from EUR-Lex, fetched through the Publications Office CELLAR.

``http://publications.europa.eu/resource/celex/{CELEX}`` is content-negotiated:
asking for ``application/xhtml+xml`` in English (``Accept-Language: eng``)
redirects (HTTP 303) to the XHTML manifestation of the act. No registration is
needed; the EUR-Lex SOAP web service, which does need it, is not used.

Each article becomes one provision; an article with numbered paragraphs
becomes one provision per paragraph, cited as
``"Regulation (EU) 2022/2554, Article 6(1)"``.

Re-use of EUR-Lex content is allowed under Commission Decision 2011/833/EU,
with attribution; only the Official Journal is authentic.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from pathlib import Path

from regllm.errors import SourceError
from regllm.schema import Provision
from regllm.sources._util import (
    Clock,
    iso_date,
    local_name,
    parse_xml,
    tidy,
    user_files,
    utc_now,
)
from regllm.sources.http import HttpClient

CELLAR_URL = "http://publications.europa.eu/resource/celex/{celex}"
EURLEX_URL = "https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:{celex}"
#: Redistribution position (docs/legal-positions.md).
POSITION = "ships"
ATTRIBUTION = (
    "© European Union, https://eur-lex.europa.eu. Re-used under Commission Decision "
    "2011/833/EU; excerpted and reformatted by regllm. Only the Official Journal is authentic."
)
MIN_INTERVAL = 1.0

#: Built-in shortcuts for frequently used acts (name -> CELEX number).
SHORTCUTS = {
    "DORA": "32022R2554",
    "MIFID2": "32014L0065",
    "MIFIR": "32014R0600",
    "AIACT": "32024R1689",
}

_CELEX_RE = re.compile(r"^3(?P<year>\d{4})(?P<type>[A-Z])(?P<num>\d{4})$")
_PARA_ID = re.compile(r"^\d{3}\.(?P<n>\d{3})$")
_ART_ID = re.compile(r"^art_(?P<n>\d+[a-z]?)$")
_LEADING_NUM = re.compile(r"^\d+\.\s+")
_TYPE_NAMES = {"R": "Regulation", "L": "Directive", "D": "Decision"}


def resolve_celex(value: str) -> str:
    """Accept a CELEX number or a shortcut name (case-insensitive)."""
    key = value.strip().upper().replace(" ", "").replace("-", "").replace("_", "")
    celex = SHORTCUTS.get(key, value.strip().upper())
    if not _CELEX_RE.match(celex):
        names = ", ".join(sorted(SHORTCUTS))
        raise SourceError(
            f"{value!r} is not a CELEX number for an act (such as 32022R2554) "
            f"or a shortcut ({names})"
        )
    return celex


def name_from_celex(celex: str) -> str:
    """Fallback short name, e.g. 32022R2554 -> 'Regulation (EU) 2022/2554'."""
    m = _CELEX_RE.match(celex)
    if not m:
        return celex
    year, kind, num = int(m["year"]), m["type"], str(int(m["num"]))
    label = _TYPE_NAMES.get(kind, "Act")
    if kind == "L" and year < 2015:
        return f"Directive {year}/{num}/EU"
    if year < 2015:
        return f"{label} (EU) No {num}/{year}"
    return f"{label} (EU) {year}/{num}"


def _text(el: ET.Element) -> str:
    """Text of an element, without footnote reference markers."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        if local_name(node.tag) == "a" and (node.get("href") or "").startswith("#ntr"):
            if node.tail:
                parts.append(node.tail)
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
        if node.tail and node is not el:
            parts.append(node.tail)

    walk(el)
    return tidy("".join(parts))


def _classes(el: ET.Element) -> set[str]:
    return set((el.get("class") or "").split())


def _blocks(el: ET.Element) -> Iterator[str]:
    """Paragraph-level lines: each ``<p>`` is a line, each table row is a line."""
    for child in el:
        tag = local_name(child.tag)
        cls = _classes(child)
        if "eli-title" in cls or cls & {"oj-ti-art", "oj-sti-art"}:
            continue
        if tag == "p":
            text = _text(child)
            if text:
                yield text
        elif tag == "tr":
            cells = [_text(td) for td in child if local_name(td.tag) in ("td", "th")]
            line = " ".join(c for c in cells if c)
            if line:
                yield line
        else:
            yield from _blocks(child)


def parse_act(xhtml: bytes, celex: str, retrieved_at: str | None = None) -> list[Provision]:
    """Turn a CELLAR XHTML manifestation into article / paragraph provisions."""
    root = parse_xml(xhtml, f"CELEX {celex}")
    instrument, regulator = _instrument(root, celex)
    url = EURLEX_URL.format(celex=celex)
    out: list[Provision] = []
    for div in root.iter():
        if local_name(div.tag) != "div":
            continue
        m = _ART_ID.match(div.get("id") or "")
        if not m:
            continue
        art = m["n"]
        title = ""
        for el in div.iter():
            if "oj-sti-art" in _classes(el):
                title = _text(el).rstrip("`").strip()
                break
        title = title or f"Article {art}"
        paras = [
            (pm["n"], child)
            for child in div
            if local_name(child.tag) == "div" and (pm := _PARA_ID.match(child.get("id") or ""))
        ]
        units: list[tuple[str, str]] = []
        if paras:
            for n, child in paras:
                lines = list(_blocks(child))
                if lines:
                    lines[0] = _LEADING_NUM.sub("", lines[0])
                    units.append((f"Article {art}({int(n)})", "\n".join(lines)))
        else:
            lines = list(_blocks(div))
            if lines:
                units.append((f"Article {art}", "\n".join(lines)))
        for ref, text in units:
            if not text.strip():
                continue
            out.append(
                Provision(
                    jurisdiction="EU",
                    regulator=regulator,
                    instrument=instrument,
                    provision_id=f"{instrument}, {ref}",
                    title=title,
                    source_url=f"{url}#art_{art}",
                    source_licence=ATTRIBUTION,
                    position=POSITION,
                    text=text,
                    retrieved_at=retrieved_at,
                )
            )
    return out


def _instrument(root: ET.Element, celex: str) -> tuple[str, str]:
    """Short act name and issuing institution(s) from the document title."""
    for el in root.iter():
        if "oj-doc-ti" in _classes(el):
            m = re.match(r"^(?P<name>.+?)\s+OF THE\s+(?P<by>.+)$", _text(el))
            if m:
                first, _, rest = m["name"].partition(" ")
                by = m["by"].upper()
                if "PARLIAMENT" in by and "COUNCIL" in by:
                    issuer = "European Parliament and Council"
                elif "COMMISSION" in by:
                    issuer = "European Commission"
                elif "COUNCIL" in by:
                    issuer = "Council of the European Union"
                else:
                    issuer = "European Union"
                return f"{first.capitalize()} {rest}".strip(), issuer
            break
    return name_from_celex(celex), "European Union"


class EurLexAdapter:
    """Fetch EU acts by CELEX number from CELLAR and split them into articles."""

    name = "eurlex"
    redistribution_warning = None

    def __init__(
        self,
        celex: Iterable[str],
        *,
        articles: Iterable[str] | None = None,
        path: str | Path | None = None,
        client: HttpClient | None = None,
        clock: Clock = utc_now,
    ) -> None:
        self.celex = [resolve_celex(c) for c in celex]
        self.path = Path(path) if path else None
        if not self.celex and self.path is None:
            raise SourceError("EUR-Lex: give at least one CELEX number or shortcut")
        if self.path is not None and self.path.is_file() and len(self.celex) != 1:
            raise SourceError("EUR-Lex: a saved file (--path FILE) needs exactly one --celex")
        self.articles = {a.strip() for a in articles or [] if a.strip()}
        self.client = client or HttpClient(min_interval=MIN_INTERVAL)
        self.clock = clock

    def _documents(self) -> Iterator[tuple[str, bytes, str | None]]:
        """(celex, xhtml, retrieved_at) for each act, from files or CELLAR."""
        if self.path is not None:
            if self.path.is_file():
                yield self.celex[0], self.path.read_bytes(), None
                return
            wanted = set(self.celex)
            for file in user_files(self.path, (".xhtml", ".html", ".xml")):
                try:
                    celex = resolve_celex(file.stem)
                except SourceError as exc:
                    if wanted:
                        continue
                    raise SourceError(f"{file}: {exc}") from exc
                if not wanted or celex in wanted:
                    yield celex, file.read_bytes(), None
            return
        retrieved = iso_date(self.clock)
        for celex in self.celex:
            resp = self.client.get(
                CELLAR_URL.format(celex=celex),
                {"Accept": "application/xhtml+xml", "Accept-Language": "eng"},
            )
            yield celex, resp.body, retrieved

    def provisions(self) -> Iterator[Provision]:
        for celex, body, retrieved in self._documents():
            provs = parse_act(body, celex, retrieved)
            if self.articles:
                provs = [p for p in provs if _article_of(p.provision_id) in self.articles]
            if not provs:
                raise SourceError(f"no articles parsed from CELEX {celex}")
            yield from provs


def _article_of(provision_id: str) -> str:
    m = re.search(r"Article (\w+?)(?:\(|$)", provision_id)
    return m.group(1) if m else ""
