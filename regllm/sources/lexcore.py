"""lexcore's pinned corpus: local files only, never any network access.

`lexcore <https://github.com/esploro-group/lexcore>`_ keeps verbatim
financial regulation in ``corpus/``: a ``MANIFEST.json`` (schema
``lexcore-corpus-manifest/1``) listing one JSONL file per document, each row a
provision pinned by the sha256 of its text. This adapter reads that directory
(a lexcore checkout's ``corpus/``, carveout's ``vendor/lexcore/corpus/``, or a
lexcore checkout root) and maps every row onto a :class:`Provision`.

* The lexcore ``id`` is kept exactly as ``provision_id`` so records join back
  to lexcore and carveout.
* Heading-only rows (empty ``text``) and documents or rows with
  ``store_text: false`` are skipped.
* Every row's hash is checked before it is yielded: regllm's
  :func:`~regllm.schema.text_hash` must equal ``"sha256:" + row["sha256"]``.
  A mismatch (edited text, or text lexcore stored in a form other than NFC)
  raises :class:`SourceError`, so a record's provenance hash is always the
  lexcore pin.
* ``position`` is ``ships`` only for licences docs/legal-positions.md already
  treats that way; any other licence stays ``user-files``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from regllm.errors import SchemaError, SourceError
from regllm.schema import Provision, text_hash
from regllm.sources import legislation_uk
from regllm.sources.ecfr import regulator_for

#: Redistribution position declared for the source as a whole: the most
#: restrictive one, since a corpus can mix licences. Each provision carries its
#: own position from :data:`SHIPS_LICENCES`.
POSITION = "user-files"
MANIFEST_NAME = "MANIFEST.json"
MANIFEST_SCHEMA = "lexcore-corpus-manifest/1"

#: lexcore licence ids whose text regllm already ships (docs/legal-positions.md).
#: Anything else stays ``user-files`` until legal-positions.md covers it.
SHIPS_LICENCES = frozenset({"public-domain", "OGL-3.0", "EUR-Lex-reuse", "PDL-1.0", "CC-BY-4.0"})

#: lexcore ``source`` -> regllm jurisdiction code.
JURISDICTIONS: Mapping[str, str] = {
    "ecfr": "US",
    "uscode": "US",
    "eurlex": "EU",
    "legislation-uk": "UK",
    "egov": "JP",
    "justice-ca": "CA",
    "legislation-au": "AU",
    "hkel": "HK",
}

#: Issuing body per lexcore ``source``, for sources whose rows do not say more.
#: ``ecfr`` uses :func:`regllm.sources.ecfr.regulator_for` and
#: ``legislation-uk`` the document type (``ukpga`` / ``uksi`` / ...) instead.
REGULATORS: Mapping[str, str] = {
    "uscode": "US Congress",
    "eurlex": "European Union",
    "legislation-uk": "UK legislature",
    "egov": "National Diet of Japan",
    "justice-ca": "Parliament of Canada",
    "legislation-au": "Parliament of Australia",
    "hkel": "Legislative Council of Hong Kong",
}

_CFR_RE = re.compile(r"^(?P<title>\d+)\s+CFR\s+(?P<part>\d+)")
_WS_RE = re.compile(r"\s+")


def lexcore_sha256(text: str) -> str:
    """lexcore's own hash (``src/lexcore/hashing.py``): whitespace-collapsed, no NFC."""
    return hashlib.sha256(_WS_RE.sub(" ", text).strip().encode("utf-8")).hexdigest()


def position_for(licence: str | None) -> str:
    """``ships`` for licences legal-positions.md already ships, else ``user-files``."""
    return "ships" if licence in SHIPS_LICENCES else "user-files"


def language_for(lang: str | None) -> str | None:
    """Two-letter ISO 639-1 code from a language tag (``zh-Hant`` -> ``zh``)."""
    if not lang:
        return None
    code = lang.split("-", 1)[0].strip().lower()
    return code if re.fullmatch(r"[a-z]{2}", code) else None


def regulator_for_doc(source: str, doc: str) -> str:
    """The issuing body for a lexcore document."""
    if source == "ecfr":
        m = _CFR_RE.match(doc)
        return regulator_for(int(m["title"]), m["part"]) if m else "US federal agency"
    if source == "legislation-uk":
        kind = doc.split("/", 1)[0]
        return legislation_uk._REGULATORS.get(kind, REGULATORS[source])
    return REGULATORS[source]


class LexcoreCorpusAdapter:
    """Read lexcore's pinned corpus from a local directory; never fetches anything."""

    name = "lexcore"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _corpus_dir(self) -> Path:
        if (self.path / MANIFEST_NAME).is_file():
            return self.path
        if (self.path / "corpus" / MANIFEST_NAME).is_file():
            return self.path / "corpus"
        raise SourceError(
            f"no lexcore {MANIFEST_NAME} in {self.path} (pass a lexcore checkout's corpus/ "
            "directory, or carveout's vendor/lexcore/corpus/)"
        )

    def _manifest(self, root: Path) -> list[dict[str, Any]]:
        where = root / MANIFEST_NAME
        try:
            manifest = json.loads(where.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SourceError(f"{where}: invalid JSON ({exc.msg})") from exc
        if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
            got = manifest.get("schema") if isinstance(manifest, dict) else None
            raise SourceError(f"{where}: expected schema {MANIFEST_SCHEMA!r}, got {got!r}")
        docs = manifest.get("docs")
        if not isinstance(docs, list) or not all(isinstance(d, dict) for d in docs):
            raise SourceError(f"{where}: 'docs' must be a list of objects")
        return docs

    def provisions(self) -> Iterator[Provision]:
        root = self._corpus_dir()
        seen: dict[str, str] = {}
        for entry in self._manifest(root):
            if entry.get("store_text") is False:
                continue  # licence does not allow lexcore to keep the text
            rel = entry.get("path")
            if not isinstance(rel, str) or not rel:
                raise SourceError(f"{root / MANIFEST_NAME}: a docs entry has no 'path'")
            file = (root / rel).resolve()
            if not file.is_relative_to(root.resolve()):
                raise SourceError(f"{root / MANIFEST_NAME}: path {rel!r} points outside {root}")
            if not file.is_file():
                raise SourceError(f"{root / MANIFEST_NAME}: listed file {rel!r} not found")
            for prov in self._read_doc(file, rel, entry):
                if prov.provision_id in seen:
                    raise SourceError(
                        f"duplicate provision_id {prov.provision_id!r} in {rel} "
                        f"(first seen in {seen[prov.provision_id]})"
                    )
                seen[prov.provision_id] = rel
                yield prov

    def _read_doc(self, file: Path, rel: str, entry: Mapping[str, Any]) -> Iterator[Provision]:
        with file.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                where = f"{rel}:{lineno}"
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SourceError(f"{where}: invalid JSON ({exc.msg})") from exc
                if not isinstance(row, dict):
                    raise SourceError(f"{where}: each row must be a JSON object")
                prov = self._map_row(row, entry, where)
                if prov is not None:
                    yield prov

    def _map_row(
        self, row: Mapping[str, Any], entry: Mapping[str, Any], where: str
    ) -> Provision | None:
        text = row.get("text") or ""
        if row.get("store_text") is False or not text.strip():
            return None  # heading-only row, or text lexcore may not keep
        pid = row.get("id")
        if not isinstance(pid, str) or not pid:
            raise SourceError(f"{where}: row has no 'id'")
        pinned = row.get("sha256")
        if not isinstance(pinned, str) or not pinned:
            raise SourceError(f"{where}: provision {pid!r} has no sha256 pin")
        if text_hash(text) != f"sha256:{pinned}":
            reason = (
                "the text is not in Unicode NFC form, so regllm's hash would differ from the pin"
                if lexcore_sha256(text) == pinned
                else "the text does not match its lexcore sha256 pin"
            )
            raise SourceError(f"{where}: provision {pid!r}: {reason}; refusing to read it")
        source = row.get("source") or entry.get("source")
        if source not in JURISDICTIONS:
            raise SourceError(f"{where}: provision {pid!r}: unknown lexcore source {source!r}")
        doc = row.get("doc") or entry.get("doc") or ""
        authoritative = entry.get("authoritative")
        try:
            return Provision.from_dict(
                {
                    "jurisdiction": JURISDICTIONS[source],
                    "regulator": regulator_for_doc(source, doc),
                    "instrument": doc,
                    "provision_id": pid,
                    "title": row.get("heading") or pid,
                    "source_url": row.get("source_url"),
                    "source_licence": entry.get("attribution"),
                    "text": text,
                    "retrieved_at": row.get("retrieved_at"),
                    "position": position_for(entry.get("licence")),
                    "language": language_for(entry.get("lang") or row.get("lang")),
                    "translation": (not authoritative) if isinstance(authoritative, bool) else None,
                }
            )
        except SchemaError as exc:
            raise SourceError(f"{where}: {exc}") from exc
