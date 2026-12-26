"""Registry of named sources, so the CLI (or a script) can pick one by name.

Each entry says whether regllm may fetch and ship the text, or whether the
source is read from user-supplied files only. Installed packages can add sources
through the :data:`PLUGIN_GROUP` entry-point group (docs/sources.md).
"""

from __future__ import annotations

import importlib.metadata
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from regllm.errors import SourceError
from regllm.schema import POSITIONS
from regllm.sources import (
    australia,
    brazil,
    ecfr,
    eurlex,
    fca,
    india,
    japan,
    legislation_uk,
    lexcore,
    mas,
    saudi,
    sg_statutes,
    uae,
)
from regllm.sources._util import Clock, check_language, utc_now
from regllm.sources.base import SourceAdapter
from regllm.sources.documents import DocumentFilesAdapter, DocumentSource, FetchedPagesAdapter
from regllm.sources.ecfr import EcfrAdapter
from regllm.sources.eurlex import EurLexAdapter
from regllm.sources.fca import FcaHandbookAdapter
from regllm.sources.http import Fetch, HttpClient
from regllm.sources.legislation_uk import CRAWL_DELAY, UkLegislationAdapter
from regllm.sources.mas import MasAdapter
from regllm.sources.sg_statutes import SgStatutesAdapter


@dataclass
class SourceOptions:
    """Options shared by every source; each source uses the ones it needs."""

    select: list[str] = field(default_factory=list)
    date: str | None = None
    celex: list[str] = field(default_factory=list)
    articles: list[str] = field(default_factory=list)
    url: list[str] = field(default_factory=list)
    crawl_delay: float = CRAWL_DELAY
    path: str | None = None
    act: str | None = None
    instrument: str | None = None
    user_agent: str | None = None
    #: Refuse all network access; only local files (``path``) are read.
    offline: bool = False
    #: ISO 639-1 language of user-supplied text, if not detected from the script.
    language: str | None = None
    #: uae-federal / ksa-boe: mark the law's own words ``ships`` (portal notes stripped).
    law_text_ships: bool = False


@dataclass(frozen=True)
class SourceSpec:
    name: str
    summary: str
    #: True if the source is fetched over the network.
    network: bool
    #: Redistribution position (docs/legal-positions.md): one of
    #: :data:`regllm.schema.POSITIONS`.
    position: str
    factory: Callable[[SourceOptions, HttpClient, Clock], SourceAdapter]


def _need(value: Any, flag: str, source: str) -> Any:
    if not value:
        raise SourceError(f"--source {source} needs {flag}")
    return value


def _ecfr(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    select = o.select if o.path else _need(o.select, "--select (or --path)", "ecfr")
    return EcfrAdapter(select, date=o.date, path=o.path, client=client, clock=clock)


def _eurlex(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    celex = o.celex if o.path else _need(o.celex, "--celex (or --path)", "eurlex")
    return EurLexAdapter(celex, articles=o.articles, path=o.path, client=client, clock=clock)


def _uk(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    urls = o.url if o.path else _need(o.url, "--url (or --path)", "uk-legislation")
    return UkLegislationAdapter(
        urls, path=o.path, crawl_delay=o.crawl_delay, client=client, clock=clock
    )


def _fca(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    return FcaHandbookAdapter(_need(o.path, "--path", "fca"))


def _sg(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    return SgStatutesAdapter(
        _need(o.act, "--act", "sg-statutes"),
        path=o.path,
        act_title=o.instrument,
        client=client,
        clock=clock,
    )


def _mas(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    return MasAdapter(_need(o.path, "--path", "mas"), instrument=o.instrument)


def _lexcore(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    return lexcore.LexcoreCorpusAdapter(_need(o.path, "--path", "lexcore"))


def _files(spec: DocumentSource) -> Callable[[SourceOptions, HttpClient, Clock], SourceAdapter]:
    """Factory for a your-files-only source: the HTTP client is never passed on."""

    def make(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
        return DocumentFilesAdapter(
            spec,
            _need(o.path, "--path", spec.name),
            instrument=o.instrument,
            language=o.language,
            law_text_ships=o.law_text_ships,
            source_url=o.url[0] if o.url else None,
        )

    return make


def _pages(spec: DocumentSource, parse: Any = None) -> Callable[..., SourceAdapter]:
    """Factory for a fetch-for-user source that reads HTML pages named with --url."""

    def make(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
        if not o.path:
            _need(o.url, "--url (or --path)", spec.name)
        return FetchedPagesAdapter(
            spec,
            o.url,
            path=o.path,
            instrument=o.instrument,
            language=o.language,
            client=client,
            clock=clock,
            parse=parse,
        )

    return make


def _india_code(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    return india.IndiaCodeAdapter(o.act, path=o.path, client=client, clock=clock)


def _planalto(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    return brazil.PlanaltoAdapter(
        o.url, path=o.path, instrument=o.instrument, client=client, clock=clock
    )


def _bcb(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    return brazil.BcbAdapter(o.act, path=o.path, client=client, clock=clock)


def _cvm(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    return brazil.CvmFilesAdapter(
        _need(o.path, "--path", "br-cvm"),
        instrument=o.instrument,
        source_url=o.url[0] if o.url else None,
    )


def _egov(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    return japan.EgovAdapter(o.act, articles=o.articles, path=o.path, client=client, clock=clock)


def _frl(o: SourceOptions, client: HttpClient, clock: Clock) -> SourceAdapter:
    if o.path:
        raise SourceError(
            "--source au-frl does not read saved files (--path); for a machine without network "
            "access, run 'regllm fetch' elsewhere and give its output folder to 'regllm build'"
        )
    select = _need(o.select, "--select", "au-frl")
    return australia.FrlAdapter(select, date=o.date, client=client, clock=clock)


#: Sources whose law text the user may mark ``ships`` with --law-text-ships.
LAW_TEXT_SHIPS = ("uae-federal", "ksa-boe")


SOURCES: dict[str, SourceSpec] = {
    s.name: s
    for s in (
        SourceSpec("ecfr", "US eCFR (SEC, CFTC, CFPB, FinCEN, ...)", True, ecfr.POSITION, _ecfr),
        SourceSpec("eurlex", "EU acts from EUR-Lex via CELLAR", True, eurlex.POSITION, _eurlex),
        SourceSpec("uk-legislation", "UK legislation.gov.uk", True, legislation_uk.POSITION, _uk),
        SourceSpec("fca", "FCA Handbook, local files", False, fca.POSITION, _fca),
        SourceSpec(
            "sg-statutes",
            "Singapore Statutes Online (03:00-07:00 SGT) or a local copy",
            True,
            sg_statutes.POSITION,
            _sg,
        ),
        SourceSpec("mas", "MAS notices and guidelines, local files", False, mas.POSITION, _mas),
        SourceSpec(
            "lexcore", "lexcore pinned corpus, local files", False, lexcore.POSITION, _lexcore
        ),
        # India
        SourceSpec("india-code", "India Code central Acts", True, india.POSITION, _india_code),
        SourceSpec("sebi", "SEBI, local files", False, "user-files", _files(india.SEBI)),
        SourceSpec("rbi", "RBI, local files", False, "user-files", _files(india.RBI)),
        SourceSpec("ifsca", "IFSCA, local files", False, "user-files", _files(india.IFSCA)),
        # Brazil
        SourceSpec("br-planalto", "Brazil laws and decrees", True, brazil.POSITION, _planalto),
        SourceSpec("br-bcb", "Banco Central do Brasil normativos", True, brazil.POSITION, _bcb),
        SourceSpec("br-cvm", "CVM resolutions, local files", False, brazil.POSITION, _cvm),
        # Japan
        SourceSpec("jp-egov", "Japan e-Gov law API", True, japan.POSITION, _egov),
        SourceSpec("jp-fsa", "Japan FSA, local files", False, "ships", _files(japan.FSA)),
        SourceSpec(
            "jp-jlt",
            "Japanese Law Translation, local files",
            False,
            "user-files",
            _files(japan.JLT),
        ),
        # Australia
        SourceSpec(
            "au-frl",
            "Australia's Federal Register of Legislation",
            True,
            australia.POSITION,
            _frl,
        ),
        # United Arab Emirates
        SourceSpec(
            "uae-federal",
            "UAE federal laws, local files",
            False,
            "user-files",
            _files(uae.UAE_FEDERAL),
        ),
        SourceSpec(
            "cbuae", "Central Bank of the UAE, local files", False, "user-files", _files(uae.CBUAE)
        ),
        SourceSpec(
            "uae-cma",
            "UAE Capital Market Authority pages",
            True,
            "fetch-for-user",
            _pages(uae.UAE_CMA),
        ),
        SourceSpec(
            "vara",
            "Dubai VARA rulebook pages",
            True,
            "fetch-for-user",
            _pages(uae.VARA, uae.parse_vara_page),
        ),
        SourceSpec(
            "dfsa", "DFSA Rulebook (DIFC), local files", False, "user-files", _files(uae.DFSA)
        ),
        SourceSpec("difc", "DIFC laws, local files", False, "user-files", _files(uae.DIFC)),
        SourceSpec("adgm", "ADGM / FSRA, local files", False, "user-files", _files(uae.ADGM)),
        # Saudi Arabia
        SourceSpec(
            "ksa-boe",
            "Saudi laws (Bureau of Experts), local files",
            False,
            "user-files",
            _files(saudi.KSA_BOE),
        ),
        SourceSpec("sama", "SAMA Rulebook, local files", False, "user-files", _files(saudi.SAMA)),
        SourceSpec(
            "ksa-cma",
            "Saudi Capital Market Authority pages",
            True,
            "fetch-for-user",
            _pages(saudi.KSA_CMA),
        ),
    )
}


#: Entry-point group in which other packages register a :class:`SourceSpec`.
PLUGIN_GROUP = "regllm.sources"


def _plugin_entry_points() -> list[tuple[str, importlib.metadata.EntryPoint]]:
    """``(package name, entry point)`` pairs in a fixed order. Runs no plug-in code."""
    found = [
        (ep.dist.name if ep.dist else "unknown package", ep)
        for ep in importlib.metadata.entry_points(group=PLUGIN_GROUP)
    ]
    return sorted(found, key=lambda pair: (pair[0], pair[1].name))


def plugin_packages() -> dict[str, str]:
    """Plug-in source name -> package that registers it. Runs no plug-in code."""
    packages: dict[str, str] = {}
    for package, ep in _plugin_entry_points():
        if ep.name not in SOURCES:
            packages.setdefault(ep.name, package)
    return packages


def _warn(message: str) -> None:
    print(f"regllm: warning: {message}", file=sys.stderr)


def _load_plugins() -> tuple[dict[str, SourceSpec], dict[str, str]]:
    """Load every plug-in source: specs by name, and error messages by name.

    A name that is already taken keeps its first owner, so a plug-in can never
    replace a built-in source.
    """
    specs: dict[str, SourceSpec] = {}
    errors: dict[str, str] = {}
    owners = dict.fromkeys(SOURCES, "regllm")
    for package, ep in _plugin_entry_points():
        if ep.name in owners:
            _warn(
                f"ignoring source {ep.name!r} from package {package}: "
                f"{owners[ep.name]} already provides it"
            )
            continue
        owners[ep.name] = package
        try:
            spec = ep.load()
            if not isinstance(spec, SourceSpec):
                raise TypeError(f"expected a SourceSpec, got {type(spec).__name__}")
            if spec.position not in POSITIONS:
                raise ValueError(f"position must be one of {POSITIONS}, got {spec.position!r}")
        except Exception as exc:  # a plug-in can fail in any way while it is imported
            errors[ep.name] = (
                f"source {ep.name!r} from package {package} failed to load: "
                f"{type(exc).__name__}: {exc}"
            )
        else:
            specs[ep.name] = spec
    return specs, errors


def create_adapter(
    name: str,
    options: SourceOptions | None = None,
    *,
    fetch: Fetch | None = None,
    clock: Clock = utc_now,
    client: HttpClient | None = None,
) -> SourceAdapter:
    """Build the named adapter. ``fetch``/``client`` replace network access (tests).

    Sources read only from user-supplied files (``fca``, ``mas``, ``sebi``,
    ``rbi``, ``cbuae``, ...) are never given the client at all.

    A plug-in source that fails to load is an error only if it is the one asked
    for; otherwise it is skipped with a warning.
    """
    plugins, errors = _load_plugins()
    if name in errors:
        raise SourceError(errors[name])
    for message in errors.values():
        _warn(f"{message}; skipped")
    spec = SOURCES.get(name) or plugins.get(name)
    if spec is None:
        raise SourceError(f"unknown source {name!r}; choose from {', '.join([*SOURCES, *plugins])}")
    options = options or SourceOptions()
    options.language = check_language(options.language)
    if options.law_text_ships and name not in LAW_TEXT_SHIPS:
        raise SourceError(
            f"--law-text-ships applies only to {' and '.join(LAW_TEXT_SHIPS)}, not {name}"
        )
    if options.offline and spec.network and not options.path:
        raise SourceError(
            f"--offline: --source {name} would fetch over the network; pass --path with "
            "files you saved earlier (or a 'regllm fetch' JSONL directory to 'regllm build')"
        )
    if client is None:
        client = HttpClient(fetch, user_agent=options.user_agent, offline=options.offline or None)
    return spec.factory(options, client, clock)
