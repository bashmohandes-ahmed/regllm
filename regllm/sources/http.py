"""Polite HTTP access for network source adapters, built on the standard library.

Network access is always injectable: an adapter takes a :class:`HttpClient`,
and a client takes a ``fetch`` function with the signature
``fetch(url, headers) -> HttpResponse``. Tests pass a fake ``fetch`` that
serves recorded fixtures, so no test ever opens a network connection.

The client adds what every upstream asks of automated clients:

* a minimum interval between requests (a crawl delay / rate limit);
* backing off on HTTP 429 and 503, honouring ``Retry-After`` (seconds or an
  HTTP date) and giving up after a bounded number of retries;
* transparent gzip decoding, since some APIs (eCFR) refuse requests that do
  not accept gzip.

Corporate networks: the default fetcher honours the standard proxy variables
(``HTTPS_PROXY``, ``HTTP_PROXY``, ``NO_PROXY``, in either case) and a custom CA
bundle from ``SSL_CERT_FILE`` / ``SSL_CERT_DIR`` (or ``REQUESTS_CA_BUNDLE``).
Air-gapped use: an offline client (``offline=True`` or ``REGLLM_OFFLINE=1``)
refuses every request, so only local files can be read.
``REGLLM_OFFLINE`` accepts 1/true/yes/on for offline mode, or 0/false/no/off,
empty or unset for online mode. Values are case-insensitive with surrounding
whitespace ignored; any other value is an error.
"""

from __future__ import annotations

import gzip
import os
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from regllm import __version__
from regllm.errors import SourceError

OFFLINE_ENV = "REGLLM_OFFLINE"
DEFAULT_USER_AGENT = f"regllm/{__version__} (+https://github.com/esploro-group/regllm)"
RETRY_STATUSES = (429, 503)


@dataclass
class HttpResponse:
    status: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)
    url: str = ""

    def header(self, name: str) -> str | None:
        lname = name.lower()
        for key, value in self.headers.items():
            if key.lower() == lname:
                return value
        return None

    def text(self, encoding: str = "utf-8") -> str:
        return self.body.decode(encoding, errors="replace")


Fetch = Callable[[str, Mapping[str, str]], HttpResponse]


def ssl_context(environ: Mapping[str, str] | None = None) -> ssl.SSLContext:
    """TLS context that trusts ``SSL_CERT_FILE`` / ``SSL_CERT_DIR`` when set.

    ``REQUESTS_CA_BUNDLE`` is accepted as a fallback for ``SSL_CERT_FILE``,
    since many corporate machines already set it for other Python tools.
    """
    env = os.environ if environ is None else environ
    cafile = env.get("SSL_CERT_FILE") or env.get("REQUESTS_CA_BUNDLE") or None
    capath = env.get("SSL_CERT_DIR") or None
    if cafile and not os.path.isfile(cafile):
        raise SourceError(f"CA bundle not found: {cafile} (from SSL_CERT_FILE/REQUESTS_CA_BUNDLE)")
    if capath and not os.path.isdir(capath):
        raise SourceError(f"CA directory not found: {capath} (from SSL_CERT_DIR)")
    if cafile or capath:
        return ssl.create_default_context(cafile=cafile, capath=capath)
    return ssl.create_default_context()


def build_opener(environ: Mapping[str, str] | None = None) -> urllib.request.OpenerDirector:
    """urllib opener using the environment's proxy settings and CA bundle."""
    env = os.environ if environ is None else environ
    proxies = {}
    for scheme in ("http", "https"):
        value = env.get(f"{scheme}_proxy") or env.get(f"{scheme.upper()}_PROXY")
        if value:
            proxies[scheme] = value
    # NO_PROXY is applied by urllib's ProxyHandler itself, from os.environ.
    return urllib.request.build_opener(
        urllib.request.ProxyHandler(proxies),
        urllib.request.HTTPSHandler(context=ssl_context(env)),
    )


def urllib_fetch(url: str, headers: Mapping[str, str], timeout: float = 60.0) -> HttpResponse:
    """Default fetcher: one GET with :mod:`urllib`, following redirects.

    Uses the proxy and CA settings from the environment (see
    :func:`build_opener`). HTTP error statuses are returned as responses (not
    raised) so the client can decide whether to retry.
    """
    if not url.startswith(("https://", "http://")):
        raise SourceError(f"refusing to fetch non-HTTP URL: {url}")
    opener = build_opener()
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with opener.open(request, timeout=timeout) as resp:
            return HttpResponse(resp.status, resp.read(), dict(resp.headers), resp.geturl())
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp is not None else b""
        return HttpResponse(exc.code, body, dict(exc.headers or {}), url)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SourceError(f"could not reach {url}: {exc}") from exc


def offline_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """Read and validate ``REGLLM_OFFLINE`` before a network source starts."""
    env = os.environ if environ is None else environ
    value = env.get(OFFLINE_ENV, "")
    normalised = value.strip().lower()
    if normalised in ("1", "true", "yes", "on"):
        return True
    if normalised in ("", "0", "false", "no", "off"):
        return False
    raise SourceError(
        f"invalid {OFFLINE_ENV} value {value!r}: expected "
        "1, true, yes, on (offline) or 0, false, no, off (online); "
        "empty or unset also means online"
    )


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Seconds to wait from a ``Retry-After`` header, or ``None`` if absent/invalid."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (when - now).total_seconds())


def decode_body(resp: HttpResponse) -> bytes:
    """Return the body, gunzipped if it is gzip-encoded."""
    encoding = (resp.header("Content-Encoding") or "").lower()
    if "gzip" in encoding or resp.body[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(resp.body)
        except (OSError, EOFError) as exc:
            raise SourceError(f"{resp.url}: invalid gzip body ({exc})") from exc
    return resp.body


class HttpClient:
    """Rate-limited GET client with retry/backoff on 429 and 503.

    ``min_interval`` is the minimum number of seconds between the starts of
    two requests. ``sleep`` and ``monotonic`` are injectable for tests.
    """

    def __init__(
        self,
        fetch: Fetch | None = None,
        *,
        min_interval: float = 1.0,
        max_retries: int = 5,
        max_wait: float = 300.0,
        user_agent: str | None = None,
        offline: bool | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.fetch = fetch or urllib_fetch
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.max_wait = max_wait
        self.user_agent = user_agent or DEFAULT_USER_AGENT
        self.offline = offline_from_env() if offline is None else offline
        self.sleep = sleep
        self.monotonic = monotonic
        self._last: float | None = None
        self.requests = 0

    def _throttle(self) -> None:
        if self._last is not None:
            wait = self.min_interval - (self.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
        self._last = self.monotonic()

    def get(self, url: str, headers: Mapping[str, str] | None = None) -> HttpResponse:
        """GET ``url``; returns a response with a decoded body and status 200.

        Raises :class:`SourceError` for any other final status.
        """
        if self.offline:
            raise SourceError(
                f"offline mode: not fetching {url}. Read local files instead "
                "(--path), or run without --offline / REGLLM_OFFLINE."
            )
        merged = {"User-Agent": self.user_agent, **(headers or {})}
        attempt = 0
        while True:
            self._throttle()
            self.requests += 1
            resp = self.fetch(url, merged)
            if resp.status in RETRY_STATUSES and attempt < self.max_retries:
                wait = parse_retry_after(resp.header("Retry-After"))
                if wait is None:
                    wait = min(self.max_wait, 2.0 ** (attempt + 1))
                if wait > self.max_wait:
                    raise SourceError(
                        f"{url}: server asked to wait {wait:.0f}s (Retry-After), "
                        f"more than the {self.max_wait:.0f}s limit; try again later"
                    )
                self.sleep(wait)
                attempt += 1
                continue
            if resp.status != 200:
                raise SourceError(f"{url}: HTTP {resp.status}")
            return HttpResponse(resp.status, decode_body(resp), resp.headers, resp.url or url)
