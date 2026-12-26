import gzip
from datetime import datetime, timezone

import pytest

from regllm.errors import SourceError
from regllm.sources.http import (
    DEFAULT_USER_AGENT,
    HttpClient,
    HttpResponse,
    offline_from_env,
    parse_retry_after,
)
from tests.fakes import FakeFetch, FakeTime, client


@pytest.mark.parametrize(
    "value, expected",
    [
        ("1", True),
        ("true", True),
        ("yes", True),
        ("on", True),
        ("", False),
        ("0", False),
        ("false", False),
        ("no", False),
        ("off", False),
    ],
)
def test_offline_env_accepted_values(value, expected, monkeypatch):
    for variant in (value, value.title(), f" \t{value.upper()}\n"):
        assert offline_from_env({"REGLLM_OFFLINE": variant}) is expected
        monkeypatch.setenv("REGLLM_OFFLINE", variant)
        assert HttpClient(FakeFetch()).offline is expected


def test_offline_env_unset(monkeypatch):
    monkeypatch.delenv("REGLLM_OFFLINE", raising=False)
    assert offline_from_env({}) is False
    assert offline_from_env() is False


@pytest.mark.parametrize("value", ["enabled", "y", "offline", "2", "n", " \tEnAbLeD\n"])
def test_offline_env_rejects_unknown_values(value, monkeypatch):
    monkeypatch.setenv("REGLLM_OFFLINE", value)
    with pytest.raises(SourceError, match="REGLLM_OFFLINE") as exc:
        offline_from_env({"REGLLM_OFFLINE": value})
    message = str(exc.value)
    assert repr(value) in message
    assert "1, true, yes, on" in message
    assert "0, false, no, off" in message
    assert "empty or unset" in message
    fetch = FakeFetch()
    with pytest.raises(SourceError, match="REGLLM_OFFLINE"):
        HttpClient(fetch)
    assert fetch.calls == []


def test_retry_after_seconds_and_http_date():
    now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    assert parse_retry_after("7") == 7.0
    assert parse_retry_after("Sun, 20 Dec 2026 12:00:30 GMT", now) == 30.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("soon") is None


def test_429_backs_off_using_retry_after():
    fetch = FakeFetch(
        {
            "https://x.test/": [
                HttpResponse(429, b"", {"Retry-After": "12"}),
                HttpResponse(429, b"", {"retry-after": "3"}),
                HttpResponse(200, b"ok"),
            ]
        }
    )
    timer = FakeTime()
    resp = client(fetch, timer, min_interval=0).get("https://x.test/a")
    assert resp.body == b"ok"
    assert len(fetch.calls) == 3
    assert timer.sleeps == [12.0, 3.0]


def test_429_without_retry_after_uses_exponential_backoff():
    fetch = FakeFetch(
        {
            "https://x.test/": [
                HttpResponse(429, b""),
                HttpResponse(503, b""),
                HttpResponse(200, b""),
            ]
        }
    )
    timer = FakeTime()
    client(fetch, timer, min_interval=0).get("https://x.test/")
    assert timer.sleeps == [2.0, 4.0]


def test_gives_up_after_max_retries():
    fetch = FakeFetch(
        {"https://x.test/": lambda u, h: HttpResponse(429, b"", {"Retry-After": "1"})}
    )
    with pytest.raises(SourceError, match="HTTP 429"):
        client(fetch, min_interval=0, max_retries=2).get("https://x.test/")
    assert len(fetch.calls) == 3


def test_refuses_retry_after_beyond_limit():
    fetch = FakeFetch({"https://x.test/": HttpResponse(429, b"", {"Retry-After": "9999"})})
    with pytest.raises(SourceError, match="Retry-After"):
        client(fetch, min_interval=0, max_wait=60).get("https://x.test/")


def test_min_interval_between_requests():
    fetch = FakeFetch({"https://x.test/": lambda u, h: HttpResponse(200, b"")})
    timer = FakeTime()
    c = client(fetch, timer, min_interval=5.0)
    for _ in range(3):
        c.get("https://x.test/")
    assert timer.sleeps == [5.0, 5.0]


def test_gzip_body_is_decoded_and_user_agent_sent():
    payload = gzip.compress(b"<xml/>")
    fetch = FakeFetch({"https://x.test/": HttpResponse(200, payload, {"Content-Encoding": "gzip"})})
    resp = client(fetch).get("https://x.test/")
    assert resp.body == b"<xml/>"
    assert fetch.calls[0][1]["User-Agent"] == DEFAULT_USER_AGENT


def test_non_200_is_an_error():
    fetch = FakeFetch()
    with pytest.raises(SourceError, match="HTTP 404"):
        client(fetch).get("https://x.test/missing")
