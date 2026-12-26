"""Federal Register of Legislation (``au-frl``) adapter, fully offline.

The fixtures are recorded API replies. ``versions_latest.json`` and
``versions_2020.json`` are trimmed to the fields the adapter could use. The
XHTML is cut from the EPUB of the compilation of 4 December 2026 with its markup
unchanged; ss 911A and 911B are complete, some other sections are shortened.
Tests zip the XHTML into an EPUB. No EPUB of the 2019 compilation was recorded,
so tests with ``--date`` serve the same text and check only which one is asked for.
"""

import io
import json
import shutil
import zipfile

import pytest

from regllm.cli import main
from regllm.errors import SourceError
from regllm.schema import text_hash
from regllm.sources import FrlAdapter, SourceAdapter, SourceOptions, create_adapter, registry
from regllm.sources.australia import parse_epub
from regllm.sources.http import DEFAULT_USER_AGENT, HttpResponse
from tests.conftest import FIXTURES
from tests.fakes import FakeFetch, FakeTime, client, fixed_clock

AU = FIXTURES / "au"
API = "https://api.prod.legislation.gov.au/v1"
CLOCK = fixed_clock(2026, 12, 20, 12, 0)
ACT = "Corporations Act 2001 (Cth)"


def make_epub(documents):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for number, xhtml in documents.items():
            z.writestr(f"OEBPS/document_{number}/document_{number}.html", xhtml)
        z.writestr("OEBPS/document.opf", "<package/>")
    return buffer.getvalue()


def epub():
    # Volume 7 is stored first, and as volume 10, so file order and text order
    # of the names would both be wrong.
    volumes = {10: 7, 1: 1, 4: 4}
    return make_epub(
        {
            new: (AU / f"OEBPS/document_{old}/document_{old}.html").read_bytes()
            for new, old in volumes.items()
        }
    )


def frl_fetch(**version):
    """Serve the recorded replies; ``version`` overrides fields of the version reply."""

    def reply(name):
        data = json.loads((AU / name).read_text(encoding="utf-8"))
        return HttpResponse(200, json.dumps({**data, **version}).encode())

    return FakeFetch(
        {
            f"{API}/versions/Find(titleId='C2004A00818',asAtSpecification='Latest')": reply(
                "versions_latest.json"
            ),
            f"{API}/versions/Find(titleId='C2004A00818',asAt=": reply("versions_2020.json"),
            f"{API}/documents/find(titleId='C2004A00818',": HttpResponse(200, epub()),
        }
    )


def adapter(fetch, timer=None, date=None):
    return FrlAdapter(["C2004A00818"], date=date, client=client(fetch, timer), clock=CLOCK)


def page(body):
    return f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{body}</body></html>'


def heading(number, title="Heading"):
    return f'<p class="ActHead5"><span class="CharSectno">{number}</span>&#xa0; {title}</p>'


def parse(body, title_id="C2004A00818", name="Test Act 2001"):
    return parse_epub(make_epub({1: page(body)}), title_id, name, "2026-01-01", "2026-12-20")


# ---------------------------------------------------------------- compilation choice


def test_latest_compilation():
    fetch = frl_fetch()
    source = adapter(fetch)
    assert isinstance(source, SourceAdapter)
    provs = list(source.provisions())
    assert [url for url, _ in fetch.calls] == [
        f"{API}/versions/Find(titleId='C2004A00818',asAtSpecification='Latest')",
        f"{API}/documents/find(titleId='C2004A00818',asAtSpecification='Latest',type='Primary',"
        "format='Epub',uniqueTypeNumber=0,volumeNumber=0,rectificationVersionNumber=0)",
    ]
    assert {p.source_url for p in provs} == {
        "https://www.legislation.gov.au/C2004A00818/2026-12-04/text"
    }
    assert {headers["User-Agent"] for _, headers in fetch.calls} == {DEFAULT_USER_AGENT}


def test_date_selects_compilation_in_force_and_its_newest_rectification():
    fetch = frl_fetch()
    provs = list(adapter(fetch, date="2020-01-01").provisions())
    # The register corrected this compilation's EPUB once (rectification 1).
    assert [url for url, _ in fetch.calls] == [
        f"{API}/versions/Find(titleId='C2004A00818',asAt=2020-01-01T00:00:00Z)",
        f"{API}/documents/find(titleId='C2004A00818',asAt=2020-01-01T00:00:00Z,type='Primary',"
        "format='Epub',uniqueTypeNumber=0,volumeNumber=0,rectificationVersionNumber=1)",
    ]
    assert {p.source_url for p in provs} == {
        "https://www.legislation.gov.au/C2004A00818/2019-07-01/text"
    }


def test_refuses_a_compilation_not_in_force_on_the_date():
    fetch = frl_fetch()  # its 2020 reply ends on 2020-02-18
    with pytest.raises(SourceError, match="asked for 2021-06-01.*2019-07-01 to 2020-02-18"):
        list(adapter(fetch, date="2021-06-01").provisions())
    assert len(fetch.calls) == 1


def test_compilation_without_an_epub():
    fetch = frl_fetch(documents=[{"type": 0, "format": 2, "rectificationVersionNumber": 0}])
    with pytest.raises(SourceError, match="no EPUB"):
        list(adapter(fetch, date="2020-01-01").provisions())


@pytest.mark.parametrize("status", ["Repealed", "Ceased", 2])
def test_title_no_longer_in_force_is_refused(status):
    with pytest.raises(SourceError, match="not in force.*--date"):
        list(adapter(frl_fetch(status=status)).provisions())


def test_unknown_title_and_bad_replies():
    with pytest.raises(SourceError, match="HTTP 404.*no version of C2004A00818 in force on"):
        list(adapter(FakeFetch(), date="1990-01-01").provisions())
    versions = f"{API}/versions/"
    for body in (b"not json", b"[]", b"{}", b'{"start": null}'):
        with pytest.raises(SourceError, match="expected form"):
            list(adapter(FakeFetch({versions: HttpResponse(200, body)})).provisions())
    fetch = frl_fetch()
    fetch.routes[f"{API}/documents/find(titleId='C2004A00818',"] = HttpResponse(200, b"<html/>")
    with pytest.raises(SourceError, match="not an EPUB"):
        list(adapter(fetch).provisions())


# ------------------------------------------------------------- sections and citations


def test_sections_and_citations_in_volume_order():
    provs = list(adapter(frl_fetch()).provisions())
    assert [p.provision_id for p in provs] == [
        f"{ACT} s 1",
        f"{ACT} s 2",
        f"{ACT} pt 1.5 s 1",  # the small business guide numbers its own sections
        f"{ACT} pt 1.5 s 8",
        f"{ACT} s 911A",
        f"{ACT} s 911B",
        f"{ACT} sch 2 s 1-1",
        f"{ACT} sch 4 cl 1",
    ]
    by_id = {p.provision_id: p for p in provs}
    prov = by_id["Corporations Act 2001 (Cth) s 911A"]
    assert prov.title == "Need for an Australian financial services licence"
    assert prov.instrument == ACT
    assert (prov.jurisdiction, prov.regulator) == ("AU", "Parliament of Australia")
    assert (prov.language, prov.translation) == ("en", False)
    assert prov.retrieved_at == "2026-12-20"
    lines = prov.text.splitlines()
    assert lines[0] == (
        "(1) Subject to this section, a person who carries on a financial services business in "
        "this jurisdiction must hold an Australian financial services licence covering the "
        "provision of the financial services."
    )
    assert lines[1].startswith("Note 1: Also, a person must not provide")
    assert lines[5].startswith("(i) holds an Australian financial services licence")
    assert "\xa0" not in prov.text and "911B Providing" not in prov.text
    # A section ends where its volume, the next heading or the endnotes begin.
    assert by_id[f"{ACT} s 2"].text == "This Act commences on a day to be fixed by Proclamation."
    assert not any("ndnote" in p.text or "penalty units" in p.text for p in provs)


def test_tables_and_formulas():
    (prov,) = parse(
        heading("5")
        + '<p class="subsection">&#xa0;(1)&#xa0;The amount is:</p>'
        + '<p class="Formula"><img src="i.png" alt="Start formula A times 10 end formula" /></p>'
        + "<table><tr><td><p>Item 1</p></td><td><p>10 penalty</p><p>units</p></td></tr></table>"
    )
    assert prov.text.splitlines() == [
        "(1) The amount is:",
        "Start formula A times 10 end formula",
        "Item 1 10 penalty units",
    ]


@pytest.mark.parametrize(
    "title_id, name, number, citation",
    [
        ("F2001B00274", "Corporations Regulations 2001", "7.1.04", "reg 7.1.04"),
        ("F2020L00094", "Example (Data) Rules 2020", "1.4", "r 1.4"),
        ("F2020L00095", "Example Instrument 2020/1", "5", "s 5"),
        ("C2020A00001", "Example Regulations 2020 Validation Act 2020", "5", "s 5"),
    ],
)
def test_citation_word_by_instrument(title_id, name, number, citation):
    (prov,) = parse(heading(number) + "<p>Text.</p>", title_id, name)
    assert prov.provision_id == f"{name} (Cth) {citation}"


def test_no_numbered_sections_is_an_error():
    fetch = frl_fetch()
    fetch.routes[f"{API}/documents/find(titleId='C2004A00818',"] = HttpResponse(
        200, make_epub({1: page("<p>Text without headings.</p>")})
    )
    with pytest.raises(SourceError, match="no numbered sections"):
        list(adapter(fetch).provisions())


# ------------------------------------------------------------ position and attribution


def test_ships_with_prescribed_attribution_and_download_date():
    provs = list(adapter(frl_fetch()).provisions())
    assert {p.position for p in provs} == {"ships"}
    assert {p.source_licence for p in provs} == {
        "Based on content from the Federal Register of Legislation at 20 December 2026. For the "
        "latest information on Australian Government law please go to "
        "https://www.legislation.gov.au. Licensed under CC BY 4.0."
    }


def test_lexcore_cc_by_row_ships(tmp_path):
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURES / "lexcore", corpus)
    manifest = json.loads((corpus / "MANIFEST.json").read_text(encoding="utf-8"))
    (entry,) = [d for d in manifest["docs"] if d["source"] == "legislation-au"]
    entry.update(licence="CC-BY-4.0", store_text=True)
    (corpus / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    text = "Illustrative test text. A person must hold a licence."
    row = {
        "id": "legislation-au:C2099A00001/section/1",
        "heading": "Licence",
        "text": text,
        "sha256": text_hash(text).removeprefix("sha256:"),
        "source_url": "https://www.legislation.gov.au/C2099A00001/2026-01-01/text",
    }
    path = corpus / entry["path"]
    path.parent.mkdir()
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    provs = create_adapter("lexcore", SourceOptions(path=str(corpus))).provisions()
    (prov,) = [p for p in provs if p.jurisdiction == "AU"]
    assert prov.position == "ships"
    assert prov.source_licence == entry["attribution"]


# --------------------------------------------------------------------------- politeness


def test_at_most_one_api_request_a_second():
    timer = FakeTime()
    fetch = frl_fetch()
    starts = []
    http = client(fetch, timer, min_interval=0)
    http.fetch = lambda url, headers: (starts.append(timer.now), fetch(url, headers))[1]
    list(FrlAdapter(["C2004A00818"], client=http, clock=CLOCK).provisions())
    assert starts == [1000.0, 1001.0]


def test_website_crawl_delay():
    timer = FakeTime()
    fetch = FakeFetch({"https://": HttpResponse(200, b"ok")})
    source = adapter(fetch, timer)
    site = "https://www.legislation.gov.au/C2004A00818/latest/text"
    source.get(site, "text/html")
    source.get(site, "text/html")
    source.get(f"{API}/titles('C2004A00818')", "application/json")
    assert timer.sleeps == [10.0, 1.0]


def test_backs_off_on_429_and_503_using_retry_after():
    fetch = frl_fetch()
    documents = f"{API}/documents/find(titleId='C2004A00818',"
    fetch.routes[documents] = [
        HttpResponse(429, b"", {"Retry-After": "30"}),
        HttpResponse(503, b"", {"Retry-After": "45"}),
        HttpResponse(200, epub()),
    ]
    timer = FakeTime()
    assert len(list(adapter(fetch, timer).provisions())) == 8
    assert timer.sleeps == [1.0, 30.0, 45.0]


@pytest.mark.parametrize(
    "url",
    [
        "https://www.legislation.gov.au/assets/C2004A00818.epub",
        "https://www.legislation.gov.au/x/Assets/file.epub",
        "https://www.legislation.gov.au/%61ssets/file.epub",
        "https://api.prod.legislation.gov.au/assets/file.epub",
    ],
)
def test_assets_paths_are_refused(url):
    fetch = FakeFetch()
    with pytest.raises(SourceError, match="/assets/"):
        adapter(fetch).get(url, "*/*")
    assert fetch.calls == []


def test_redirect_to_assets_and_other_hosts_are_refused():
    moved = HttpResponse(200, b"x", {}, "https://www.legislation.gov.au/assets/file.epub")
    with pytest.raises(SourceError, match="/assets/"):
        adapter(FakeFetch({API: moved})).get(f"{API}/documents/find()", "*/*")
    fetch = FakeFetch()
    for url in ("https://example.test/", "http://www.legislation.gov.au/C2004A00818"):
        with pytest.raises(SourceError, match="not a Federal Register"):
            adapter(fetch).get(url, "*/*")
    assert fetch.calls == []


# -------------------------------------------------------------------- options and CLI


@pytest.mark.parametrize(
    "options, message",
    [
        ({}, "--select"),
        ({"select": ["Corporations Act 2001"]}, "must look like C2004A00818"),
        ({"select": ["C2004A00818')/x"]}, "must look like C2004A00818"),
        ({"select": ["C2004A00818"], "date": "01/01/2020"}, "YYYY-MM-DD"),
        ({"select": ["C2004A00818"], "date": "2020-02-30"}, "YYYY-MM-DD"),
        ({"select": ["C2004A00818"], "path": "ca.epub"}, "does not read saved files"),
    ],
)
def test_bad_options(options, message):
    with pytest.raises(SourceError, match=message):
        create_adapter("au-frl", SourceOptions(**options), client=client(FakeFetch()))


def test_cli_fetch_build_stats(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        registry, "HttpClient", lambda *args, **kwargs: client(frl_fetch(), FakeTime())
    )
    out, records = tmp_path / "au", tmp_path / "au-records"
    args = ["fetch", "--source", "au-frl", "--select", "C2004A00818", "-o", str(out)]
    assert main(args) == 0
    assert main(["build", str(out), "-o", str(records)]) == 0
    assert main(["validate", str(records)]) == 0
    assert "inside your firm only" not in capsys.readouterr().err
    assert main(["stats", str(records), "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["records"] > 0
    assert stats["by_position"] == {"ships": stats["records"]}
