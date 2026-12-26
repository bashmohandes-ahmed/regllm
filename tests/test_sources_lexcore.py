"""The lexcore source: lexcore's pinned corpus read from local files.

The fixture corpus under tests/fixtures/sources/lexcore/ has lexcore's layout
and hashing but synthetic text only.
"""

import doctest
import json
import shutil
import unicodedata

import pytest

import regllm.sources.http as http
from regllm.cli import main
from regllm.errors import SourceError
from regllm.schema import text_hash
from regllm.sources import LexcoreCorpusAdapter, SourceOptions, create_adapter
from regllm.sources.lexcore import language_for, lexcore_sha256, position_for, regulator_for_doc
from tests.conftest import FIXTURES, ROOT
from tests.fakes import FakeFetch, client

CORPUS = FIXTURES / "lexcore"


def test_schema_provision_hash_example():
    result = doctest.testfile(str(ROOT / "docs/schema.md"), module_relative=False, encoding="utf-8")
    assert result.attempted > 0
    assert result.failed == 0


def by_id(path=CORPUS):
    return {p.provision_id: p for p in LexcoreCorpusAdapter(path).provisions()}


def pins(path=CORPUS):
    out = {}
    for f in path.rglob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            out[row["id"]] = row["sha256"]
    return out


@pytest.fixture
def corpus(tmp_path):
    dest = tmp_path / "corpus"
    shutil.copytree(CORPUS, dest)
    return dest


def test_field_mapping():
    provs = by_id()
    p = provs["ecfr:17-CFR-230.999[a]"]
    assert p.jurisdiction == "US"
    assert p.regulator == "SEC"  # regllm.sources.ecfr.regulator_for(17, "230")
    assert p.instrument == "17 CFR 230.999"
    assert p.title == "Record keeping"
    assert p.text.startswith("Illustrative test text. A covered firm shall keep")
    assert p.source_url == "https://www.ecfr.gov/current/title-17/section-230.999"
    assert p.source_licence == "US Government work (synthetic test fixture); public domain."
    assert p.retrieved_at == "2026-12-01T00:00:00Z"
    assert p.language == "en" and p.translation is False
    # An empty heading falls back to the id.
    assert provs["ecfr:17-CFR-230.999[b]"].title == "ecfr:17-CFR-230.999[b]"
    eu = provs["eurlex:32099R0001[article-1]"]
    assert (eu.jurisdiction, eu.regulator, eu.instrument) == ("EU", "European Union", "32099R0001")


def test_empty_text_rows_skipped():
    assert "ecfr:17-CFR-230.999" not in by_id()  # heading-only row


def test_store_text_false_documents_skipped(corpus):
    # The manifest lists a store_text: false document whose file does not exist;
    # it is skipped without being opened.
    assert not (corpus / "legislation-au").exists()
    assert set(by_id(corpus)) == {
        "ecfr:17-CFR-230.999[a]",
        "ecfr:17-CFR-230.999[b]",
        "eurlex:32099R0001[article-1]",
        "hkel:zh-Hant/cap999/section/1",
    }
    # Rows marked store_text: false are skipped too.
    f = corpus / "eurlex" / "32099R0001.jsonl"
    row = json.loads(f.read_text(encoding="utf-8"))
    row["store_text"] = False
    f.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert "eurlex:32099R0001[article-1]" not in by_id(corpus)


def test_tampered_text_is_refused(corpus):
    f = corpus / "ecfr" / "17-CFR-230.999.jsonl"
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    rows[1]["text"] = rows[1]["text"].replace("five years", "one year")
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SourceError, match=r"ecfr:17-CFR-230\.999\[a\].*does not match"):
        by_id(corpus)


def test_non_nfc_text_is_refused(corpus):
    # lexcore's hash does not NFC-normalise, regllm's does: decomposed text whose
    # lexcore pin is correct still cannot be read without breaking provenance.
    f = corpus / "eurlex" / "32099R0001.jsonl"
    row = json.loads(f.read_text(encoding="utf-8"))
    row["text"] = unicodedata.normalize("NFD", "Illustrative test text for the café rule.")
    row["sha256"] = lexcore_sha256(row["text"])
    f.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(SourceError, match=r"eurlex:32099R0001\[article-1\].*NFC"):
        by_id(corpus)


def test_every_hash_is_the_lexcore_pin():
    expected = pins()
    provs = list(LexcoreCorpusAdapter(CORPUS).provisions())
    assert provs
    for p in provs:
        assert text_hash(p.text) == "sha256:" + expected[p.provision_id]
        assert p.content_hash == "sha256:" + expected[p.provision_id]


def test_position_mapping():
    provs = by_id()
    assert provs["ecfr:17-CFR-230.999[a]"].position == "ships"  # public-domain
    assert provs["eurlex:32099R0001[article-1]"].position == "ships"  # EUR-Lex-reuse
    assert provs["hkel:zh-Hant/cap999/section/1"].position == "user-files"  # DATA.GOV.HK-terms
    for licence in ("public-domain", "OGL-3.0", "EUR-Lex-reuse", "PDL-1.0", "CC-BY-4.0"):
        assert position_for(licence) == "ships"
    for licence in ("OGL-Canada-2.0", "DATA.GOV.HK-terms", None):
        assert position_for(licence) == "user-files"


def test_language_and_translation():
    hk = by_id()["hkel:zh-Hant/cap999/section/1"]
    assert hk.language == "zh"
    assert hk.translation is False
    assert (hk.jurisdiction, hk.regulator) == ("HK", "Legislative Council of Hong Kong")
    assert language_for("zh-Hant") == "zh"
    assert language_for("en") == "en"
    assert language_for("fr") == "fr"
    assert language_for(None) is None


def test_not_authoritative_is_a_translation(corpus):
    m = json.loads((corpus / "MANIFEST.json").read_text(encoding="utf-8"))
    m["docs"][2]["authoritative"] = False
    (corpus / "MANIFEST.json").write_text(json.dumps(m), encoding="utf-8")
    assert by_id(corpus)["hkel:zh-Hant/cap999/section/1"].translation is True


def test_regulators():
    assert regulator_for_doc("ecfr", "17 CFR 240.15c3-5") == "SEC"
    assert regulator_for_doc("uscode", "15 USC 77e") == "US Congress"
    assert regulator_for_doc("legislation-uk", "ukpga/2000/8/section/21") == "UK Parliament"
    assert regulator_for_doc("legislation-uk", "uksi/2017/692").startswith("UK Government")
    assert regulator_for_doc("egov", "323AC0000000025/article/29") == "National Diet of Japan"
    assert regulator_for_doc("justice-ca", "eng/acts/B-1.01/section/413") == (
        "Parliament of Canada"
    )
    assert regulator_for_doc("legislation-au", "C2004A00818/section/911A") == (
        "Parliament of Australia"
    )


def test_checkout_root_is_accepted(tmp_path):
    shutil.copytree(CORPUS, tmp_path / "corpus")
    assert set(by_id(tmp_path)) == set(by_id())


def test_bad_manifest_and_paths(tmp_path, corpus):
    with pytest.raises(SourceError, match="no lexcore MANIFEST.json"):
        by_id(tmp_path / "missing")
    m = json.loads((corpus / "MANIFEST.json").read_text(encoding="utf-8"))
    m["docs"][0]["path"] = "../outside.jsonl"
    (corpus / "MANIFEST.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(SourceError, match="points outside"):
        by_id(corpus)
    m["schema"] = "something-else/1"
    (corpus / "MANIFEST.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(SourceError, match="expected schema"):
        by_id(corpus)


def test_registered_and_never_fetches(monkeypatch):
    fetch = FakeFetch()

    def no_default_fetch(*args, **kwargs):
        raise AssertionError("default network fetcher called")

    monkeypatch.setattr(http, "urllib_fetch", no_default_fetch)
    adapter = create_adapter("lexcore", SourceOptions(path=str(CORPUS)), client=client(fetch))
    assert isinstance(adapter, LexcoreCorpusAdapter)
    assert len(list(adapter.provisions())) == 4
    assert fetch.calls == []
    with pytest.raises(SourceError, match="--path"):
        create_adapter("lexcore", SourceOptions())


def test_cli_fetch_and_build(tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["fetch", "--source", "lexcore", "--path", str(CORPUS), "-o", str(out)]) == 0
    rows = [json.loads(line) for line in (out / "lexcore.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    records = tmp_path / "records"
    assert main(["build", str(out), "-o", str(records)]) == 0
    assert main(["validate", str(records)]) == 0
    capsys.readouterr()
