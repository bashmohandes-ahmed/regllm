"""India, Brazil, Japan, UAE and Saudi Arabia source adapters, all offline.

Fixtures from sources that ship text (e-Gov, the Banco Central do Brasil) are
trimmed real responses. Everything for user-files and fetch-for-user sources
(India Code, SEBI, RBI, IFSCA, VARA, the UAE and Saudi regulators) and the
Planalto page is made-up test wording, not regulator material.
"""

import json
from urllib.parse import unquote

import pytest

import regllm.sources.http as http
from regllm.cli import main
from regllm.errors import SourceError
from regllm.sources import SOURCES, SourceOptions, create_adapter
from regllm.sources._split import strip_annotations
from regllm.sources.brazil import act_name, parse_bcb_act
from regllm.sources.http import DEFAULT_USER_AGENT, HttpResponse
from tests.fakes import FakeFetch, FakeTime, client, fixed_clock

CLOCK = fixed_clock(2026, 12, 20, 12, 0)


def write(directory, name, text, encoding="utf-8"):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(text.encode(encoding))
    return path


def adapter(name, fetch=None, timer=None, **options):
    return create_adapter(
        name, SourceOptions(**options), client=client(fetch or FakeFetch(), timer), clock=CLOCK
    )


# ------------------------------------------------------------------- e-Gov


def egov_fixture(fixtures_dir):
    return (fixtures_dir / "egov_323AC0000000025.json").read_bytes()


def test_egov_parses_articles(fixtures_dir):
    fetch = FakeFetch(
        {"https://laws.e-gov.go.jp/api/2/law_data/": HttpResponse(200, egov_fixture(fixtures_dir))}
    )
    provs = list(adapter("jp-egov", fetch, act="FIEA").provisions())
    ids = [p.provision_id for p in provs]
    # 第十四条 is deleted (削除); the supplementary provisions (附則) are left out.
    assert ids == [
        "金融商品取引法第一条",
        "金融商品取引法第二条",
        "金融商品取引法第三条",
        "金融商品取引法第二十四条",
    ]
    first, second, _, art24 = provs
    assert first.title == "目的" and first.text.startswith("この法律は、企業内容等の開示")
    assert second.text.splitlines()[1] == "一　国債証券"
    assert art24.title == "有価証券報告書の提出"
    lines = art24.text.splitlines()
    assert [ln[:2] for ln in lines] == ["有価", "一　", "二　", "２　", "一　", "二　"]  # 項 and 号
    assert {p.language for p in provs} == {"ja"} and {p.translation for p in provs} == {False}
    assert first.position == "ships" and first.retrieved_at == "2026-12-20"
    assert first.source_licence == (
        "出典：e-Gov法令検索（デジタル庁）、公共データ利用規約（第1.0版）、regllmが加工"
    )
    assert first.source_url == "https://laws.e-gov.go.jp/law/323AC0000000025"
    ((url, headers),) = fetch.calls
    assert url.endswith("/law_data/323AC0000000025?law_full_text_format=json")
    assert headers["User-Agent"] == DEFAULT_USER_AGENT


def test_egov_title_lookup_and_article_filter(fixtures_dir):
    laws = {
        "laws": [
            {
                "law_info": {"law_id": "323AC0000000025"},
                "revision_info": {"law_title": "金融商品取引法"},
            },
            {
                "law_info": {"law_id": "999AC0000000001"},
                "revision_info": {"law_title": "金融商品取引法施行令"},
            },
        ]
    }
    fetch = FakeFetch(
        {
            "https://laws.e-gov.go.jp/api/2/laws?": HttpResponse(200, json.dumps(laws).encode()),
            "https://laws.e-gov.go.jp/api/2/law_data/323AC0000000025": HttpResponse(
                200, egov_fixture(fixtures_dir)
            ),
        }
    )
    timer = FakeTime()
    provs = list(
        adapter("jp-egov", fetch, timer, act="金融商品取引法", articles=["24"]).provisions()
    )
    assert [p.provision_id for p in provs] == ["金融商品取引法第二十四条"]
    assert unquote(fetch.calls[0][0]).endswith("laws?law_title=金融商品取引法")
    assert timer.sleeps and min(timer.sleeps) >= 1.0 - 1e-9  # at most one request a second
    with pytest.raises(SourceError, match="no article"):
        list(
            adapter(
                "jp-egov", path=str(fixtures_dir / "egov_323AC0000000025.json"), articles=["999"]
            ).provisions()
        )


def test_egov_ambiguous_title_and_offline_path(fixtures_dir):
    fetch = FakeFetch({"https://laws.e-gov.go.jp/api/2/laws?": HttpResponse(200, b'{"laws": []}')})
    with pytest.raises(SourceError, match="give the law id"):
        list(adapter("jp-egov", fetch, act="存在しない法").provisions())
    offline = adapter("jp-egov", path=str(fixtures_dir / "egov_323AC0000000025.json"), offline=True)
    provs = list(offline.provisions())
    assert len(provs) == 4 and provs[0].retrieved_at is None


# ---------------------------------------------------------------------- BCB


def test_bcb_parses_normativo(fixtures_dir):
    body = (fixtures_dir / "bcb_resolucao_bcb_1.json").read_bytes()
    fetch = FakeFetch(
        {
            "https://www.bcb.gov.br/api/conteudo/app/normativos/exibenormativo": HttpResponse(
                200, body
            )
        }
    )
    provs = list(adapter("br-bcb", fetch, act="Resolução BCB 1").provisions())
    name = "Resolução BCB nº 1, de 12 de agosto de 2020"
    assert [p.provision_id for p in provs] == [
        f"{name}, art. 1º",
        f"{name}, art. 2º",
        f"{name}, art. 3º",
        f"{name}, art. 3º-A",
        f"{name}, Anexo, art. 1º",  # the annexed Regulamento restarts its numbering
        f"{name}, Anexo, art. 2º",
    ]
    art3 = provs[2].text
    # Struck-out (superseded) wording and "(Redação dada ...)" notes are dropped.
    assert "que ofereçam as contas de que trata o § 1º" not in art3
    assert "Redação dada" not in art3 and "Incluído" not in art3
    assert "\nI - das demais instituições financeiras" in art3
    assert "\nIII -\n" not in art3 + "\n"
    p = provs[0]
    assert p.jurisdiction == "BR" and p.position == "ships" and p.language == "pt"
    assert p.source_licence.startswith("Fonte: Banco Central do Brasil, https://www.bcb.gov.br/")
    assert p.source_licence.endswith("Texto não substitui o publicado no DOU.")
    url = unquote(fetch.calls[0][0])
    assert url.endswith("exibenormativo?p1=Resolução BCB&p2=1")


def test_bcb_act_parsing_and_revoked(fixtures_dir, tmp_path):
    assert parse_bcb_act("Resolução CMN nº 4.893") == ("Resolução CMN", "4893")
    assert parse_bcb_act("Instrução Normativa BCB 10") == ("Instrução Normativa BCB", "10")
    with pytest.raises(SourceError, match="type and number"):
        parse_bcb_act("Pix")
    data = json.loads((fixtures_dir / "bcb_resolucao_bcb_1.json").read_text(encoding="utf-8"))
    data["conteudo"][0]["Revogado"] = True
    write(tmp_path, "r.json", json.dumps(data, ensure_ascii=False))
    with pytest.raises(SourceError, match="revoked"):
        list(adapter("br-bcb", path=str(tmp_path / "r.json")).provisions())


def test_act_name_case():
    assert act_name("LEI Nº 9.610, DE 19 DE FEVEREIRO DE 1998.") == (
        "Lei nº 9.610, de 19 de fevereiro de 1998"
    )
    assert act_name("LEI COMPLEMENTAR Nº 105") == "Lei Complementar nº 105"
    assert act_name("RESOLUÇÃO CMN N° 4.893") == "Resolução CMN nº 4.893"
    assert act_name("DECRETO-LEI Nº 2.848") == "Decreto-Lei nº 2.848"


# ----------------------------------------------------------------- Planalto


def test_planalto_latin1_page(fixtures_dir):
    page = (fixtures_dir / "planalto_synthetic_l99999.htm").read_bytes()
    fetch = FakeFetch(
        {
            "https://www.planalto.gov.br/": HttpResponse(
                200, page, {"Content-Type": "text/html; charset=iso-8859-1"}
            )
        }
    )
    url = "https://www.planalto.gov.br/ccivil_03/leis/l99999.htm"
    provs = list(adapter("br-planalto", fetch, url=[url]).provisions())
    name = "Lei nº 99.999, de 1º de julho de 2030"
    assert [p.provision_id for p in provs] == [
        f"{name}, art. 1º",
        f"{name}, art. 2º",
        f"{name}, art. 10",
        f"{name}, art. 10-A",
    ]  # art. 3º is revoked
    art2 = provs[1].text
    assert art2.splitlines() == [
        "A instituição de exemplo deve manter registros de todas as operações por cinco anos.",
        "§ 1º O prazo conta-se da data da operação.",
        "§ 2º É vedada a destruição do registro antes do prazo.",
        "I - registros em papel;",
        "III - registros eletrônicos.",
    ]
    assert "Brasília" not in provs[-1].text and "DOU" not in provs[-1].text
    assert "Das Penalidades" not in provs[1].text + provs[2].text
    assert provs[0].source_licence == (
        f"Fonte: Planalto – Presidência da República, {url}. "
        "Texto não substitui o publicado no DOU."
    )


def test_planalto_refuses_other_hosts_and_reads_saved_copy(fixtures_dir):
    with pytest.raises(SourceError, match="planalto.gov.br"):
        adapter("br-planalto", url=["https://www.lexml.gov.br/busca/SRU?query=x"])
    saved = adapter(
        "br-planalto", path=str(fixtures_dir / "planalto_synthetic_l99999.htm"), offline=True
    )
    assert len(list(saved.provisions())) == 4


def test_cvm_user_files_and_pdf(tmp_path):
    write(
        tmp_path / "cvm",
        "res.txt",
        "RESOLUÇÃO CVM Nº 999, DE 1º DE JULHO DE 2030\n"
        "Art. 1º Esta Resolução de teste dispõe sobre registros inventados.\n"
        "Art. 2º O participante deve manter os registros por cinco anos.\n"
        "Parágrafo único. O prazo é contado da operação.\n"
        "Fulano de Tal\n"
        "Presidente da Comissão de Valores Mobiliários\n",
    )
    provs = list(adapter("br-cvm", path=str(tmp_path / "cvm")).provisions())
    assert provs[1].provision_id == "Resolução CVM nº 999, de 1º de julho de 2030, art. 2º"
    assert provs[1].text.endswith("Parágrafo único. O prazo é contado da operação.")
    assert provs[0].position == "ships" and provs[0].source_licence.startswith("Fonte: CVM, ")
    (tmp_path / "doc.pdf").write_bytes(b"%PDF-1.7")
    with pytest.raises(SourceError, match="pdftotext"):
        list(adapter("br-cvm", path=str(tmp_path / "doc.pdf")).provisions())


# --------------------------------------------------------------- India Code


def _india_item(num, order, text, act="The Example Act, 2030"):
    def meta(value):
        return [{"value": value}]

    return {
        "_embedded": {
            "indexableObject": {
                "handle": f"123456789/{order}",
                "metadata": {
                    "dc.identifier.collection": meta("SECTION"),
                    "dc.identifier.act_name": meta(act),
                    "dc.identifier.section_number": meta(num),
                    "dc.identifier.order_number": meta(str(order)),
                    "dc.title": meta(f"Example heading {num}."),
                    "dc.identifier.section_page_note": meta(text),
                },
            }
        }
    }


def _india_page(objects, page, pages):
    return json.dumps(
        {
            "_embedded": {
                "searchResult": {
                    "_embedded": {"objects": objects},
                    "page": {"number": page, "totalPages": pages},
                }
            }
        }
    ).encode()


def test_india_code_fetches_sections_in_order():
    page0 = _india_page(
        [
            _india_item(
                "2", 2, "<b><sup>1</sup>[2. Example.--</b>A firm shall keep made-up records.]"
            ),
            _india_item("1", 1, "This test Act may be called the Example Act."),
        ],
        0,
        2,
    )
    page1 = _india_page([_india_item("3", 3, "")], 1, 2)  # empty sections are skipped
    fetch = FakeFetch(
        {
            "https://indiacode.gov.in/server/api/discover/search/objects": [
                HttpResponse(200, page0),
                HttpResponse(200, page1),
            ]
        }
    )
    timer = FakeTime()
    a = adapter("india-code", fetch, timer, act="The Example Act, 2030")
    provs = list(a.provisions())
    assert [p.provision_id for p in provs] == [
        "The Example Act, 2030, section 1",
        "The Example Act, 2030, section 2",
    ]
    assert provs[1].text == "[2. Example.--A firm shall keep made-up records.]"  # no footnote "1"
    assert provs[0].position == "fetch-for-user" and provs[0].language == "en"
    assert provs[0].source_url == "https://indiacode.gov.in/handle/123456789/1"
    assert provs[0].source_licence.startswith("IndiaCode Portal, Legislative Department")
    assert a.redistribution_warning
    first = unquote(fetch.calls[0][0])
    assert (
        'query=dc.identifier.act_name:"The Example Act, 2030" AND dc.identifier.collection:SECTION'
        in first
    )
    assert first.endswith("page=0") and unquote(fetch.calls[1][0]).endswith("page=1")
    assert min(timer.sleeps) >= 2.0 - 1e-9


def test_india_code_act_id_and_errors(tmp_path):
    a = adapter("india-code", act="AC_CEN_0_0_00000_203001_1")
    assert "dc.identifier.act_id:" in unquote(a.url(0))
    with pytest.raises(SourceError, match="--act"):
        adapter("india-code")
    with pytest.raises(SourceError, match="--offline"):
        adapter("india-code", act="X", offline=True)
    write(
        tmp_path,
        "saved.json",
        _india_page([_india_item("1", 1, "A saved test section.")], 0, 1).decode(),
    )
    assert len(list(adapter("india-code", path=str(tmp_path), offline=True).provisions())) == 1


# ------------------------------------------------- user-files-only sources

SEBI_TEXT = """\
Securities and Exchange Board of India (Example Test) Regulations, 2030
1. Short title
2. (1) In these test regulations, a test entity is any made-up firm.
3. Every test entity shall keep records of each made-up transaction.
"""
RBI_TEXT = """\
Master Direction - Example Test Direction
1. This test direction applies to every example lender in this fixture.
2. An example lender shall keep records for the period set out in this test.
"""
IFSCA_TEXT = """\
International Financial Services Centres Authority (Example Test) Regulations, 2030
1. These test regulations apply to every made-up unit in this fixture.
"""
AR_LAW = """\
قانون اتحادي رقم (٩٩) لسنة 2030 في شأن مثال للاختبار
تحميل
طباعة
الفصل الأول
المادة (1): التعاريف
في تطبيق أحكام هذا القانون الافتراضي، يقصد بالمنشأة كل شركة مرخصة.
المادة (2)
يجب على المنشأة أن تحتفظ بالسجلات لمدة خمس سنوات. [عدلت بموجب القانون رقم 1]
* ملاحظة: نص هذه المادة معدل.
المادة (٣) مكرر
لا يجوز للمنشأة إتلاف السجلات.
"""
EN_LAW = """\
Federal Decree-Law No. (99) of 2030 on a Made-up Test Topic
Legislation Details
Download
Article (1)
Definitions
In this test Law, an Entity means any made-up licensed firm.
Article (2)
An Entity shall keep records for five years. (as amended by Federal Decree-Law No. 1 of 2031)
Amended by Federal Decree-Law No. 1 of 2031.
"""
KSA_AR = """\
نظام المثال الافتراضي
المادة الأولى:
يقصد بالألفاظ الآتية المعاني المبينة أمامها في هذا النظام الافتراضي.
المادة الثانية:
يجب على المرخص له الاحتفاظ بالسجلات.
المادة الحادية عشرة: ملغاة
"""
DFSA_TEXT = """\
GEN 2.2.1 An Authorised Firm must keep the made-up records described in this test.
GEN 2.2.2 The guidance in this test fixture is illustrative only.
"""
JA_FSA = """\
金融庁テスト用告示
（目的）
第一条　この告示は、試験のための架空の事項を定める。
第二条　事業者は、架空の記録を保存しなければならない。
２　前項の記録は、五年間保存する。
"""
JLT_TEXT = """\
Example Test Act
Article 1 (Purpose) This made-up Act sets out test provisions.
Article 2 A business operator must keep made-up records.
"""

FILE_SOURCES = {
    "sebi": SEBI_TEXT,
    "rbi": RBI_TEXT,
    "ifsca": IFSCA_TEXT,
    "jp-fsa": JA_FSA,
    "jp-jlt": JLT_TEXT,
    "uae-federal": AR_LAW,
    "cbuae": EN_LAW,
    "dfsa": DFSA_TEXT,
    "difc": JLT_TEXT,
    "adgm": DFSA_TEXT,
    "ksa-boe": KSA_AR,
    "sama": KSA_AR,
    "br-cvm": "Art. 1º O participante de teste deve manter registros inventados.",
}


@pytest.mark.parametrize("name", sorted(FILE_SOURCES))
def test_file_sources_never_fetch(tmp_path, name, monkeypatch):
    write(tmp_path, "doc.txt", FILE_SOURCES[name])
    fetch = FakeFetch()

    def no_default_fetch(*args, **kwargs):
        raise AssertionError("default network fetcher called")

    monkeypatch.setattr(http, "urllib_fetch", no_default_fetch)
    a = create_adapter(name, SourceOptions(path=str(tmp_path)), client=client(fetch))
    provs = list(a.provisions())
    assert provs and fetch.calls == []
    assert not hasattr(a, "client")
    assert {p.position for p in provs} == {SOURCES[name].position}
    assert all(p.text_ref == "doc.txt" and p.source_licence for p in provs)
    if SOURCES[name].position != "ships":
        assert a.redistribution_warning


def test_india_file_sources_cite_instruments(tmp_path):
    write(tmp_path / "s", "a.txt", SEBI_TEXT)
    sebi = list(adapter("sebi", path=str(tmp_path / "s")).provisions())
    assert [p.provision_id for p in sebi] == [
        "Securities and Exchange Board of India (Example Test) Regulations, 2030, regulation 2",
        "Securities and Exchange Board of India (Example Test) Regulations, 2030, regulation 3",
    ]
    write(tmp_path / "r", "a.txt", RBI_TEXT)
    rbi = list(
        adapter("rbi", path=str(tmp_path / "r"), url=["https://www.rbi.org.in/x"]).provisions()
    )
    assert rbi[0].provision_id == "Master Direction - Example Test Direction, paragraph 1"
    assert rbi[0].source_licence == (
        "Source: Reserve Bank of India, https://www.rbi.org.in/x. Reproduced without modification."
    )


def test_uae_federal_user_files_and_law_text_ships(tmp_path):
    write(tmp_path / "ar", "law.txt", AR_LAW)
    plain = list(adapter("uae-federal", path=str(tmp_path / "ar")).provisions())
    assert [p.provision_id for p in plain] == [
        "قانون اتحادي رقم (٩٩) لسنة 2030، المادة (1)",
        "قانون اتحادي رقم (٩٩) لسنة 2030، المادة (2)",
        "قانون اتحادي رقم (٩٩) لسنة 2030، المادة (3 مكرر)",
    ]
    assert plain[0].title == "التعاريف"
    assert {p.position for p in plain} == {"user-files"}
    assert {(p.language, p.translation) for p in plain} == {("ar", False)}
    assert "[عدلت" in plain[1].text  # kept as read when not shipping

    ships = list(
        adapter("uae-federal", path=str(tmp_path / "ar"), law_text_ships=True).provisions()
    )
    assert {p.position for p in ships} == {"ships"}
    assert ships[1].text == "يجب على المنشأة أن تحتفظ بالسجلات لمدة خمس سنوات."
    assert all("تحميل" not in p.text and "ملاحظة" not in p.text for p in ships)

    write(tmp_path / "en", "law.txt", EN_LAW)
    en = list(adapter("uae-federal", path=str(tmp_path / "en"), law_text_ships=True).provisions())
    assert [p.provision_id for p in en] == [
        "Federal Decree-Law No. (99) of 2030, Article 1",
        "Federal Decree-Law No. (99) of 2030, Article 2",
    ]
    assert en[0].title == "Definitions"
    assert en[1].text == "An Entity shall keep records for five years."
    assert {(p.language, p.translation) for p in en} == {("en", True)}
    assert en[0].source_licence == (
        "Federal Decree-Law No. (99) of 2030, unofficial English translation via "
        "uaelegislation.gov.ae; the Arabic text prevails."
    )


@pytest.mark.parametrize(
    "sentence",
    [
        "Added value tax returns shall be filed monthly by every firm.",
        "Amended returns shall be filed within thirty days.",
        "Replaced certificates shall be retained for inspection.",
        "Inserted clauses shall remain part of the policy.",
        "Substituted assets shall meet the same requirements.",
    ],
)
def test_strip_annotations_preserves_law_sentences(sentence):
    assert strip_annotations(sentence) == sentence


@pytest.mark.parametrize("verb", ["Amended", "Replaced", "Added", "Inserted", "Substituted"])
def test_strip_annotations_removes_amendment_notes(verb):
    text = f"  {verb.upper()} by Test Law No. 5 of 2020\nA firm shall keep records."
    assert strip_annotations(text) == "A firm shall keep records."


def test_cli_fetch_law_text_ships_keeps_provisions_beginning_added(tmp_path, capsys):
    first = "Added value tax returns shall be filed monthly by every firm."
    second = "A licensed firm shall keep records for five years."
    source = write(
        tmp_path / "src",
        "law.txt",
        f"Article 1\n{first}\nAmended by Test Law No. 5 of 2020\nArticle 2\n{second}\n",
    )
    out = tmp_path / "out"
    assert (
        main(
            [
                "fetch",
                "--offline",
                "--source",
                "uae-federal",
                "--law-text-ships",
                "--path",
                str(source),
                "-o",
                str(out),
            ]
        )
        == 0
    )
    assert "provisions: 2" in capsys.readouterr().out
    rows = [
        json.loads(line)
        for line in (out / "uae-federal.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["provision_id"] for row in rows] == ["law, Article 1", "law, Article 2"]
    assert [row["text"] for row in rows] == [first, second]
    assert {row["position"] for row in rows} == {"ships"}


def test_law_text_ships_only_where_allowed(tmp_path):
    write(tmp_path, "a.txt", DFSA_TEXT)
    with pytest.raises(SourceError, match="uae-federal and ksa-boe"):
        adapter("dfsa", path=str(tmp_path), law_text_ships=True)
    write(tmp_path / "n", "a.txt", "A test page with no articles at all, only prose here.")
    with pytest.raises(SourceError, match="articles"):
        list(adapter("ksa-boe", path=str(tmp_path / "n"), law_text_ships=True).provisions())


def test_ksa_boe_arabic_ordinal_articles(tmp_path):
    write(tmp_path, "law.txt", KSA_AR)
    provs = list(adapter("ksa-boe", path=str(tmp_path), law_text_ships=True).provisions())
    assert [p.provision_id for p in provs] == [
        "نظام المثال الافتراضي، المادة (1)",
        "نظام المثال الافتراضي، المادة (2)",
    ]  # المادة الحادية عشرة is repealed (ملغاة)
    assert provs[0].source_licence.startswith("نظام المثال الافتراضي; Bureau of Experts")


def test_dfsa_rule_references_and_language_flag(tmp_path):
    write(tmp_path, "gen.txt", DFSA_TEXT)
    provs = list(adapter("dfsa", path=str(tmp_path)).provisions())
    assert [p.provision_id for p in provs] == [
        "DFSA Rulebook, GEN 2.2.1",
        "DFSA Rulebook, GEN 2.2.2",
    ]
    assert {(p.language, p.translation) for p in provs} == {("en", False)}
    assert provs[0].source_licence.startswith("© Dubai Financial Services Authority.")
    with pytest.raises(SourceError, match="ISO 639-1"):
        adapter("dfsa", path=str(tmp_path), language="english")
    forced = list(adapter("dfsa", path=str(tmp_path), language="AR").provisions())
    assert {(p.language, p.translation) for p in forced} == {("ar", True)}


def test_japan_file_sources(tmp_path):
    write(tmp_path / "fsa", "a.txt", JA_FSA)
    fsa = list(adapter("jp-fsa", path=str(tmp_path / "fsa")).provisions())
    assert [p.provision_id for p in fsa] == ["金融庁テスト用告示第一条", "金融庁テスト用告示第二条"]
    assert fsa[0].title == "目的" and fsa[1].text.endswith("２　前項の記録は、五年間保存する。")
    assert (
        fsa[0].source_licence == "出典：金融庁ウェブサイト（https://www.fsa.go.jp/）を加工して作成"
    )
    assert {(p.language, p.translation, p.position) for p in fsa} == {("ja", False, "ships")}
    write(tmp_path / "jlt", "a.txt", JLT_TEXT)
    jlt = list(adapter("jp-jlt", path=str(tmp_path / "jlt")).provisions())
    assert [p.provision_id for p in jlt] == [
        "Example Test Act, Article 1",
        "Example Test Act, Article 2",
    ]
    assert jlt[0].title == "Example Test Act, Article 1 (unofficial translation)"
    assert {(p.language, p.translation) for p in jlt} == {("en", True)}
    assert "Unofficial translation" in jlt[0].source_licence


def test_pdf_only_directory_is_refused(tmp_path):
    (tmp_path / "rules.pdf").write_bytes(b"%PDF-1.7")
    with pytest.raises(SourceError, match="pdftotext"):
        list(adapter("sama", path=str(tmp_path)).provisions())


# ------------------------------------------------------ fetched HTML pages


def test_vara_page(fixtures_dir):
    page = (fixtures_dir / "vara_synthetic_page.html").read_bytes()
    fetch = FakeFetch(
        {
            "https://rulebooks.vara.ae/": HttpResponse(
                200, page, {"Content-Type": "text/html; charset=UTF-8"}
            )
        }
    )
    url = "https://rulebooks.vara.ae/rulebook/a-example-structure"
    timer = FakeTime()
    a = adapter("vara", fetch, timer, url=[url, url])
    provs = list(a.provisions())
    assert [p.provision_id for p in provs[:2]] == [
        "VARA Example Rulebook, Rule I.A.1",
        "VARA Example Rulebook, Rule I.A.2",
    ]
    assert provs[1].text.splitlines() == [
        "An example firm shall tell the regulator about—",
        "a. each change of owner; and",
        "b. each new director.",
    ]
    assert provs[0].title == "A. Example Structure"
    assert provs[0].position == "fetch-for-user" and provs[0].retrieved_at == "2026-12-20"
    assert (provs[0].language, provs[0].translation) == ("en", True)
    assert provs[0].source_licence.startswith("Source: Dubai Virtual Assets Regulatory Authority")
    assert "Copyright notice" not in " ".join(p.text for p in provs)
    assert fetch.calls[0][1]["User-Agent"] == DEFAULT_USER_AGENT
    assert min(timer.sleeps) >= 3.0 - 1e-9
    assert a.redistribution_warning


@pytest.mark.parametrize(
    "name, url, match",
    [
        ("vara", "https://www.vara.ae/en/x", "fetches only from rulebooks.vara.ae"),
        ("vara", "https://rulebooks.vara.ae/search/node?keys=x", "robots.txt"),
        ("uae-cma", "https://www.uaecma.gov.ae/cp/page", "robots.txt"),
        ("ksa-cma", "https://example.com/x", "fetches only from cma.gov.sa"),
    ],
)
def test_fetched_pages_respect_hosts_and_robots(name, url, match):
    with pytest.raises(SourceError, match=match):
        adapter(name, url=[url])


def test_ksa_cma_refuses_pdf_and_reads_arabic_html():
    pdf = HttpResponse(200, b"%PDF-1.7 ...", {"Content-Type": "application/pdf"})
    fetch = FakeFetch({"https://cma.gov.sa/": pdf})
    with pytest.raises(SourceError, match="pdftotext"):
        list(adapter("ksa-cma", fetch, url=["https://cma.gov.sa/en/x.pdf"]).provisions())
    html = (
        "<html lang='ar'><body><nav>القائمة</nav><h1>لائحة الاختبار الافتراضية</h1>"
        "<p>المادة الأولى: تعريفات</p><p>يقصد بالمؤسسة كل منشأة افتراضية مرخصة.</p>"
        "<p>المادة الثانية</p><p>يجب على المؤسسة الاحتفاظ بالسجلات.</p></body></html>"
    )
    fetch = FakeFetch(
        {
            "https://cma.gov.sa/": HttpResponse(
                200, html.encode(), {"Content-Type": "text/html; charset=utf-8"}
            )
        }
    )
    provs = list(adapter("ksa-cma", fetch, url=["https://cma.gov.sa/ar/test"]).provisions())
    assert [p.provision_id for p in provs] == [
        "لائحة الاختبار الافتراضية، المادة (1)",
        "لائحة الاختبار الافتراضية، المادة (2)",
    ]
    assert provs[0].title == "تعريفات"
    assert {(p.language, p.translation, p.position) for p in provs} == {
        ("ar", False, "fetch-for-user")
    }
    assert provs[0].source_licence.startswith("© The Capital Market Authority.")


def test_uae_cma_reads_saved_page_offline(tmp_path):
    write(
        tmp_path,
        "decision.html",
        "<html><body><p>Decision No. (99/R.M) of 2030 on a test topic</p>"
        "<p>Article (1)</p><p>A test licensee shall keep made-up records.</p></body></html>",
    )
    provs = list(adapter("uae-cma", path=str(tmp_path), offline=True).provisions())
    assert provs[0].provision_id == "Decision No. (99/R.M) of 2030, Article 1"
    assert provs[0].position == "fetch-for-user" and provs[0].translation is True


# ------------------------------------------------------------------- CLI


def test_cli_lists_new_sources(capsys):
    with pytest.raises(SystemExit):
        main(["fetch", "--help"])
    out = capsys.readouterr().out
    for name in (
        "india-code",
        "br-bcb",
        "jp-egov",
        "uae-federal",
        "vara",
        "ksa-cma",
        "--law-text-ships",
    ):
        assert name in out


def test_cli_build_uae_federal_ships(tmp_path, capsys):
    write(tmp_path / "src", "law.txt", EN_LAW)
    args = [
        "build",
        "--source",
        "uae-federal",
        "--path",
        str(tmp_path / "src"),
        "-o",
        str(tmp_path / "out"),
    ]
    assert main([*args, "--law-text-ships"]) == 0
    assert "for use inside your firm only" not in capsys.readouterr().err
    rows = [json.loads(x) for x in (tmp_path / "out" / "provisions.jsonl").read_text().splitlines()]
    assert {(r["language"], r["translation"], r["position"]) for r in rows} == {
        ("en", True, "ships")
    }
    assert main(args) == 0
    assert "for use inside your firm only" in capsys.readouterr().err
    assert main([*args, "--language", "xx1"]) == 1
    assert "ISO 639-1" in capsys.readouterr().err
