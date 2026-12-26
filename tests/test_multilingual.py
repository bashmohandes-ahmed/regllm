"""Arabic, Portuguese and Japanese text: schema, round-trips, text helpers, templates.

Every non-English text here is made up for the tests; none of it is regulator
material.
"""

import unicodedata

import pytest

from regllm.errors import SchemaError
from regllm.generate.templates import TemplateGenerator
from regllm.graders import grade, grounding_score
from regllm.pipeline import build
from regllm.schema import Provision, read_provisions, text_hash, write_jsonl
from regllm.sources._util import ascii_digits, detect_language, html_to_text
from regllm.text import (
    find_definitions,
    negate_obligation,
    obligation_sentences,
    split_sentences,
    word_tokens,
)
from tests.conftest import make_provision

AR = (
    "يجب على الشركة أن تحتفظ بسجلات المعاملات لمدة خمس سنوات. "
    "ولا يجوز لها إتلاف السجلات قبل انتهاء المدة؟ نعم."
)
AR_VOWELLED = "مُعَدَّلٌ"
PT = (
    "A instituição deve manter registros de todas as operações. "
    "É vedada a destruição do registro antes do prazo. Ver arts. 2º e 3º."
)
JA = (
    "事業者は、取引の記録を五年間保存しなければならない。"
    "前項の記録（電子記録を含む。）は、消去してはならない。"
)


def provision(**kw):
    return make_provision(**kw)


# ----------------------------------------------------------------------- schema


def test_language_and_translation_fields_validate():
    p = provision(language="ar", translation=False)
    p.validate()
    assert provision().language is None and provision().translation is None
    for bad in ("AR", "ara", "a", "en-GB", 5):
        with pytest.raises(SchemaError, match="language"):
            provision(language=bad).validate()
    with pytest.raises(SchemaError, match="translation"):
        provision(translation="yes").validate()


@pytest.mark.parametrize(
    "lang, text, title",
    [("ar", AR, "التعاريف"), ("pt", PT, "Art. 2º"), ("ja", JA, "記録の保存")],
)
def test_text_round_trips_through_jsonl(tmp_path, lang, text, title):
    p = provision(
        provision_id=f"X {lang}", title=title, text=text, language=lang, translation=False
    )
    path = tmp_path / "p.jsonl"
    write_jsonl(path, [p])
    raw = path.read_text(encoding="utf-8")
    assert text in raw  # written as UTF-8, not \\u escapes
    (back,) = read_provisions(path)
    assert back == p
    assert back.content_hash == p.content_hash


def test_hash_ignores_unicode_normalisation_form():
    nfc = "Resolução nº 1: é vedado"
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd
    assert text_hash(nfc) == text_hash(nfd)
    assert text_hash(AR_VOWELLED) == text_hash(unicodedata.normalize("NFD", AR_VOWELLED))


def test_html_and_clean_produce_nfc():
    decomposed = unicodedata.normalize("NFD", "<p>Resolução nº 1</p>")
    out = html_to_text(decomposed)
    assert out == "Resolução nº 1" and unicodedata.is_normalized("NFC", out)


def test_detect_language_and_digits():
    assert detect_language(AR) == "ar"
    assert detect_language(JA) == "ja"
    assert detect_language(PT, "pt") == "pt"
    assert detect_language("A firm shall keep records.") == "en"
    assert ascii_digits("المادة ١٢ و ٢٤") == "المادة 12 و 24"


# ------------------------------------------------------------------- text tools


def test_split_sentences_in_three_scripts():
    assert split_sentences(AR) == [
        "يجب على الشركة أن تحتفظ بسجلات المعاملات لمدة خمس سنوات.",
        "ولا يجوز لها إتلاف السجلات قبل انتهاء المدة؟",
        "نعم.",
    ]
    assert split_sentences(PT) == [
        "A instituição deve manter registros de todas as operações.",
        "É vedada a destruição do registro antes do prazo.",
        "Ver arts. 2º e 3º.",
    ]
    assert split_sentences(JA) == [
        "事業者は、取引の記録を五年間保存しなければならない。",
        "前項の記録（電子記録を含む。）は、消去してはならない。",
    ]


def test_english_splitting_is_unchanged():
    text = "Under 17 U.S.C. 105 a firm shall act. It must not wait. See (a) here. 3 days."
    assert split_sentences(text) == [
        "Under 17 U.S.C. 105 a firm shall act.",
        "It must not wait.",
        "See (a) here. 3 days.",
    ]


def test_word_tokens_any_script():
    assert word_tokens("Rule 10b-5 applies") == ["rule", "10b", "5", "applies"]
    assert word_tokens(AR_VOWELLED + " الشركة") == [AR_VOWELLED, "الشركة"]
    assert word_tokens("é vedado") == ["é", "vedado"]
    assert word_tokens("金融法") == ["金", "融", "法"]


@pytest.mark.parametrize("lang, text", [("ar", AR), ("pt", PT), ("ja", JA)])
def test_english_patterns_skip_other_languages(lang, text):
    tricky = text + ' "Firm" means a test entity. A firm shall act.'
    assert find_definitions(tricky, lang) == []
    assert obligation_sentences(tricky, lang) == []
    # Without a language the English patterns still run (and find nothing in
    # the foreign text itself, without crashing).
    assert find_definitions(text) == []
    for sentence in split_sentences(text):
        assert negate_obligation(sentence) is None


@pytest.mark.parametrize("lang, text", [("ar", AR), ("pt", PT), ("ja", JA)])
def test_templates_quote_foreign_text_and_skip_english_only_ones(lang, text):
    a = provision(provision_id=f"{lang} 1", text=text, language=lang, translation=False)
    b = provision(provision_id=f"{lang} 2", text=text + " " + text, language=lang)
    records = TemplateGenerator().generate([a, b])
    tasks = {r.task for r in records}
    assert tasks == {"qa", "comparison"}  # no definition or compliance-check junk
    qa = next(r for r in records if r.task == "qa")
    assert split_sentences(text)[0] in qa.reference
    assert "provides as follows" in qa.reference


def test_build_records_language_and_translation(tmp_path):
    provs = [
        provision(provision_id="AE 1", text=AR, language="ar", translation=False),
        provision(provision_id="AE 2", text=AR + " " + AR, language="ar", translation=False),
        provision(
            provision_id="AE 3",
            text="A firm shall keep records for five years. A firm must not destroy them.",
            language="en",
            translation=True,
        ),
    ]

    class Static:
        name = "static"

        def provisions(self):
            return provs

    result = build([Static()], out_dir=tmp_path)
    by = {tuple(r.citations): r.metadata for r in result.records}
    assert by[("AE 1",)]["language"] == "ar" and by[("AE 1",)]["translation"] is False
    assert by[("AE 3",)]["language"] == "en" and by[("AE 3",)]["translation"] is True
    mixed = next(m for c, m in by.items() if c == ("AE 2", "AE 3"))
    assert mixed["language"] == ["ar", "en"] and mixed["translation"] is True
    assert (tmp_path / "records.jsonl").read_text(encoding="utf-8").count("يجب") > 0


def test_grading_japanese_answers():
    p = provision(provision_id="金融法第一条", text=JA, language="ja")
    (record,) = [r for r in TemplateGenerator().generate([p]) if r.task == "qa"]
    good = f"金融法第一条: {JA}"
    assert grounding_score(record, good) > 0.9
    assert grounding_score(record, "No idea.") < 0.2
    assert grade(record, good).citation == 1.0


def test_provision_from_dict_accepts_new_fields():
    data = provision(language="pt", translation=False).to_dict()
    assert Provision.from_dict(data).language == "pt"


def test_section_lower_and_upper_case_suffix():
    from regllm.sources._split import split_units

    _, units = split_units(
        "Section 12a Records\nX shall.\nSection 5 applies to records.\nSection 13\nY.\n"
    )
    assert len(units) == 2
    assert units[0].label == "s12a"
    assert units[0].heading == "Records"
    assert "Section 5 applies to records." in units[0].body

    _, units = split_units("Section 12A Something\nZ.\n")
    assert units[0].label == "s12A"


def test_split_units_headings():
    from regllm.sources._split import split_units

    kind, units = split_units(
        "المادة الاولى\nنص تجريبي أول.\nالمادة الحادية والعشرون\nنص تجريبي ثان.\n"
        "المادة ٣٠ مكرر\nنص تجريبي ثالث."
    )
    assert kind == "article"
    assert [u.label for u in units] == ["1", "21", "30 مكرر"]
    kind, units = split_units(
        "Article 1\nA test firm shall act.\nArticle 3 of this Law applies here.\n"
        "Section 2: Records\nA test firm shall keep records.\nRecords are kept here."
    )
    assert [(u.label, u.heading) for u in units] == [("1", ""), ("s2", "Records")]
    assert "Article 3 of this Law applies here." in units[0].body


def test_split_units_upper_case_headings():
    from regllm.sources._split import split_units

    kind, units = split_units(
        "ARTICLE 1 SCOPE\nA test firm shall act.\n"
        "ARTICLE (2)\nARTICLE 3 of this Law applies here.\n"
        "SECTION 5: RECORDS\nA test firm shall keep records, as set out in\narticle 1.\n"
        "Records are kept here."
    )
    assert kind == "article"
    assert [(u.label, u.heading) for u in units] == [("1", "SCOPE"), ("2", ""), ("s5", "RECORDS")]
    assert units[1].body == "ARTICLE 3 of this Law applies here."
    # A wrapped line that starts with a lower-case reference is not a heading.
    assert "article 1." in units[2].body
