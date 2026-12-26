import pytest

from regllm.text import find_definitions, negate_obligation, obligation_sentences, split_sentences


def test_split_sentences_keeps_abbreviations():
    text = "A U.S. broker shall file. It must keep, e.g. ledgers.\n\n(b) Each firm shall act."
    assert split_sentences(text) == [
        "A U.S. broker shall file.",
        "It must keep, e.g. ledgers.",
        "(b) Each firm shall act.",
    ]


@pytest.mark.parametrize(
    "sentences",
    [
        ["The rule was added by Pub. L. 111-203 and the Commission shall act."],
        ["See 73 Fed. Reg. 1234 for details.", "The firm must report."],
        ["A dealer must comply with 15 U.S.C. Section 78o."],
        ["Each broker must follow 17 C.F.R. Part 240 when it files."],
        ["A bank must report under 12 U.S.C. 1829b.", "The Secretary may grant exemptions."],
        ["Under Ch. II the firm must report."],
        ["The firm shall comply with Sch. A of the rule."],
        ["See Regs. A and B."],
        ["See Appendix L.", "The firm must report."],
        ["The guide is available as an ePub.", "Download it here."],
        ["The rules apply to each.", "The firm must report."],
    ],
)
def test_split_sentences_legal_abbreviations(sentences):
    assert split_sentences(" ".join(sentences)) == sentences


def test_split_sentences_keeps_abbreviations_only_at_word_start():
    text = (
        "The rule covers all parts. The firm must report it. "
        "See the charts. The regulator will review them. "
        "The Gov. office is closed. The firm must report it."
    )
    assert split_sentences(text) == [
        "The rule covers all parts.",
        "The firm must report it.",
        "See the charts.",
        "The regulator will review them.",
        "The Gov. office is closed.",
        "The firm must report it.",
    ]
    assert split_sentences("See Arts. 5 and 6. The firm must report it.") == [
        "See Arts. 5 and 6.",
        "The firm must report it.",
    ]
    assert split_sentences("Keep records, e.g. ledgers. The firm must report it.") == [
        "Keep records, e.g. ledgers.",
        "The firm must report it.",
    ]


@pytest.mark.parametrize(
    "sentences",
    [
        [
            "A broker has the meaning given in \u201csection 3(a)(4).\u201d",
            "A broker shall keep records.",
        ],
        ["Each firm must file a report (see section 5.)", "The report shall be signed."],
        ["The form asks \u201cIs the firm a dealer?\u201d", "The firm must answer it."],
        ['The label reads "Not insured."', '"Label" means a printed notice.'],
        ["The notice says \u2018Do not trade!\u2019", "(b) Each firm shall display it."],
        ["The rule applies [see Appendix A.]", "The firm must report."],
        ["The firm must state (\u201cNo advice is given.\u201d)", "It must keep a copy."],
        ["A regra define \u00abcliente.\u00bb", "A empresa deve manter registos."],
    ],
)
def test_split_sentences_after_closing_quote_or_bracket(sentences):
    assert split_sentences(" ".join(sentences)) == sentences


@pytest.mark.parametrize(
    "sentence",
    [
        "A firm that relies on \u201csection 5.\u201d and the firm that audits it must report.",
        "Each firm (see section 5.) must file a report.",
        "Securities issued by Acme (Acme Inc.) Limited must be registered.",
        "A \u201cU.S.\u201d Treasury security must be reported.",
    ],
)
def test_split_sentences_keeps_sentence_going_after_closing_quote_or_bracket(sentence):
    assert split_sentences(sentence) == [sentence]


def test_obligation_sentences_after_closing_bracket():
    text = "Each firm must file a report (see section 5.) The report shall be signed."
    assert obligation_sentences(text) == [
        "Each firm must file a report (see section 5.)",
        "The report shall be signed.",
    ]


def test_obligation_sentences():
    text = "This part applies to brokers. A broker shall file a report. Records are kept."
    assert obligation_sentences(text) == ["A broker shall file a report."]


def test_find_definitions_formats():
    text = (
        "(b)(1) Access device means a card. (e) Consumer means a natural person. "
        'The term "dealer" means any person who buys. "Broker" shall mean an agent.'
    )
    terms = [d.term for d in find_definitions(text)]
    assert terms == ["Access device", "Consumer", "dealer", "Broker"]


@pytest.mark.parametrize(
    "sentence",
    [
        "This means that a broker must keep records for five years.",
        "Nothing in this section means a dealer may skip the filing.",
    ],
)
def test_find_definitions_skips_pronoun_and_determiner_openers(sentence):
    assert find_definitions(sentence) == []


def test_find_definitions_keeps_unquoted_terms():
    text = (
        "(b)(1) Access device means a card, code, or other means of access. "
        "Business day means any day on which the offices are open. "
        "IT system means the hardware and software a firm uses."
    )
    terms = [d.term for d in find_definitions(text)]
    assert terms == ["Access device", "Business day", "IT system"]


def test_find_definitions_typographic_quotes():
    text = (
        "(a)(1) \u201cAccess device\u201d means a card. "
        "(1) \u2018investment firm\u2019 means a firm defined in the Directive."
    )
    terms = [d.term for d in find_definitions(text)]
    assert terms == ["Access device", "investment firm"]


def test_negate_obligation():
    assert negate_obligation("A firm shall file.") == "A firm shall not file."
    assert negate_obligation("A firm shall not file.") == "A firm shall file."
    assert negate_obligation("A firm must report.") == "A firm need not report."
    assert negate_obligation("It shall be unlawful to lie.") == "It shall not be unlawful to lie."
    assert negate_obligation("No person shall lie.") is None
    assert negate_obligation("Records are kept.") is None


@pytest.mark.parametrize(
    "subject, verb, rest",
    [
        # 22 CFR 3.4(a)
        (
            "An employee",
            "is",
            "from requesting or otherwise encouraging the tender of a gift or decoration "
            "from a foreign government.",
        ),
        # 43 CFR 20.512
        (
            "Employees",
            "are",
            "from striking against the Government of the United States (5 U.S.C. 7311).",
        ),
    ],
)
def test_negate_prohibition_preserves_from(subject, verb, rest):
    sentence = f"{subject} {verb} prohibited {rest}"
    assert negate_obligation(sentence) == f"{subject} {verb} not prohibited {rest}"


def test_negate_prohibition_without_from_and_in_uppercase():
    assert negate_obligation("Trading is prohibited.") == "Trading is not prohibited."
    assert negate_obligation("TRADING IS PROHIBITED.") == "TRADING IS NOT PROHIBITED."
    assert negate_obligation("SALES ARE PROHIBITED.") == "SALES ARE NOT PROHIBITED."


def test_negate_obligation_preserves_case():
    assert (
        negate_obligation("(2) Shall retain each record for five years.")
        == "(2) Shall not retain each record for five years."
    )
    assert (
        negate_obligation("Each dealer MUST retain each record.")
        == "Each dealer NEED NOT retain each record."
    )
    assert (
        negate_obligation("Each dealer must retain each record.")
        == "Each dealer need not retain each record."
    )
    assert negate_obligation("Must not destroy records.") == "Must destroy records."
    assert negate_obligation("(2) No person shall lie.") is None
