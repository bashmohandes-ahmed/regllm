import pytest

from regllm.graders import WEIGHTS, _citation_list, citation_score, grade, verdict_score
from regllm.schema import Record


def _rec(task, reference, citations=("17 CFR 240.10b-5",)):
    return Record(
        id="t",
        task=task,
        messages=[{"role": "user", "content": "q"}],
        reference=reference,
        citations=list(citations),
        provenance={c: "sha256:" + "0" * 64 for c in citations},
    )


def test_weights_sum_to_one():
    assert abs(sum(WEIGHTS.values()) - 1) < 1e-9


def test_perfect_compliance_answer_scores_one():
    r = _rec(
        "compliance_check", "Yes. 17 CFR 240.10b-5 states: it is unlawful to employ any device"
    )
    g = grade(r, "Yes. 17 CFR 240.10b-5 states: it is unlawful to employ any device")
    assert g.verdict == 1.0 and g.citation == 1.0 and g.score == 1.0


def test_wrong_verdict_loses_verdict_share():
    r = _rec("compliance_check", "No. 17 CFR 240.10b-5 states: it is unlawful to employ any device")
    g = grade(r, "Yes. 17 CFR 240.10b-5 states: it is unlawful to employ any device")
    assert g.verdict == 0.0
    assert g.score <= WEIGHTS["citation"] + WEIGHTS["grounding"]


@pytest.mark.parametrize("opening", ["Yes.", "Perhaps."])
def test_verdict_gate_scores_a_wrong_or_missing_verdict_zero(opening):
    r = _rec("compliance_check", "No. 17 CFR 240.10b-5 states: it is unlawful to employ any device")
    answer = opening + " 17 CFR 240.10b-5 states: it is unlawful to employ any device"
    plain, gated = grade(r, answer), grade(r, answer, verdict_gate=True)
    assert plain.score == 0.6 and gated.score == 0.0
    assert (gated.citation, gated.grounding, gated.verdict) == (1.0, 1.0, 0.0)


def test_verdict_gate_leaves_right_verdicts_and_other_tasks_alone():
    text = "17 CFR 240.10b-5 states: it is unlawful to employ any device"
    check = _rec("compliance_check", "No. " + text)
    for r, answer in ((check, check.reference), (check, "No."), (_rec("qa", text), "Yes. " + text)):
        assert grade(r, answer, verdict_gate=True) == grade(r, answer)


def test_qa_without_citation_scores_below_with_citation():
    r = _rec("qa", "17 CFR 240.10b-5 requires: no manipulative or deceptive device")
    with_c = grade(r, "17 CFR 240.10b-5: no manipulative or deceptive device")
    without = grade(r, "No manipulative or deceptive device is allowed")
    assert with_c.verdict is None
    assert with_c.score > without.score
    assert without.citation == 0.0


def test_empty_answer_scores_zero():
    assert grade(_rec("qa", "17 CFR 240.10b-5 requires disclosure"), "").score == 0.0


@pytest.mark.parametrize(
    ("reference", "answer", "expected"),
    [
        ("Yes. The rule applies.", "**Yes** the rule applies.", 1.0),
        ("Yes. The rule applies.", "  yes, the rule applies.", 1.0),
        ("No. The rule does not apply.", "Nope", 0.0),
        ("No. The rule does not apply.", "Not really", 0.0),
        ("No. The rule does not apply.", "Noted.", 0.0),
        ("Yes. The rule applies.", "17 CFR 240.10b-5 states the rule.", 0.0),
    ],
)
def test_verdict_score_parsing(reference, answer, expected):
    r = _rec("compliance_check", reference)
    assert verdict_score(r, answer) == expected


@pytest.mark.parametrize(
    ("task", "reference"),
    [
        ("qa", "Yes. The rule applies."),
        ("compliance_check", "The rule applies."),
    ],
)
def test_verdict_score_not_applicable(task, reference):
    r = _rec(task, reference)
    assert verdict_score(r, "Yes. The rule applies.") is None


@pytest.mark.parametrize(
    ("citations", "answer", "expected"),
    [
        (("17 CFR 240.10b-5", "17 CFR 240.12b-2"), "17 CFR 240.10b-5", 0.5),
        (("17 CFR 240.10b-5",), "17  CFR\n240.10b-5", 1.0),
        (("17 CFR 240.10b-5",), "17 cfr 240.10B-5", 1.0),
        ((), "17 CFR 240.10b-5", 0.0),
    ],
)
def test_citation_score_edge_cases(citations, answer, expected):
    r = _rec("qa", "The rule applies.", citations=citations)
    assert citation_score(r, answer) == expected


@pytest.mark.parametrize(
    ("citations", "expected"),
    [
        ('"Art 5"', ["Art 5"]),
        ('""', []),
        ('"   "', []),
        ("Art 5", ["Art 5"]),
        ('["Art 5", "Art 6"]', ["Art 5", "Art 6"]),
    ],
)
def test_citation_list_accepts_encoded_and_plain_strings(citations, expected):
    assert _citation_list(citations) == expected


def test_citation_score_accepts_json_encoded_single_citation():
    record = _rec("qa", "Art 5 requires disclosure.")
    record.citations = '"Art 5"'
    assert citation_score(record, "See Art 5 for details.") == 1.0


def test_citation_score_does_not_match_longer_provision():
    r = _rec("qa", "The rule applies.", citations=("12 CFR 1005.2",))
    assert citation_score(r, "See 12 CFR 1005.20 for details.") == 0.0


@pytest.mark.parametrize(
    ("citation", "answer", "expected"),
    [
        ("12 CFR 1005.2", "See 12 CFR 1005.20 for details.", 0.0),
        ("12 CFR 1005.2", "See 12 CFR 1005.2.", 1.0),
        (
            "Regulation (EU) 2022/2554, Article 6(1)",
            "Under Regulation (EU) 2022/2554, Article 6(1), firms need a framework.",
            1.0,
        ),
        ("金融商品取引法第二十四条", "金融商品取引法第二十四条によれば、提出が必要です。", 1.0),
        ("17 CFR 240.10b", "See 17 CFR 240.10b-5.", 1.0),
    ],
)
def test_citation_boundaries(citation, answer, expected):
    record = _rec("qa", f"{citation} requires disclosure.", citations=(citation,))
    assert citation_score(record, answer) == expected


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("Escalate.", 1.0),
        ("ESCALATE: The evidence is incomplete.", 1.0),
        (" **escalate** now", 1.0),
        ("escalated.", 0.0),
        ("approve", 0.0),
        ("Perhaps escalate", 0.0),
        ("", 0.0),
    ],
)
def test_explicit_verdict_score(answer, expected):
    record = _rec("compliance_check", "Yes. The evidence is incomplete.")
    record.metadata = {
        "labels": ["approve", "reject", "escalate", "modify"],
        "expected_label": "escalate",
    }
    assert verdict_score(record, answer) == expected
    if expected == 0:
        assert grade(record, answer, verdict_gate=True).score == 0
    else:
        assert grade(record, answer, verdict_gate=True) == grade(record, answer)


@pytest.mark.parametrize("expected,answer", [("approve", "approved."), ("approved", "approve.")])
def test_prefix_labels_are_not_equivalent(expected, answer):
    record = _rec("compliance_check", "Approved. 17 CFR 240.10b-5")
    record.metadata = {"labels": ["approve", "approved"], "expected_label": expected}
    assert verdict_score(record, answer) == 0.0
    assert grade(record, answer, verdict_gate=True).score == 0.0


def test_explicit_label_wrong_with_supporting_evidence():
    rest = "17 CFR 240.10b-5 states: the evidence is incomplete."
    record = _rec("compliance_check", "Escalate. " + rest)
    record.metadata = {"labels": ["approve", "escalate"], "expected_label": "escalate"}
    assert grade(record, record.reference).score == 1.0
    plain = grade(record, "Approve. " + rest)
    gated = grade(record, "Approve. " + rest, verdict_gate=True)
    assert plain.score > 0 and gated.score == 0
    assert (gated.citation, gated.grounding, gated.verdict) == (plain.citation, plain.grounding, 0)
    record.task = "qa"
    assert verdict_score(record, "Escalate.") is None


UK_UAE = {"FCA COBS 4.2.1": "UK", "FCA COBS 4.5.2": "UK", "ADGM COBS 3.2.1": "AE"}


def _cross(jurisdictions=UK_UAE):
    r = _rec("qa", "Firms must communicate fairly and clearly.", citations=tuple(UK_UAE))
    r.metadata = {"citation_jurisdictions": jurisdictions}
    return r


def test_citing_only_the_uk_side_scores_lower_than_citing_uk_and_uae():
    r = _cross()
    one_side = grade(r, f"{r.reference} FCA COBS 4.2.1, FCA COBS 4.5.2")
    both = grade(r, f"{r.reference} FCA COBS 4.2.1, FCA COBS 4.5.2, ADGM COBS 3.2.1")
    assert (one_side.citation, both.citation) == (0.0, 1.0)
    assert one_side.grounding == both.grounding == 1.0
    assert (one_side.score, both.score) == (0.5, 1.0)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("FCA COBS 4.2.1 and FCA COBS 4.5.2", 0.0),  # not 2/3
        ("ADGM COBS 3.2.1", 0.0),
        ("FCA COBS 4.2.1 and ADGM COBS 3.2.1", 0.5),  # not 2/3, nor the mean 0.75
        ("FCA COBS 4.2.1, FCA COBS 4.5.2 and ADGM COBS 3.2.1", 1.0),
        ("", 0.0),
    ],
)
def test_cross_jurisdiction_citation_score_is_the_minimum(answer, expected):
    assert citation_score(_cross(), answer) == expected


@pytest.mark.parametrize("jurisdictions", [None, {}, dict.fromkeys(UK_UAE, "UK")])
def test_citation_score_without_a_second_jurisdiction_is_unchanged(jurisdictions):
    r = _cross(jurisdictions)
    assert citation_score(r, "FCA COBS 4.2.1 and FCA COBS 4.5.2") == 2 / 3
    r.metadata = {}
    assert citation_score(r, "FCA COBS 4.2.1 and FCA COBS 4.5.2") == 2 / 3
