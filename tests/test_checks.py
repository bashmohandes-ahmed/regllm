import dataclasses

import pytest

from regllm.checks import check_no_placeholders, run_checks
from regllm.generate import TemplateGenerator
from regllm.pipeline import BuildConfig
from tests.conftest import make_provision


def _records(provision):
    return TemplateGenerator().generate([provision])


def test_template_records_pass(provision):
    report = run_checks(_records(provision), [provision])
    assert report.total > 0
    assert not report.failed


def test_placeholder_rejected(provision):
    (r, *_) = _records(provision)
    bad = dataclasses.replace(r, reference="Scenario: [detailed scenario description]")
    report = run_checks([bad], [provision])
    assert report.failure_counts()["no_placeholders"] == 1


def test_unknown_citation_rejected(provision):
    (r, *_) = _records(provision)
    other = make_provision(provision_id="OTHER 1")
    report = run_checks([r], [other])
    assert "citations_known" in report.failure_counts()


def test_stale_provenance_rejected(provision):
    (r, *_) = _records(provision)
    changed = make_provision(text=provision.text + " A firm shall also notify the regulator.")
    report = run_checks([r], [changed])
    assert "provenance" in report.failure_counts()


def test_ungrounded_answer_rejected(provision):
    (r, *_) = _records(provision)
    bad = dataclasses.replace(
        r, reference="Quarterly capital buffers depend on volatility forecasts and leverage."
    )
    report = run_checks([bad], [provision])
    assert "grounded" in report.failure_counts()


def test_without_provisions_only_structural_checks(provision):
    report = run_checks(_records(provision), [])
    assert not report.failed


def test_short_prompt_rejected(provision):
    (r, *_) = _records(provision)
    messages = [*r.messages[:-1], {"role": "user", "content": "Hi there"}]
    bad = dataclasses.replace(r, messages=messages)
    report = run_checks([bad], [provision])
    assert report.failure_counts()["min_length"] == 1
    _, fails = report.failed[0]
    assert any(f.check == "min_length" and "prompt is too short" in f.detail for f in fails)


def test_trailing_three_full_stops_rejected(provision):
    (r, *_) = _records(provision)
    bad = dataclasses.replace(r, reference="The firm shall notify the regulator...")
    assert check_no_placeholders(bad, [provision]) is not None


def test_trailing_unicode_ellipsis_rejected(provision):
    (r, *_) = _records(provision)
    bad = dataclasses.replace(r, reference="The firm shall notify the regulator…")
    assert check_no_placeholders(bad, [provision]) is not None


def test_mid_sentence_unicode_ellipsis_allowed(provision):
    (r, *_) = _records(provision)
    ok = dataclasses.replace(r, reference="The firm shall … notify the regulator.")
    assert check_no_placeholders(ok, [provision]) is None


def test_short_reference_rejected(provision):
    (r, *_) = _records(provision)
    bad = dataclasses.replace(r, reference="Yes indeed")
    report = run_checks([bad], [provision])
    assert report.failure_counts()["min_length"] == 1
    _, fails = report.failed[0]
    assert any(
        f.check == "min_length" and "reference answer is too short" in f.detail for f in fails
    )


def test_grounding_threshold_differs_for_llm_and_template(provision):
    (r, *_) = _records(provision)
    half_grounded = "covered firm retention quarterly capital volatility"
    template_rec = dataclasses.replace(r, reference=half_grounded, generator="template")
    template_report = run_checks([template_rec], [provision])
    assert template_report.failure_counts()["grounded"] == 1
    _, fails = template_report.failed[0]
    assert any(f.check == "grounded" and "need 60%" in f.detail for f in fails)

    llm_rec = dataclasses.replace(r, reference=half_grounded, generator="llm:test")
    llm_report = run_checks([llm_rec], [provision])
    assert not llm_report.failed


def test_llm_grounding_failure_names_30_percent_threshold(provision):
    (r, *_) = _records(provision)
    bad = dataclasses.replace(
        r,
        reference="Quarterly capital buffers depend on volatility forecasts and leverage.",
        generator="llm:test",
    )
    report = run_checks([bad], [provision])
    assert report.failure_counts()["grounded"] == 1
    _, fails = report.failed[0]
    assert any(f.check == "grounded" and "need 30%" in f.detail for f in fails)


#: Passes the llm bar (30%) but not the template bar (60%), as above.
HALF_GROUNDED = "covered firm retention quarterly capital volatility"
UNGROUNDED = "Approved because volatility exceeded quarterly capital targets."


def _record(provision, **changes):
    return dataclasses.replace(_records(provision)[0], **changes)


@pytest.mark.parametrize("generator", ["human", "human:reviewer"])
@pytest.mark.parametrize("answer", [HALF_GROUNDED, UNGROUNDED])
def test_human_answer_has_no_grounding_minimum_by_default(provision, generator, answer):
    record = _record(provision, reference=answer, generator=generator)
    report = run_checks([record], [provision])
    assert not report.failed
    assert report.grounding_thresholds == {"template": 0.6, "llm": 0.3, "human": 0.0}


def test_grounding_threshold_override_applies_to_one_kind(provision):
    records = [
        _record(provision, reference=UNGROUNDED, generator="human:analyst"),
        _record(provision, reference=HALF_GROUNDED, generator="llm:test"),
    ]
    report = run_checks(records, [provision], grounding_thresholds={"human": 0.5})
    assert [r.generator for r, _ in report.failed] == ["human:analyst"]
    assert "need 50%" in report.failed[0][1][0].detail
    assert report.grounding_thresholds == {"template": 0.6, "llm": 0.3, "human": 0.5}


def test_report_has_no_thresholds_when_grounding_not_run(provision):
    checks = {"no_placeholders": check_no_placeholders}
    report = run_checks(_records(provision), [provision], checks)
    assert report.grounding_thresholds == {}


@pytest.mark.parametrize(
    "overrides",
    [
        {"human": -0.1},
        {"llm": 1.1},
        {"llm": float("nan")},
        {"template": True},
        {"template": "0.5"},
        {"robot": 0.5},
    ],
)
def test_bad_grounding_threshold_rejected(overrides):
    with pytest.raises(ValueError, match="grounding threshold"):
        BuildConfig(grounding_thresholds=overrides)
