import json
from datetime import date

import pytest

from regllm.errors import SchemaError
from regllm.schema import (
    Provision,
    Record,
    make_record_id,
    read_provisions,
    read_records,
    text_hash,
    write_jsonl,
)
from tests.conftest import make_provision


def make_record(provision: Provision, **overrides) -> Record:
    data = dict(
        id="qa-1",
        task="qa",
        messages=[
            {"role": "system", "content": "Be accurate."},
            {"role": "user", "content": "What does it require?"},
        ],
        reference="It requires a record of each transaction.",
        citations=[provision.citation],
        provenance={provision.citation: provision.content_hash},
    )
    data.update(overrides)
    return Record(**data)


def test_provision_round_trip(tmp_path, provision):
    path = tmp_path / "p.jsonl"
    assert write_jsonl(path, [provision]) == 1
    assert read_provisions(path) == [provision]


def test_read_provisions_rejects_duplicate_id(tmp_path, provision):
    path = tmp_path / "dup.jsonl"
    other = make_provision(provision_id="1 TEST 1.2")
    changed = make_provision(text="A covered firm must keep records for five years.")
    write_jsonl(path, [other, provision, changed])

    with pytest.raises(SchemaError) as exc:
        read_provisions(path)
    assert str(exc.value) == (
        f"{path}: provision 3: duplicate provision_id {provision.provision_id!r} "
        "(first seen at provision 2)"
    )


def test_record_round_trip(tmp_path, provision):
    record = make_record(provision, difficulty=2, metadata={"jurisdiction": "US"})
    path = tmp_path / "r.jsonl"
    write_jsonl(path, [record])
    loaded = read_records(path)
    assert loaded == [record]
    assert loaded[0].prompt == "What does it require?"


def test_hash_ignores_whitespace_layout():
    assert text_hash("a  shall\nb") == text_hash("a shall b")
    assert text_hash("a shall b").startswith("sha256:")
    assert text_hash("a shall b") != text_hash("a shall not b")


def test_record_requires_citation(provision):
    with pytest.raises(SchemaError, match="cite at least one"):
        make_record(provision, citations=[], provenance={}).validate()


def test_record_requires_provenance_for_each_citation(provision):
    with pytest.raises(SchemaError, match="provenance"):
        make_record(provision, provenance={}).validate()


@pytest.mark.parametrize(
    "field,value",
    [
        ("task", "essay"),
        ("split", "dev"),
        ("generator", "gpt"),
        ("generator", "llm:"),
        ("generator", "llm:   "),
        ("generator", "llm:\t"),
        ("generator", "human:"),
        ("generator", "human: "),
        ("generator", "humanoid"),
        ("generator", "Human"),
        ("generator", "template:x"),
        ("difficulty", 9),
        ("difficulty", True),
        ("difficulty", False),
        ("schema_version", True),
        ("schema_version", 1.0),
        ("schema_version", "1"),
        ("schema_version", 2),
        ("reference", "  "),
        ("citations", "17 CFR 240.10b-5"),
        ("messages", [{"role": "assistant", "content": "hi"}]),
    ],
)
def test_record_rejects_bad_fields(provision, field, value):
    with pytest.raises(SchemaError):
        make_record(provision, **{field: value}).validate()


@pytest.mark.parametrize("value", [True, 1.0, "1", None, 2])
def test_record_rejects_invalid_schema_version_from_dict(provision, value):
    data = make_record(provision).to_dict() | {"schema_version": value}
    with pytest.raises(SchemaError) as excinfo:
        Record.from_dict(data)
    assert f"schema_version must be the integer 1, got {value!r}" in str(excinfo.value)


def test_record_accepts_integer_schema_version_from_dict(provision):
    data = make_record(provision).to_dict() | {"schema_version": 1}
    assert Record.from_dict(data).schema_version == 1


@pytest.mark.parametrize("content", [123, None])
def test_record_rejects_non_string_content(provision, content):
    with pytest.raises(SchemaError, match="message content must be a string"):
        make_record(provision, messages=[{"role": "user", "content": content}]).validate()


def test_record_rejects_non_string_role(provision):
    with pytest.raises(SchemaError, match="message role must be a string"):
        make_record(provision, messages=[{"role": ["user"], "content": "Hi"}]).validate()


def test_record_rejects_string_citation_even_when_it_matches_provenance(provision):
    with pytest.raises(SchemaError, match="citations must be a list of provision ids"):
        make_record(provision, citations="X", provenance={"X": provision.content_hash}).validate()


def test_llm_generator_name_accepted(provision):
    make_record(provision, generator="llm:some-model").validate()


@pytest.mark.parametrize("generator", ["human", "human:reviewer"])
def test_human_generator_accepted(provision, generator):
    make_record(provision, generator=generator).validate()


def test_provision_needs_text_or_ref():
    with pytest.raises(SchemaError, match="text or text_ref"):
        make_provision(text=None).validate()
    make_provision(text=None, text_ref="body.txt").validate()


@pytest.mark.parametrize(
    "field,value",
    [
        ("text", 123),
        ("text", False),
        ("text", ["paragraph"]),
        ("text_ref", 5),
        ("text_ref", []),
        ("text_ref", ["body.txt"]),
        ("retrieved_at", [1]),
    ],
)
def test_provision_rejects_non_string_optional_fields(field, value):
    with pytest.raises(SchemaError, match=rf"{field} must be a string or null"):
        make_provision(**{field: value}).validate()


@pytest.mark.parametrize(
    ("field", "value", "shown"),
    [
        ("provision_id", 1.1, "the number 1.1"),
        ("title", 2024, "the number 2024"),
        ("regulator", False, "the true/false value False"),
        ("title", date(2024, 1, 31), "the date 2024-01-31"),
    ],
)
def test_unquoted_provision_field_error_says_to_quote_it(field, value, shown):
    with pytest.raises(SchemaError, match=f"{field!r} must be text, got {shown}; .* in quotes"):
        make_provision(**{field: value}).validate()


@pytest.mark.parametrize("value", ["", "  ", None])
def test_empty_provision_field_error_is_unchanged(value):
    with pytest.raises(SchemaError, match="'title' must be a non-empty string"):
        make_provision(title=value).validate()


def test_provision_rejects_bad_jurisdiction():
    with pytest.raises(SchemaError, match="jurisdiction"):
        make_provision(jurisdiction="us").validate()


@pytest.mark.parametrize(
    ("field", "value"),
    [("jurisdiction", "US\n"), ("language", "en\n")],
)
def test_provision_rejects_trailing_newline_codes(field, value):
    with pytest.raises(SchemaError, match=field):
        make_provision(**{field: value}).validate()


def test_provision_accepts_plain_jurisdiction_and_language():
    make_provision(jurisdiction="US", language="en").validate()


def test_unknown_fields_rejected(provision):
    data = provision.to_dict() | {"extra": 1}
    with pytest.raises(SchemaError, match="unknown field"):
        Provision.from_dict(data)


def test_invalid_jsonl_reports_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": 1}\nnot json\n')
    with pytest.raises(SchemaError):
        read_records(path)
    path.write_text(json.dumps({"x": 1}) + "\n")
    with pytest.raises(SchemaError, match="record 1"):
        read_records(path)


def test_missing_fields_error_names_fields(provision):
    data = provision.to_dict()
    data.pop("title", None)
    data.pop("source_url", None)

    with pytest.raises(SchemaError) as excinfo:
        Provision.from_dict(data)

    message = str(excinfo.value)
    assert message.endswith("missing required field(s): title, source_url")
    assert "__init__" not in message


def test_missing_record_field_error_names_field(provision):
    data = make_record(provision).to_dict()
    data.pop("reference")

    with pytest.raises(SchemaError) as excinfo:
        Record.from_dict(data)

    message = str(excinfo.value)
    assert message.endswith("missing required field(s): reference")
    assert "__init__" not in message


def test_duplicate_record_id_rejected(tmp_path, provision):
    path = tmp_path / "dup.jsonl"
    record = make_record(provision).to_dict()
    path.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n")

    with pytest.raises(SchemaError, match="duplicate") as excinfo:
        read_records(path)

    message = str(excinfo.value)
    assert "record 2" in message
    assert "record 1" in message


def test_record_id_is_deterministic():
    a = make_record_id("qa", ["B", "A"], "prompt")
    assert a == make_record_id("qa", ["A", "B"], "prompt")
    assert a != make_record_id("qa", ["A"], "prompt")
    assert a.startswith("qa-")


@pytest.mark.parametrize("metadata", [None, [], "US", 1])
def test_record_rejects_non_object_metadata(provision, metadata):
    with pytest.raises(SchemaError, match="metadata must be a JSON object"):
        make_record(provision, metadata=metadata).validate()


def test_records_file_with_a_utf8_bom_reads_back_equal(tmp_path, provision):
    record = make_record(provision, difficulty=2, metadata={"jurisdiction": "US"})
    plain = tmp_path / "plain.jsonl"
    write_jsonl(plain, [record])
    bom = tmp_path / "bom.jsonl"
    bom.write_text(plain.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert bom.read_bytes().startswith(b"\xef\xbb\xbf")
    assert read_records(bom) == [record]


@pytest.mark.parametrize(
    "metadata",
    [
        {"labels": []},
        {"labels": "approve", "expected_label": "approve"},
        {"labels": ["approve", "approve"], "expected_label": "approve"},
        {"labels": ["Approve"], "expected_label": "Approve"},
        {"labels": [1], "expected_label": 1},
        {"labels": [[]], "expected_label": "approve"},
        {"labels": [" "], "expected_label": " "},
        {"labels": ["two words"], "expected_label": "two words"},
        {"labels": ["approve"], "expected_label": "reject"},
        {"labels": ["approve"]},
        {"expected_label": "approve"},
        {"labels": ["approve"], "expected_label": []},
    ],
)
def test_explicit_verdict_metadata_validation(provision, metadata):
    with pytest.raises(SchemaError, match="metadata.(labels|expected_label)"):
        make_record(provision, task="compliance_check", metadata=metadata).validate()


def test_explicit_labels_survive_record_round_trip(tmp_path, provision):
    record = make_record(
        provision,
        task="compliance_check",
        reference="Escalate. More evidence is needed.",
        metadata={
            "labels": ["approve", "reject", "escalate", "modify"],
            "expected_label": "escalate",
        },
    )
    path = tmp_path / "labels.jsonl"
    write_jsonl(path, [record])
    assert read_records(path) == [record]
    assert record.schema_version == 1


@pytest.mark.parametrize("reference", ["Yes. Wrong", "Approved.", "Reject.", "***"])
def test_explicit_verdict_reference_must_match(provision, reference):
    record = make_record(
        provision,
        task="compliance_check",
        reference=reference,
        metadata={"labels": ["approve", "escalate"], "expected_label": "approve"},
    )
    with pytest.raises(SchemaError, match="reference must open with metadata.expected_label"):
        record.validate()


@pytest.mark.parametrize("reference", ["Approve.", "APPROVE:", "  **approve**."])
def test_explicit_verdict_reference_normalisation(provision, reference):
    record = make_record(
        provision,
        task="compliance_check",
        reference=reference,
        metadata={"labels": ["approve", "escalate"], "expected_label": "approve"},
    )
    record.validate()
    from regllm.graders import verdict_score

    assert verdict_score(record, reference) == 1


def test_explicit_verdict_requires_compliance_check(provision):
    record = make_record(
        provision,
        reference="Approve.",
        metadata={"labels": ["approve", "escalate"], "expected_label": "approve"},
    )
    with pytest.raises(SchemaError, match="requires task compliance_check"):
        record.validate()


@pytest.mark.parametrize(
    "value",
    [
        "2024-01-01",
        "2024-01-01T10:00",
        "2024-01-01 10:00:05",
        "2024-01-01T10:00:05.123456Z",
        "2024-01-01T10:00:05+09:00",
    ],
)
def test_provision_accepts_extended_iso_timestamp(value):
    provision = make_provision(timestamp=value)
    provision.validate()
    loaded = Provision.from_dict(provision.to_dict())
    assert loaded.timestamp == value


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "2024-13-45",
        "20240101",
        "2024-W01-1",
        "2024-01-01Z",
        "2024-01-01T10",
        "last Tuesday",
        20240101,
    ],
)
def test_provision_rejects_invalid_timestamp(value):
    with pytest.raises(SchemaError, match="timestamp"):
        make_provision(timestamp=value).validate()


def test_provision_from_dict_still_rejects_unknown_fields(provision):
    data = provision.to_dict()
    data["decided_at"] = "2024-01-01"
    with pytest.raises(SchemaError, match="unknown field"):
        Provision.from_dict(data)


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        ["UK"],
        "UK",
        {"1 TEST 1.1": ""},
        {"1 TEST 1.1": " "},
        {"1 TEST 1.1": 1},
        {"1 TEST 1.1": None},
        {"1 TEST 1.1": "UK", "": "AE"},
        {"1 TEST 1.2": "UK"},
        {"1 TEST 1.1": "UK", "1 TEST 1.2": "AE"},
    ],
)
def test_citation_jurisdictions_validation(provision, value):
    make_record(provision, metadata={"citation_jurisdictions": {"1 TEST 1.1": "UK"}}).validate()
    with pytest.raises(SchemaError, match="metadata.citation_jurisdictions must"):
        make_record(provision, metadata={"citation_jurisdictions": value}).validate()
