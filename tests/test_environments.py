import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from regllm.environments import (
    METRIC_NAMES,
    RecordIndex,
    load_split,
    record_from_json,
    record_info,
    record_to_row,
    response_text,
    score_metrics,
)
from regllm.graders import grade
from regllm.pipeline import build
from regllm.schema import Record
from regllm.sources import LocalTextAdapter

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "corpus"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("built")
    build([LocalTextAdapter(EXAMPLES)], out_dir=out)
    return out


def _rec(task="compliance_check", reference="No. 17 CFR 240.10b-5 makes it unlawful."):
    return Record(
        id="r1",
        task=task,
        messages=[
            {"role": "system", "content": "Answer with citations."},
            {"role": "user", "content": "Is it allowed?"},
        ],
        reference=reference,
        citations=["17 CFR 240.10b-5"],
        provenance={"17 CFR 240.10b-5": "sha256:" + "a" * 64},
        split="eval",
    )


def test_load_split_keeps_only_requested_split(built):
    train, evals, every = (load_split(built, s) for s in ("train", "eval", "all"))
    assert train and evals
    assert {r.split for r in train} == {"train"}
    assert {r.split for r in evals} == {"eval"}
    assert len(train) + len(evals) == len(every)
    assert load_split(built / "records.jsonl", "train") == train


def test_load_split_rejects_bad_split_and_missing_file(built, tmp_path):
    with pytest.raises(ValueError):
        load_split(built, "test")
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "nope.jsonl")


def test_row_preserves_citations_and_round_trips_record():
    record = _rec()
    row = record_to_row(record)
    assert row["prompt"] == record.messages
    assert row["question"] == "Is it allowed?"
    assert row["answer"] == record.reference
    assert row["info"]["citations"] == record.citations
    assert row["info"]["split"] == "eval"
    assert record_from_json(row["info"]["record"]) == record
    json.dumps(row)  # plain JSON all the way down


def test_info_has_the_same_keys_for_every_record(built):
    keys = {tuple(sorted(record_info(r))) for r in load_split(built, "all")}
    assert len(keys) == 1


@pytest.mark.parametrize(
    "completion",
    [
        "Yes.",
        [{"role": "assistant", "content": "Yes."}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "Yes."}],
        {"role": "assistant", "content": [{"type": "text", "text": "Yes."}]},
        {"role": "assistant", "content": {"type": "text", "text": "Yes."}},
        SimpleNamespace(message=SimpleNamespace(content="Yes.")),
        [SimpleNamespace(role="assistant", content="Yes.")],
    ],
)
def test_response_text_handles_trainer_shapes(completion):
    assert response_text(completion) == "Yes."


def test_response_text_of_a_single_part_without_text_is_empty():
    image = {"type": "image_url", "image_url": "x"}
    assert response_text({"role": "assistant", "content": image}) == ""


def test_response_text_of_nothing_is_empty():
    assert response_text(None) == ""
    assert response_text([]) == ""


@pytest.mark.parametrize(
    "answer",
    ["No. 17 CFR 240.10b-5 makes it unlawful.", "Yes. 17 CFR 240.10b-5.", "no idea", ""],
)
def test_score_metrics_is_grade(answer):
    record = _rec()
    g = grade(record, answer)
    m = score_metrics(record, answer)
    assert tuple(m) == METRIC_NAMES
    assert (m["score"], m["citation"], m["grounding"], m["verdict"]) == (
        g.score,
        g.citation,
        g.grounding,
        g.verdict,
    )


def test_score_metrics_reports_zero_verdict_when_not_applicable():
    record = _rec(task="qa", reference="17 CFR 240.10b-5 prohibits fraud.")
    assert grade(record, "x").verdict is None
    assert score_metrics(record, "x")["verdict"] == 0.0


def test_record_index_resolves_info_then_id_then_prompt():
    record = _rec()
    index = RecordIndex([record])
    info = record_info(record)
    assert index.resolve(info=info) == record
    assert index.resolve(info=json.dumps(info)) == record
    assert index.resolve(info={"record_id": "r1"}) == record
    assert index.resolve(prompt=record.messages) == record
    assert index.resolve(prompt="Is it allowed?") == record
    with pytest.raises(KeyError):
        index.resolve(info={}, prompt="something else")


def test_record_index_resolves_a_single_user_message_prompt():
    record = _rec()
    index = RecordIndex([record])
    user_message = {"role": "user", "content": record.prompt}

    single_message = index.resolve(prompt=user_message)
    message_list = index.resolve(prompt=[user_message])

    assert single_message == message_list == record


def test_record_index_does_not_resolve_a_single_system_message_prompt():
    record = _rec()
    index = RecordIndex([record])

    with pytest.raises(KeyError):
        index.resolve(prompt={"role": "system", "content": record.prompt})
