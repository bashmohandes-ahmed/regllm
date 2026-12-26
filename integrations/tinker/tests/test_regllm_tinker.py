import json

import pytest
from regllm_tinker.cli import main as cli_main
from regllm_tinker.rubric import EXTRACTION_REGEX, datapoint, rubric_items
from regllm_tinker.sft import conversation

from regllm.environments import load_split


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_sft_conversation_ends_with_reference(records_dir):
    for record in load_split(records_dir, "all"):
        row = conversation(record)
        assert row["messages"][:-1] == record.messages
        assert row["messages"][-1] == {"role": "assistant", "content": record.reference}
        assert row["regllm"]["citations"] == record.citations


def test_rubric_items_follow_the_record(records_dir):
    for record in load_split(records_dir, "all"):
        items = rubric_items(record)
        assert all(
            set(i) == {"rubric_str", "extraction_regex", "grader_output_format_instruction"}
            for i in items
        )
        assert all(i["extraction_regex"] == EXTRACTION_REGEX for i in items)
        has_verdict = any("verdict" in i["rubric_str"] for i in items)
        assert has_verdict == (record.task == "compliance_check")
        assert all(c in items[-2]["rubric_str"] for c in record.citations)
        assert record.reference in items[-1]["rubric_str"]
        assert datapoint(record)["convo"] == record.messages


def test_export_writes_each_split(records_dir, tmp_path, capsys):
    assert cli_main(["export", str(records_dir), "-o", str(tmp_path)]) == 0
    n_train = len(load_split(records_dir, "train"))
    n_eval = len(load_split(records_dir, "eval"))
    assert len(_lines(tmp_path / "sft_train.jsonl")) == n_train
    assert len(_lines(tmp_path / "sft_eval.jsonl")) == n_eval
    assert len(_lines(tmp_path / "rubric_train.jsonl")) == n_train
    assert len(_lines(tmp_path / "rubric_test.jsonl")) == n_eval
    assert "sft_train.jsonl" in capsys.readouterr().out


def test_cookbook_reads_our_rubric_rows(records_dir, tmp_path):
    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook.recipes.rubric.data import RubricDatapointListBuilderFromJsonl

    cli_main(["export", str(records_dir), "-o", str(tmp_path)])
    points = RubricDatapointListBuilderFromJsonl(jsonl_path=str(tmp_path / "rubric_train.jsonl"))()
    assert len(points) == len(load_split(records_dir, "train"))
    assert points[0].rubric_items[0].extract_score("<score>0.5</score>") == 0.5


def test_rubric_uses_explicit_label_not_reference_prefix(records_dir):
    from dataclasses import replace

    record = next(r for r in load_split(records_dir, "train") if r.task == "compliance_check")
    labelled = replace(
        record,
        metadata=dict(record.metadata, labels=["approve", "escalate"], expected_label="escalate"),
    )
    verdict = rubric_items(labelled)[0]["rubric_str"]
    assert '"escalate"' in verdict
    assert "exact first word" in verdict


def test_export_reports_missing_records(tmp_path, capsys):
    missing = tmp_path / "missing"
    out = tmp_path / "out"
    assert cli_main(["export", str(missing), "-o", str(out)]) == 1
    assert capsys.readouterr().err.splitlines() == [
        f"regllm-tinker: error: records file not found: {missing}"
    ]
    assert not out.exists()
