"""Parity: every generated grader scores exactly like regllm.graders.grade."""

import asyncio
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from regllm.environments import response_text
from regllm.evaluate import evaluate
from regllm.export import TARGETS, ExportError, export
from regllm.export.grader_files import (
    mlflow_scorer_source,
    openai_python_grader_source,
    pydantic_evals_evaluator_source,
    trl_reward_source,
    vertex_cloud_run_source,
    vertex_evaluate_source,
)
from regllm.export.preference import reverse_verdict
from regllm.export.scoring_source import load_module, scoring_core_source
from regllm.graders import grade
from regllm.pipeline import build
from regllm.schema import Record
from regllm.sources import LocalTextAdapter


@pytest.fixture(scope="module")
def records():
    root = Path(__file__).resolve().parent.parent / "examples" / "corpus"
    return build([LocalTextAdapter(root)]).records


@pytest.fixture(params=[False, True], ids=["default", "verdict-gate"])
def gate(request):
    return request.param


def answers(record):
    """A spread of answers: perfect, empty, wrong verdict, citation only, partial."""
    out = [
        record.reference,
        "",
        record.citations[0],
        record.reference[: len(record.reference) // 2],
        "Yes. " + record.reference,
        "I am not sure.",
    ]
    flipped = reverse_verdict(record.reference)
    if flipped:
        out.append(flipped)
    return out


def cases(records, gate=False):
    for r in records:
        for a in answers(r):
            yield r, a, grade(r, a, verdict_gate=gate)


def test_core_source_is_standard_library_only():
    src = scoring_core_source()
    imports = {
        line.split()[1] for line in src.splitlines() if line.startswith(("import ", "from "))
    }
    assert imports <= {"__future__", "json", "re", "dataclasses"}
    assert "regllm" not in imports


def test_core_parity(records, gate):
    core = load_module(scoring_core_source(gate))
    for r, a, expected in cases(records, gate):
        assert core.score(r.task, r.reference, r.citations, a) == expected.to_dict()


def test_openai_python_grader_parity(records, gate):
    mod = load_module(openai_python_grader_source(gate))
    for r, a, expected in cases(records, gate):
        item = {"reference": r.reference, "citations": r.citations, "task": r.task}
        assert mod.grade({"output_text": a}, item) == expected.score


def test_rft_grader_json_reads_exported_rows(records, tmp_path):
    export(records, "azure-foundry-rft", tmp_path)
    mod = load_module(json.loads((tmp_path / "grader.json").read_text())["source"])
    by_id = {r.id: r for r in records}
    for line in (tmp_path / "train.jsonl").read_text().splitlines():
        item = json.loads(line)
        r = by_id[item["regllm_id"]]
        assert mod.grade({"output_text": r.reference}, item) == grade(r, r.reference).score


def test_trl_reward_parity(records, gate):
    mod = load_module(trl_reward_source(gate))
    rs, ans = zip(*[(r, a) for r, a, _ in cases(records, gate)], strict=True)
    kwargs = {
        "reference": [r.reference for r in rs],
        "citations": [r.citations for r in rs],
        "task": [r.task for r in rs],
        "prompts": [r.messages for r in rs],
    }
    expected = [grade(r, a, verdict_gate=gate).score for r, a in zip(rs, ans, strict=True)]
    assert mod.regllm_reward(list(ans), **kwargs) == expected
    conversational = [[{"role": "assistant", "content": a}] for a in ans]
    assert mod.regllm_reward(conversational, **kwargs) == expected


def test_trl_reward_scores_only_the_last_assistant_turn(records):
    mod = load_module(trl_reward_source())
    record = next(r for r in records if r.task == "compliance_check")
    conv = [
        {"role": "user", "content": record.prompt},
        {"role": "assistant", "content": "Draft: not sure."},
        {"role": "assistant", "content": record.reference},
    ]
    kwargs = {
        "reference": [record.reference],
        "citations": [record.citations],
        "task": [record.task],
    }
    expected = grade(record, response_text(conv)).score
    reward = mod.regllm_reward([conv], **kwargs)
    assert reward == [expected]
    report = evaluate(records, [{"id": record.id, "answer": conv}])
    assert round(reward[0], 4) == report.overall["score"]


def test_trl_reward_scores_a_completion_without_an_assistant_turn_as_empty(records):
    mod = load_module(trl_reward_source())
    record = next(r for r in records if r.task == "compliance_check")
    # The reference sits in the user turn only, so the old fallback scored it 1.0.
    prompt_only = [{"role": "user", "content": record.reference}]
    kwargs = {
        "reference": [record.reference],
        "citations": [record.citations],
        "task": [record.task],
    }
    expected = grade(record, "").score
    reward = mod.regllm_reward([prompt_only], **kwargs)
    assert expected == 0.0
    assert reward == [expected]
    assert reward != [1.0]
    report = evaluate(records, [{"id": record.id, "answer": prompt_only}])
    assert round(reward[0], 4) == report.overall["score"]


def test_mlflow_scorer_parity_without_mlflow(records, gate):
    assert importlib.util.find_spec("mlflow") is None
    mod = load_module(mlflow_scorer_source(gate))
    for r, a, expected in cases(records, gate):
        exp = {"reference": r.reference, "citations": r.citations, "task": r.task}
        assert mod.regllm_score(outputs=a, expectations=exp) == expected.score
        assert mod.regllm_score(outputs={"response": a}, expectations=exp) == expected.score


def test_pydantic_evals_evaluator_parity_without_pydantic_evals(records, gate, monkeypatch):
    # Exercise the fallback even when the optional dev dependencies are present.
    monkeypatch.setitem(sys.modules, "pydantic_evals", None)
    monkeypatch.setitem(sys.modules, "pydantic_evals.evaluators", None)
    mod = load_module(pydantic_evals_evaluator_source(gate))
    for r, answer, expected in cases(records, gate):
        metadata = {"reference": r.reference, "citations": r.citations, "task": r.task}
        metrics = {
            "regllm_score": expected.score,
            "regllm_citation": expected.citation,
            "regllm_grounding": expected.grounding,
        }
        if expected.verdict is not None:
            metrics["regllm_verdict"] = expected.verdict
        for output in (
            answer,
            {"answer": answer},
            {"output": answer},
            {"response": answer},
            {"text": answer},
            SimpleNamespace(answer=answer),
        ):
            ctx = SimpleNamespace(output=output, metadata=metadata)
            assert mod.RegllmScore().evaluate(ctx) == metrics


@pytest.fixture(scope="module")
def pydantic_eval_loop():
    # Windows asyncio initializes its internal loopback socketpair when the
    # loop is created. Set it up before the function-scoped network guard;
    # the guard remains active throughout all model and evaluator execution.
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


def test_pydantic_evals_dataset_with_real_offline_agents(
    records, tmp_path, gate, monkeypatch, pydantic_eval_loop
):
    pydantic_evals = pytest.importorskip("pydantic_evals")
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent, ModelResponse, TextPart, models
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.models.test import TestModel

    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    export(records, "pydantic-evals", tmp_path, verdict_gate=gate)
    mod = load_module((tmp_path / "regllm_pydantic_evals.py").read_text(encoding="utf-8"))
    dataset = pydantic_evals.Dataset[dict, str, dict].from_file(
        tmp_path / "eval_dataset.json", custom_evaluator_types=[mod.RegllmScore]
    )
    by_id = {r.id: r for r in records if r.split == "eval"}

    # Pass the entire prompt, excluding the reference, to a local fixture model.
    # Match reference answers by the exact serialized prompt in the exported case.
    references = {
        json.dumps(c.inputs["messages"], sort_keys=True): by_id[c.name].reference
        for c in dataset.cases
    }

    def fixture_model(messages, info):
        prompt = messages[-1].parts[-1].content
        return ModelResponse(parts=[TextPart(references[prompt])])

    def task_for(agent):
        async def task(inputs):
            return (await agent.run(json.dumps(inputs["messages"], sort_keys=True))).output

        return task

    for model in (FunctionModel(fixture_model), TestModel(custom_output_text="I do not know.")):
        agent = Agent(model)
        asyncio.set_event_loop(pydantic_eval_loop)
        try:
            report = dataset.evaluate_sync(task_for(agent), progress=False)
        finally:
            asyncio.set_event_loop(None)
        assert not report.failures
        assert len(report.cases) == len(by_id)
        for case in report.cases:
            record = by_id[case.name]
            expected = grade(record, case.output, verdict_gate=gate)
            assert case.scores["regllm_score"].value == expected.score
            assert case.scores["regllm_citation"].value == expected.citation
            assert case.scores["regllm_grounding"].value == expected.grounding
            if expected.verdict is None:
                assert "regllm_verdict" not in case.scores
            else:
                assert case.scores["regllm_verdict"].value == expected.verdict
            if isinstance(model, FunctionModel):
                assert case.output == record.reference
            else:
                assert case.output == "I do not know."


def test_vertex_rewards_parity(records, gate):
    ev = load_module(vertex_evaluate_source(gate))
    run = load_module(vertex_cloud_run_source(gate), "regllm_cloud_run")
    for r, a, expected in cases(records, gate):
        example = {
            "contents": [],
            "references": {
                "reference": r.reference,
                "citations": json.dumps(r.citations),
                "task": r.task,
            },
        }
        response = {"role": "model", "parts": [{"text": a}]}
        assert ev.evaluate(example, response) == expected.score
        assert run.reward_for({"example": example, "response": response}) == {
            "reward": expected.score
        }


@pytest.fixture
def lambda_dir(records, tmp_path, monkeypatch, request):
    gate = "gate" in request.fixturenames and request.getfixturevalue("gate")
    export(records, "bedrock-rft", tmp_path, ignore_limits=True, verdict_gate=gate)
    path = tmp_path / "lambda_grader"
    monkeypatch.syspath_prepend(str(path))
    yield path
    for name in ("regllm_scoring", "handler", "rlaif_handler"):
        sys.modules.pop(name, None)


def bedrock_event(pairs):
    event = []
    for i, (r, a) in enumerate(pairs):
        event.append(
            {
                "id": f"s{i}",
                "messages": [*r.messages, {"role": "assistant", "content": a}],
                "metadata": {
                    "reference_answer": {
                        "reference": r.reference,
                        "citations": r.citations,
                        "task": r.task,
                    },
                    "domain": "financial_regulation",
                    "task_id": r.id,
                },
            }
        )
    return event


def test_bedrock_lambda_parity(records, lambda_dir, gate):
    handler = importlib.import_module("handler")
    pairs = [(r, a) for r, a, _ in cases(records)]
    out = handler.lambda_handler(bedrock_event(pairs), None)
    assert len(out) == len(pairs)
    for i, ((r, a), res) in enumerate(zip(pairs, out, strict=True)):
        expected = grade(r, a, verdict_gate=gate)
        assert res["id"] == f"s{i}"
        assert res["aggregate_reward_score"] == expected.score
        metrics = {m["name"]: m for m in res["metrics_list"]}
        assert metrics["citation"]["value"] == expected.citation
        assert {m["type"] for m in res["metrics_list"]} <= {"Reward", "Metric"}
        assert ("verdict" in metrics) == (expected.verdict is not None)


def test_bedrock_lambda_converse_content(records, lambda_dir):
    handler = importlib.import_module("handler")
    r = records[0]
    event = bedrock_event([(r, "x")])
    event[0]["messages"][-1]["content"] = [{"text": r.reference}]
    (res,) = handler.lambda_handler(event)
    assert res["aggregate_reward_score"] == grade(r, r.reference).score


class FakeBedrock:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return {"output": {"message": {"role": "assistant", "content": [{"text": self.reply}]}}}


def test_bedrock_rlaif_with_fake_client(records, lambda_dir, monkeypatch):
    monkeypatch.setenv("JUDGE_MODEL_ID", "judge-model")
    rlaif = importlib.import_module("rlaif_handler")
    r = records[0]
    client = FakeBedrock('Here: {"score": 0.7, "reason": "close"}')
    (res,) = rlaif.lambda_handler(bedrock_event([(r, r.reference)]), None, client=client)
    assert res["aggregate_reward_score"] == 0.7
    metrics = {m["name"]: m["value"] for m in res["metrics_list"]}
    assert metrics["regllm_score"] == grade(r, r.reference).score
    assert metrics["judge_parse_failed"] == 0.0
    call = client.calls[0]
    assert call["modelId"] == "judge-model"
    assert r.reference in call["messages"][0]["content"][0]["text"]

    bad = FakeBedrock("no json here")
    (res,) = rlaif.lambda_handler(bedrock_event([(r, "")]), None, client=bad)
    assert res["aggregate_reward_score"] == grade(r, "").score
    assert {m["name"]: m["value"] for m in res["metrics_list"]}["judge_parse_failed"] == 1.0

    high = FakeBedrock('{"score": 7}')
    (res,) = rlaif.lambda_handler(bedrock_event([(r, "")]), None, client=high)
    assert res["aggregate_reward_score"] == 1.0


@pytest.mark.parametrize(
    ("answer", "cited"), [("See 12 CFR 1005.2.", 1.0), ("See section 2 of 10 CFR.", 0.0)]
)
@pytest.mark.parametrize("citations", ["12 CFR 1005.2", '["12 CFR 1005.2"]'])
def test_string_citations_score_the_same_in_eval_and_export(citations, answer, cited):
    # Built directly: loading from a file rejects string citations in Record.validate.
    record = Record(
        id="x",
        task="qa",
        messages=[{"role": "user", "content": "What must banks do?"}],
        reference="Banks must disclose fees.",
        citations=citations,
        provenance={},
    )
    core = load_module(scoring_core_source())
    exported = core.score(record.task, record.reference, record.citations, answer)
    report = evaluate([record], [{"id": "x", "answer": answer}]).to_dict()
    assert exported["citation"] == cited
    assert exported == grade(record, answer).to_dict()
    assert report["overall"]["citation"] == cited
    assert report["overall"]["score"] == pytest.approx(exported["score"], abs=1e-4)


def test_verdict_gate_zeroes_a_flipped_verdict_in_every_exported_grader(records, tmp_path):
    record = next(r for r in records if r.task == "compliance_check" and r.split == "eval")
    flipped = reverse_verdict(record.reference)
    assert grade(record, flipped).score == 0.6

    for target in sorted(t.name for t in TARGETS.values() if t.has_grader):
        out = tmp_path / target
        export(records, target, out, ignore_limits=True, verdict_gate=True)
        assert "## Verdict gate" in (out / "README.md").read_text(encoding="utf-8")
        sources = [p.read_text(encoding="utf-8") for p in out.rglob("*.py")]
        graders = [src for src in sources if "def score(" in src]
        assert graders, target
        for src in graders:
            score = load_module(src).score
            assert score(record.task, record.reference, record.citations, flipped)["score"] == 0.0


def test_verdict_gate_is_rejected_by_targets_without_a_grader(records, tmp_path):
    for name, target in TARGETS.items():
        out = tmp_path / name
        export(records, name, out, ignore_limits=True)
        files = [p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file()]
        assert target.has_grader == any("VERDICT_GATE = False" in f for f in files), name
        if not target.has_grader:
            with pytest.raises(ExportError, match=f"target {name} writes no grader"):
                export(records, name, tmp_path / "gated", verdict_gate=True)
    assert not (tmp_path / "gated").exists()


def test_verdict_gate_changes_the_rubric_of_model_judged_graders(records, tmp_path):
    for gate in (False, True):
        for target, file in (
            ("azure-foundry-rft", "grader_score_model.json"),
            ("bedrock-rft", "lambda_grader/rlaif_handler.py"),
        ):
            out = tmp_path / f"{target}-{gate}"
            export(records, target, out, ignore_limits=True, verdict_gate=gate)
            text = (out / file).read_text(encoding="utf-8")
            assert ("does not open with the same verdict, the score is 0" in text) == gate


def test_new_label_rows_reach_every_exported_grader(records, tmp_path, gate, monkeypatch):
    from dataclasses import replace

    legacy = next(r for r in records if r.task == "compliance_check" and r.split == "eval")
    explicit = replace(
        legacy,
        id="multilabel-example",
        reference=f"Escalate. See {legacy.citations[0]}: evidence is incomplete.",
        metadata=dict(
            legacy.metadata,
            labels=["approve", "approved", "escalate", "modify"],
            expected_label="escalate",
        ),
    )
    data = [legacy, explicit]
    replies = {
        legacy.id: [legacy.reference, reverse_verdict(legacy.reference), "Not sure."],
        explicit.id: [
            explicit.reference,
            explicit.reference.replace("Escalate.", "ESCALATE:"),
            explicit.reference.replace("Escalate.", "Escalated."),
            explicit.reference.replace("Escalate.", "Approve."),
            "",
        ],
    }

    def rows(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    dirs = {}
    for target in sorted(t.name for t in TARGETS.values() if t.has_grader):
        out = tmp_path / target
        export(data, target, out, ignore_limits=True, verdict_gate=gate)
        dirs[target] = out

    def check(record, score_fn):
        for answer in replies[record.id]:
            assert score_fn(answer) == grade(record, answer, verdict_gate=gate).score

    core = load_module(scoring_core_source(gate))
    for r in data:
        for a in replies[r.id]:
            assert (
                core.score(
                    r.task,
                    r.reference,
                    r.citations,
                    a,
                    r.metadata.get("labels"),
                    r.metadata.get("expected_label"),
                )
                == grade(r, a, verdict_gate=gate).to_dict()
            )

    out = dirs["azure-foundry-rft"]
    azure = load_module(json.loads((out / "grader.json").read_text())["source"])
    template = json.loads((out / "grader_score_model.json").read_text())["input"][1]["content"]
    for r, row in zip(data, rows(out / "validation.jsonl"), strict=True):
        check(r, lambda a, row=row: azure.grade({"output_text": a}, row))
        rendered = template.replace("{{ item.verdict_context }}", row["verdict_context"])
        assert ("Allowed labels:" in rendered) == (r is explicit)
        assert ("Expected label:" in rendered) == (r is explicit)
        if r is explicit:
            assert "Expected label: escalate" in rendered and "approve" in rendered

    for target, filename, reward in (
        ("trl-grpo", "eval.jsonl", "reward.py"),
        ("snowflake", "cortex_training/grpo_validation.jsonl", "cortex_training/reward.py"),
    ):
        out = dirs[target]
        mod = load_module((out / reward).read_text())
        batch = rows(out / filename)
        assert all("labels" not in row for row in batch)
        assert batch[0]["verdict_labels"] == []
        assert batch[1]["verdict_labels"] == explicit.metadata["labels"]
        kwargs = {
            key: [row[key] for row in batch]
            for key in ("reference", "citations", "task", "verdict_labels", "expected_label")
        }
        for answers in zip(*(replies[r.id][:3] for r in data), strict=True):
            assert mod.regllm_reward(list(answers), **kwargs) == [
                grade(r, a, verdict_gate=gate).score for r, a in zip(data, answers, strict=True)
            ]

    out = dirs["mlflow"]
    mod = load_module((out / "mlflow_scorer.py").read_text())
    for r, row in zip(data, rows(out / "eval_mlflow.jsonl"), strict=True):
        check(r, lambda a, row=row: mod.regllm_score(outputs=a, expectations=row["expectations"]))

    out = dirs["pydantic-evals"]
    monkeypatch.setitem(sys.modules, "pydantic_evals", None)
    monkeypatch.setitem(sys.modules, "pydantic_evals.evaluators", None)
    mod = load_module((out / "regllm_pydantic_evals.py").read_text())
    dataset = json.loads((out / "eval_dataset.json").read_text())
    for r, case in zip(data, dataset["cases"], strict=True):
        check(
            r,
            lambda a, case=case: mod.RegllmScore().evaluate(
                SimpleNamespace(output=a, metadata=case["metadata"])
            )["regllm_score"],
        )

    out = dirs["vertex-gemini-rlft"]
    vertex = load_module((out / "reward.py").read_text())
    cloud = load_module((out / "cloud_run/main.py").read_text())
    for r, row in zip(data, rows(out / "validation.jsonl"), strict=True):
        assert all(isinstance(v, str) for v in row["references"].values())
        check(r, lambda a, row=row: vertex.evaluate(row, {"parts": [{"text": a}]}))
        check(r, lambda a, row=row: cloud.reward_for({"example": row, "response": a})["reward"])

    out = dirs["bedrock-rft"]
    bedrock = out / "lambda_grader"
    score_mod = load_module((bedrock / "regllm_scoring.py").read_text(), "regllm_scoring")
    monkeypatch.setitem(sys.modules, "regllm_scoring", score_mod)
    rlvr = load_module((bedrock / "handler.py").read_text())
    rlaif = load_module((bedrock / "rlaif_handler.py").read_text())
    monkeypatch.setenv("JUDGE_MODEL_ID", "judge-model")
    for r, row in zip(data, rows(out / "validation.jsonl"), strict=True):

        def event(answer, row=row):
            return [
                {
                    "id": row["id"],
                    "messages": [*row["messages"], {"role": "assistant", "content": answer}],
                    "metadata": {"reference_answer": row["reference_answer"]},
                }
            ]

        check(r, lambda a: rlvr.lambda_handler(event(a))[0]["aggregate_reward_score"])
        # A fake judge returning unparsable text must fall back to the deterministic score.
        client = FakeBedrock("unparseable")
        check(
            r,
            lambda a, client=client: rlaif.lambda_handler(event(a), client=client)[0][
                "aggregate_reward_score"
            ],
        )
        prompt = client.calls[-1]["messages"][0]["content"][0]["text"]
        assert ("Allowed labels:" in prompt) == (r is explicit)
        assert ("Expected label:" in prompt) == (r is explicit)
        if r is explicit:
            assert "Expected label: escalate" in prompt and "approve" in prompt


def exported_scorers(target, out, monkeypatch):
    """``[(row file rows, score(row, answer)), ...]`` for each grader a target writes."""

    def rows(name):
        return [json.loads(line) for line in (out / name).read_text("utf-8").splitlines()]

    def module(name, module_name="regllm_generated"):
        return load_module((out / name).read_text("utf-8"), module_name)

    if target == "azure-foundry-rft":
        grader = load_module(json.loads((out / "grader.json").read_text("utf-8"))["source"])
        return [
            (rows("validation.jsonl"), lambda row, a, m=m: m.grade({"output_text": a}, row))
            for m in (grader, module("grader.py"))
        ]
    if target in ("trl-grpo", "snowflake"):
        prefix = "" if target == "trl-grpo" else "cortex_training/"
        data = rows(prefix + ("eval.jsonl" if target == "trl-grpo" else "grpo_validation.jsonl"))
        # A dataset has one set of columns; rows without a column get None.
        columns = {key for row in data for key in row}
        reward = module(prefix + "reward.py").regllm_reward

        def trl(row, answer):
            # The scored row sits last in a batch with every other row.
            batch = [r for r in data if r is not row] + [row]
            kwargs = {key: [r.get(key) for r in batch] for key in columns}
            return reward([answer] * len(batch), **kwargs)[-1]

        return [(data, trl)]
    if target == "mlflow":
        score = module("mlflow_scorer.py").regllm_score
        return [(rows("eval_mlflow.jsonl"), lambda row, a: score(a, row["expectations"]))]
    if target == "pydantic-evals":
        evaluator = module("regllm_pydantic_evals.py").RegllmScore()
        cases = json.loads((out / "eval_dataset.json").read_text("utf-8"))["cases"]
        return [
            (
                cases,
                lambda case, a: evaluator.evaluate(
                    SimpleNamespace(output=a, metadata=case["metadata"])
                )["regllm_score"],
            )
        ]
    if target == "vertex-gemini-rlft":
        data = rows("validation.jsonl")
        assert all(isinstance(v, str) for row in data for v in row["references"].values())
        evaluate_ = module("reward.py").evaluate
        reward_for = module("cloud_run/main.py").reward_for
        return [
            (data, evaluate_),
            (data, lambda row, a: reward_for({"example": row, "response": a})["reward"]),
        ]
    if target in ("bedrock-rft", "bedrock-nova"):
        # bedrock-nova writes the same Lambda, for rows in the bedrock-rft format.
        source = out if target == "bedrock-rft" else out.parent / "bedrock-rft"
        data = [
            json.loads(x) for x in (source / "validation.jsonl").read_text("utf-8").splitlines()
        ]
        scoring = module("lambda_grader/regllm_scoring.py", "regllm_scoring")
        monkeypatch.setitem(sys.modules, "regllm_scoring", scoring)
        monkeypatch.setenv("JUDGE_MODEL_ID", "judge-model")
        rlvr = module("lambda_grader/handler.py").lambda_handler
        rlaif = module("lambda_grader/rlaif_handler.py").lambda_handler

        def event(row, answer):
            messages = [*row["messages"], {"role": "assistant", "content": answer}]
            metadata = {"reference_answer": row["reference_answer"]}
            return [{"id": row["id"], "messages": messages, "metadata": metadata}]

        # An unparsable judge reply falls back to the deterministic score.
        judge = FakeBedrock("unparsable")
        return [
            (data, lambda row, a: rlvr(event(row, a))[0]["aggregate_reward_score"]),
            (data, lambda row, a: rlaif(event(row, a), client=judge)[0]["aggregate_reward_score"]),
        ]
    raise AssertionError(f"no parity check for the grader of target {target}")


def test_cross_jurisdiction_records_score_the_same_in_every_exported_grader(
    records, tmp_path, gate, monkeypatch
):
    monkeypatch.setitem(sys.modules, "pydantic_evals", None)
    monkeypatch.setitem(sys.modules, "pydantic_evals.evaluators", None)
    single = next(r for r in records if r.task == "compliance_check" and r.split == "eval")
    jurisdictions = {"FCA COBS 4.2.1": "UK", "FCA COBS 4.5.2": "UK", "ADGM COBS 3.2.1": "AE"}
    uk_only = "FCA COBS 4.2.1 and FCA COBS 4.5.2 require fair, clear communication."
    both = uk_only + " ADGM COBS 3.2.1 agrees."

    def cross(id, task, reference):
        return Record(
            id=id,
            task=task,
            messages=[{"role": "user", "content": "What must firms do in the UK and the UAE?"}],
            reference=reference,
            citations=list(jurisdictions),
            provenance=dict.fromkeys(jurisdictions, "sha256:" + "0" * 64),
            split="eval",
            metadata={"citation_jurisdictions": jurisdictions},
        )

    data = [
        single,
        cross("cross-comparison", "comparison", both),
        cross("cross-check", "compliance_check", "Yes. " + both),
    ]
    for r in data:
        r.validate()
    replies = [
        both,
        uk_only,
        "Yes. " + both,
        "Yes. " + uk_only,
        "No. " + both,
        "Yes. FCA COBS 4.2.1 and ADGM COBS 3.2.1",
        single.reference,
        "",
    ]

    core = load_module(scoring_core_source(gate))
    targets = sorted(t.name for t in TARGETS.values() if t.has_grader)
    for target in targets:
        export(data, target, tmp_path / target, ignore_limits=True, verdict_gate=gate)
    for target in targets:
        for rows, score in exported_scorers(target, tmp_path / target, monkeypatch):
            carries = ["citation_jurisdictions" in json.dumps(row) for row in rows]
            assert carries == [False, True, True], target
            for r, row in zip(data, rows, strict=True):
                for answer in replies:
                    expected = grade(r, answer, verdict_gate=gate)
                    assert score(row, answer) == expected.score, (target, r.id, answer)
                    report = evaluate([r], [{"id": r.id, "answer": answer}], verdict_gate=gate)
                    assert report.overall["score"] == round(expected.score, 4)
            for row in rows[1:]:
                assert score(row, "Yes. " + uk_only) < score(row, "Yes. " + both), target
    for r in data:
        for answer in replies:
            args = (r.task, r.reference, r.citations, answer)
            got = core.score(*args, citation_jurisdictions=r.metadata.get("citation_jurisdictions"))
            assert got == grade(r, answer, verdict_gate=gate).to_dict()
