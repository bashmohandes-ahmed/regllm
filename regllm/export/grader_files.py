"""Source of the grader and reward files that exporters write.

Every file embeds :func:`regllm.export.scoring_source.scoring_core_source`, so
it scores exactly like :func:`regllm.graders.grade` without regllm installed.
Only thin adapters to each platform's calling convention are written here.
"""

from __future__ import annotations

from regllm.export.scoring_source import scoring_core_source

RUBRIC = (
    "You grade answers to financial-regulation questions against a reference answer "
    "that quotes the cited provision. Score from 0 to 1:\n"
    "- 0.4 if the answer reaches the same conclusion as the reference (for Yes/No "
    "questions, the same verdict);\n"
    "For an explicit label set, use the expected label instead of Yes/No. Match the first "
    "word case-insensitively, ignoring trailing punctuation, not prefixes.\n"
    "- 0.3 if it names every citation listed below;\n"
    "- 0.3 for how faithfully it states or quotes what the reference quotes, with no "
    "invented requirements.\n"
    "An answer that contradicts the provision scores at most 0.3."
)
RUBRIC_VERDICT_GATE = (
    "\nException: without explicit labels, if the reference answer to a compliance_check opens with Yes or No and the "
    "answer does not open with the same verdict, the score is 0, whatever else it gets right. "
    "For an explicit label set, the same zero-score rule applies to a wrong or missing expected label."
)

RUBRIC_INPUT = (
    "Task type: {task}\nCitations: {citations}\n"
    "{verdict_context}\nReference answer:\n{reference}\n\n"
    "Answer to grade:\n{answer}\n\n"
    'Reply with JSON only: {{"score": <number from 0 to 1>, "reason": "<one sentence>"}}'
)


def rubric(verdict_gate: bool = False) -> str:
    """The rubric for model-judged graders."""
    return RUBRIC + RUBRIC_VERDICT_GATE if verdict_gate else RUBRIC


def _module(doc: str, body: str, verdict_gate: bool) -> str:
    return f'"""{doc}"""\n\n' + scoring_core_source(verdict_gate) + "\n\n" + body.lstrip("\n")


# ------------------------------------------------------------ OpenAI / Azure


def openai_python_grader_source(verdict_gate: bool = False) -> str:
    """Body of the OpenAI ``python`` grader (``grade(sample, item) -> float``).

    Docs: https://platform.openai.com/docs/guides/graders (Python graders).
    ``item`` is the training row, so ``item["reference"]``, ``item["citations"]``
    and ``item["task"]`` come from the exported JSONL; ``sample["output_text"]``
    is the model's answer.
    """
    return _module(
        "regllm grader for OpenAI / Azure OpenAI reinforcement fine-tuning.",
        """
def grade(sample, item):
    answer = sample.get("output_text") or ""
    result = score(
        item.get("task"), item.get("reference"), item.get("citations"), answer,
        item.get("labels"), item.get("expected_label"), item.get("citation_jurisdictions"),
    )
    return float(result["score"])
""",
        verdict_gate,
    )


# ------------------------------------------------------------------ TRL GRPO


def trl_reward_source(verdict_gate: bool = False) -> str:
    return _module(
        """regllm reward function for TRL GRPOTrainer.

Usage::

    from reward import regllm_reward
    trainer = GRPOTrainer(model=..., reward_funcs=regllm_reward, train_dataset=dataset)

The dataset needs the ``reference``, ``citations`` and ``task`` columns that
``regllm export --to trl-grpo`` writes; TRL passes them to the reward function
as keyword arguments, one value per completion.
""",
        '''
def _completion_text(completion):
    # Standard format: a string. Conversational format: a list of messages.
    # Like regllm eval, score only the last assistant turn, and an empty answer
    # when there is none, so the prompt is not scored as if the model wrote it.
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        for message in reversed(completion):
            if isinstance(message, dict):
                role = message.get("role")
                content = message.get("content")
            else:
                role = getattr(message, "role", None)
                content = getattr(message, "content", None)
            if role == "assistant":
                return str(content or "")
        return ""
    return str(completion or "")


def regllm_reward(completions, **kwargs):
    """One regllm score in [0, 1] per completion."""
    references = kwargs["reference"]
    citations = kwargs["citations"]
    tasks = kwargs.get("task") or ["qa"] * len(completions)
    labels = kwargs.get("verdict_labels") or [None] * len(completions)
    expected = kwargs.get("expected_label") or [None] * len(completions)
    jurisdictions = kwargs.get("citation_jurisdictions") or [None] * len(completions)
    return [
        float(score(task, ref, cits, _completion_text(c), labs, label, jurs)["score"])
        for c, ref, cits, task, labs, label, jurs in zip(
            completions, references, citations, tasks, labels, expected, jurisdictions
        )
    ]
''',
        verdict_gate,
    )


# ------------------------------------------------------------------ MLflow


def mlflow_scorer_source(verdict_gate: bool = False) -> str:
    return _module(
        """regllm scorer for MLflow GenAI evaluation (Databricks).

Usage::

    import mlflow
    from mlflow_scorer import regllm_score
    mlflow.genai.evaluate(data=eval_rows, predict_fn=..., scorers=[regllm_score])

Each evaluation row needs ``expectations`` with ``reference``, ``citations``
and ``task`` (``regllm export --to databricks`` writes them in
``eval_mlflow.jsonl``). Works without MLflow installed (plain function), so it
can be unit tested anywhere.
Docs: https://mlflow.org/docs/latest/genai/eval-monitor/scorers/custom/
""",
        '''
try:  # MLflow 3 GenAI scorer decorator; optional.
    from mlflow.genai.scorers import scorer
except ImportError:  # pragma: no cover - exercised when MLflow is absent

    def scorer(func=None, **_kwargs):
        return func if func is not None else (lambda f: f)


def _output_text(outputs):
    if isinstance(outputs, str):
        return outputs
    if isinstance(outputs, dict):
        for key in ("response", "answer", "output", "content", "text"):
            if isinstance(outputs.get(key), str):
                return outputs[key]
        choices = outputs.get("choices")
        if choices:
            return str(choices[0].get("message", {}).get("content") or "")
    return str(outputs or "")


@scorer
def regllm_score(outputs, expectations):
    """regllm score in [0, 1] of the model output against the reference."""
    result = score(
        expectations.get("task"),
        expectations.get("reference"),
        expectations.get("citations"),
        _output_text(outputs),
        expectations.get("labels"),
        expectations.get("expected_label"),
        expectations.get("citation_jurisdictions"),
    )
    return float(result["score"])
''',
        verdict_gate,
    )


# ---------------------------------------------------------- Pydantic Evals


def pydantic_evals_evaluator_source(verdict_gate: bool = False) -> str:
    return _module(
        """regllm evaluator for Pydantic Evals.

Load eval_dataset.json with Dataset.from_file(..., custom_evaluator_types=[RegllmScore]).
The generated evaluator has no mandatory dependency on Pydantic Evals.
Docs: https://pydantic.dev/docs/ai/evals/
""",
        '''
try:
    from pydantic_evals.evaluators import Evaluator
except ImportError:

    class Evaluator:
        pass


def _output_text(output):
    if isinstance(output, str):
        return output
    for key in ("answer", "output", "response", "text"):
        value = output.get(key) if isinstance(output, dict) else getattr(output, key, None)
        if isinstance(value, str):
            return value
    return str(output or "")


@dataclass
class RegllmScore(Evaluator):
    """Deterministic regllm score and components for a Pydantic Evals case."""

    def evaluate(self, ctx):
        metadata = ctx.metadata or {}
        result = score(
            metadata.get("task"),
            metadata.get("reference"),
            metadata.get("citations"),
            _output_text(ctx.output),
            metadata.get("labels"),
            metadata.get("expected_label"),
            metadata.get("citation_jurisdictions"),
        )
        metrics = {
            "regllm_score": float(result["score"]),
            "regllm_citation": float(result["citation"]),
            "regllm_grounding": float(result["grounding"]),
        }
        if result["verdict"] is not None:
            metrics["regllm_verdict"] = float(result["verdict"])
        return metrics
''',
        verdict_gate,
    )


# ------------------------------------------------------------ Bedrock Lambda

BEDROCK_SHARED = """
def _text(content):
    # Message content is a string (OpenAI format) or a list of blocks
    # ({"text": ...} in Converse format, {"type": "text", "text": ...} otherwise).
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(b.get("text") or "") for b in content if isinstance(b, dict))
    return str(content or "")


def _samples(event):
    # The documented event is a JSON list of samples; accept a wrapping object too.
    if isinstance(event, list):
        return event
    if isinstance(event, dict):
        for value in event.values():
            if isinstance(value, list):
                return value
    raise ValueError("expected a list of samples")


def _answer(sample):
    for message in reversed(sample.get("messages") or []):
        if message.get("role") == "assistant":
            return _text(message.get("content"))
    return ""


def _reference(sample):
    meta = sample.get("metadata") or {}
    ref = meta.get("reference_answer") or {}
    if isinstance(ref, str):
        return {"reference": ref, "citations": meta.get("citations") or [], "task": "qa"}
    return ref


def _result(sample_id, aggregate, metrics):
    return {
        "id": sample_id,
        "aggregate_reward_score": float(aggregate),
        "metrics_list": [
            {"name": name, "value": float(value), "type": kind}
            for name, value, kind in metrics
            if value is not None
        ],
    }


def regllm_rewards(sample):
    ref = _reference(sample)
    result = score(
        ref.get("task"), ref.get("reference"), ref.get("citations"), _answer(sample),
        ref.get("labels"), ref.get("expected_label"), ref.get("citation_jurisdictions"),
    )
    return result
"""


def bedrock_scoring_module_source(verdict_gate: bool = False) -> str:
    return _module(
        "regllm scoring core and Bedrock sample helpers (generated; do not edit).",
        BEDROCK_SHARED,
        verdict_gate,
    )


BEDROCK_RLVR_HANDLER = '''"""Bedrock reinforcement fine-tuning reward Lambda (RLVR) for regllm data.

Contract (https://docs.aws.amazon.com/bedrock/latest/userguide/reward-functions.html):

input  [{"id": str, "messages": [... , {"role": "assistant", "content": answer}],
         "metadata": {"reference_answer": {"reference", "citations", "task"},
                      "domain": ..., "task_id": ...}}]
output [{"id": str, "aggregate_reward_score": float,
         "metrics_list": [{"name": str, "value": float, "type": "Reward" | "Metric"}]}]

The score is the regllm scoring core (regllm_scoring.py, generated from
regllm.graders): deterministic, no network, standard library only.
"""

from regllm_scoring import _result, _samples, regllm_rewards


def lambda_handler(event, context=None):
    out = []
    for sample in _samples(event):
        r = regllm_rewards(sample)
        out.append(
            _result(
                sample.get("id"),
                r["score"],
                [
                    ("regllm_score", r["score"], "Reward"),
                    ("citation", r["citation"], "Metric"),
                    ("grounding", r["grounding"], "Metric"),
                    ("verdict", r["verdict"], "Metric"),
                ],
            )
        )
    return out
'''

BEDROCK_RLAIF_HANDLER = '''"""Optional Bedrock reward Lambda (RLAIF): a Bedrock model judges against a rubric.

Same input and output contract as handler.py. Set JUDGE_MODEL_ID to a Bedrock
model your account can invoke (for example an Amazon Nova model). The judge's
score is the reward; the deterministic regllm score is reported as a metric
and used as the reward if the judge reply cannot be parsed.
boto3 is part of the Lambda Python runtime; it is imported only when called.
"""

import json
import os
import re

from regllm_scoring import _answer, _reference, _result, _samples, regllm_rewards

RUBRIC = __RUBRIC__
PROMPT = __PROMPT__


def _client():
    import boto3

    return boto3.client("bedrock-runtime")


def judge(sample, client, model_id):
    ref = _reference(sample)
    labels = ref.get("labels")
    verdict_context = (
        f"Allowed labels: {', '.join(labels)}\\n"
        f"Expected label: {ref.get('expected_label')}\\n"
        if labels
        else ""
    )
    prompt = PROMPT.format(
        task=ref.get("task"),
        citations=", ".join(ref.get("citations") or []),
        reference=ref.get("reference"),
        answer=_answer(sample),
        verdict_context=verdict_context,
    )
    reply = client.converse(
        modelId=model_id,
        system=[{"text": RUBRIC}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 200, "temperature": 0},
    )
    text = "".join(b.get("text", "") for b in reply["output"]["message"]["content"])
    match = re.search(r"\\{.*\\}", text, re.DOTALL)
    if not match:
        return None
    try:
        value = float(json.loads(match.group(0))["score"])
    except (ValueError, KeyError, TypeError):
        return None
    return min(1.0, max(0.0, value))


def lambda_handler(event, context=None, client=None):
    client = client or _client()
    model_id = os.environ["JUDGE_MODEL_ID"]
    out = []
    for sample in _samples(event):
        rule = regllm_rewards(sample)
        judged = judge(sample, client, model_id)
        reward = judged if judged is not None else rule["score"]
        out.append(
            _result(
                sample.get("id"),
                reward,
                [
                    ("judge_score", judged, "Reward"),
                    ("regllm_score", rule["score"], "Metric"),
                    ("judge_parse_failed", 0.0 if judged is not None else 1.0, "Metric"),
                ],
            )
        )
    return out
'''


def bedrock_rlaif_handler_source(verdict_gate: bool = False) -> str:
    return BEDROCK_RLAIF_HANDLER.replace("__RUBRIC__", repr(rubric(verdict_gate))).replace(
        "__PROMPT__", repr(RUBRIC_INPUT)
    )


# ------------------------------------------------------------- Vertex RLFT

VERTEX_EVALUATE = '''
import json


def _citations(value):
    # Stored as a JSON-encoded string so the references map stays string-valued.
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            value = [value]
    return [str(c) for c in (value or [])]


def _response_text(response):
    if isinstance(response, str):
        return response
    parts = (response or {}).get("parts") or []
    return "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))


def evaluate(example, response):
    """regllm score in [0, 1] (Vertex clips rewards to [-1, 1])."""
    refs = (example or {}).get("references") or {}
    result = score(
        refs.get("task"),
        refs.get("reference"),
        _citations(refs.get("citations")),
        _response_text(response),
        _citations(refs.get("labels")),
        refs.get("expected_label"),
        refs.get("citation_jurisdictions"),
    )
    return float(result["score"])
'''


def vertex_evaluate_source(verdict_gate: bool = False) -> str:
    return _module(
        """regllm reward for Vertex AI Gemini reinforcement fine-tuning (code execution reward).

Paste this file into the reward editor or upload it. Contract
(https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/reinforcement-tuning/reinforcement-tuning-job/reward-functions):
``evaluate(example, response) -> float`` where ``example`` is the dataset row
(ProtoJSON, camelCase) and ``response`` is a Gemini ``Content`` object.
""",
        VERTEX_EVALUATE,
        verdict_gate,
    )


def vertex_cloud_run_source(verdict_gate: bool = False) -> str:
    return _module(
        """regllm reward service for Vertex AI Gemini RLFT (Cloud Run reward).

POST {"example": ..., "response": ..., "metadata": {...}} -> {"reward": float}.
Standard library only; listens on $PORT.
""",
        VERTEX_EVALUATE
        + """

import os
from http.server import BaseHTTPRequestHandler, HTTPServer


def reward_for(body):
    return {"reward": evaluate(body.get("example") or {}, body.get("response") or {})}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            payload, status = reward_for(body), 200
        except Exception as exc:  # report bad requests instead of crashing
            payload, status = {"error": str(exc)}, 400
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    HTTPServer(("", int(os.environ.get("PORT", "8080"))), Handler).serve_forever()
""",
        verdict_gate,
    )
