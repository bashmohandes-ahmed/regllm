"""Score a model's answers against regllm records with the shared scoring core.

This is the step users run after training on any platform: collect the tuned
model's answers as JSONL (``{"id": <record id>, "answer": "..."}``) and score
them with :func:`regllm.graders.grade`, the same function every exported
grader embeds.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from regllm.environments import response_text
from regllm.errors import RegllmError
from regllm.graders import Grade, grade
from regllm.schema import Record

#: Keys accepted for the answer text in a predictions row, in order.
ANSWER_KEYS = ("answer", "output", "completion", "response", "prediction")
#: Keys accepted for the record id.
ID_KEYS = ("id", "regllm_id", "record_id", "task_id")


@dataclass
class EvalReport:
    by_task: dict[str, dict[str, Any]] = field(default_factory=dict)
    overall: dict[str, Any] = field(default_factory=dict)
    scored: int = 0
    missing: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall,
            "by_task": self.by_task,
            "scored": self.scored,
            "missing": self.missing,
        }


def _field(row: dict[str, Any], keys: tuple[str, ...], what: str, lineno: int) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    raise RegllmError(f"prediction {lineno}: no {what} field (expected one of {', '.join(keys)})")


def _answer_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        if all(
            isinstance(part, dict) and "role" not in part and ("type" in part or "text" in part)
            for part in value
        ):
            return response_text({"content": value})
        # Without an assistant turn, response_text falls back to the last message,
        # which would score the prompt as if the model had written it.
        if not any(isinstance(m, dict) and m.get("role") == "assistant" for m in value):
            return ""
        return response_text(value)
    if isinstance(value, dict):
        if "content" in value:
            return response_text(value)
        if "text" in value:
            return response_text({"content": value})
    return str(value)


def _summary(grades: list[Grade]) -> dict[str, Any]:
    n = len(grades)
    verdicts = [g.verdict for g in grades if g.verdict is not None]
    return {
        "n": n,
        "score": round(sum(g.score for g in grades) / n, 4),
        "citation": round(sum(g.citation for g in grades) / n, 4),
        "grounding": round(sum(g.grounding for g in grades) / n, 4),
        "verdict": round(sum(verdicts) / len(verdicts), 4) if verdicts else None,
    }


def evaluate(
    records: list[Record], predictions: Iterable[dict[str, Any]], *, verdict_gate: bool = False
) -> EvalReport:
    """Score every prediction against the record with the same id.

    ``verdict_gate`` is passed to :func:`regllm.graders.grade`.
    """
    by_id = {r.id: r for r in records}
    grades: dict[str, list[Grade]] = defaultdict(list)
    seen: set[str] = set()
    for lineno, row in enumerate(predictions, start=1):
        if not isinstance(row, dict):
            raise RegllmError(f"prediction {lineno}: expected a JSON object")
        rid = str(_field(row, ID_KEYS, "id", lineno))
        record = by_id.get(rid)
        if record is None:
            raise RegllmError(f"prediction {lineno}: id {rid!r} is not in the records file")
        if rid in seen:
            raise RegllmError(f"prediction {lineno}: duplicate answer for {rid!r}")
        seen.add(rid)
        answer = _answer_text(_field(row, ANSWER_KEYS, "answer", lineno))
        grades[record.task].append(grade(record, answer, verdict_gate=verdict_gate))
    if not seen:
        raise RegllmError("no predictions to score")
    report = EvalReport(scored=len(seen))
    report.by_task = {task: _summary(gs) for task, gs in sorted(grades.items())}
    report.overall = _summary([g for gs in grades.values() for g in gs])
    # Records of the scored splits that have no prediction.
    splits = {by_id[i].split for i in seen}
    report.missing = sum(1 for r in records if r.split in splits and r.id not in seen)
    return report
