"""Deterministic graders: score a model's answer against a regllm record.

These are the shared reward functions behind every training integration. The
RL environments, the OpenAI/Azure Python grader, the Bedrock grader Lambda and
the evaluation command all call :func:`grade`, so a score means the same thing
on every platform.

All scores are in ``[0, 1]``. No network calls and no LLM: the same answer and
record always give the same score. LLM-judged (rubric) grading is layered on
top by the integrations that support it.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from regllm.schema import Record
from regllm.text import word_tokens

#: Weights of the components in :attr:`Grade.score`. They sum to 1.
WEIGHTS = {"verdict": 0.4, "citation": 0.3, "grounding": 0.3}

_YES_NO = re.compile(r"^\W*(yes|no)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Grade:
    """The score of one answer and the components it is built from."""

    score: float
    citation: float
    grounding: float
    verdict: float | None

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


def _norm_citation(citation: str) -> str:
    return re.sub(r"\s+", " ", citation).strip().lower()


def _citation_list(citations) -> list[str]:
    """Citations as a list; accepts a list, a JSON-encoded list or one plain string."""
    if isinstance(citations, str):
        try:
            decoded = json.loads(citations)
        except ValueError:
            decoded = None
        if isinstance(decoded, list):
            citations = decoded
        elif isinstance(decoded, str):
            citations = [decoded] if decoded.strip() else []
        else:
            citations = [citations] if citations.strip() else []
    return [str(c) for c in (citations or [])]


def _citation_jurisdictions(value) -> dict[str, str]:
    """``{citation: jurisdiction}`` when it names two or more jurisdictions, else ``{}``.

    Accepts a dict, or the JSON-encoded dict that string-valued export rows carry.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    if not isinstance(value, dict) or len({str(j) for j in value.values()}) < 2:
        return {}
    return {str(citation): str(jurisdiction) for citation, jurisdiction in value.items()}


def citation_score(record: Record, answer: str) -> float:
    """Fraction of the record's citations that the answer names.

    When ``metadata["citation_jurisdictions"]`` names two or more jurisdictions,
    the fraction is computed per jurisdiction and the lowest one is returned, so
    an answer that leaves out one side entirely scores 0.
    """
    citations = _citation_list(record.citations)
    if not citations:
        return 0.0
    text = _norm_citation(answer)
    jurisdictions = _citation_jurisdictions(record.metadata.get("citation_jurisdictions"))
    # One group (key None) unless the citations span jurisdictions.
    groups: dict[str | None, list[bool]] = {}
    for citation in citations:
        c = _norm_citation(citation)
        pattern = re.escape(c)
        # An ASCII letter or digit at either edge must not run into a longer number or word.
        if c[:1].isascii() and c[:1].isalnum():
            pattern = r"(?<![a-z0-9])" + pattern
        if c[-1:].isascii() and c[-1:].isalnum():
            pattern += r"(?![a-z0-9]|\.[a-z0-9])"
        found = bool(re.search(pattern, text))
        groups.setdefault(jurisdictions.get(citation), []).append(found)
    return min(sum(hits) / len(hits) for hits in groups.values())


def grounding_score(record: Record, answer: str) -> float:
    """Recall of the reference's content words in the answer (0 to 1)."""
    # Content words: longer than three characters, or a kana/kanji token
    # (word_tokens splits Japanese into single characters).
    ref = {t for t in word_tokens(record.reference) if len(t) > 3 or t >= "\u3040"}
    if not ref:
        return 0.0
    got = {t for t in word_tokens(answer) if len(t) > 3 or t >= "\u3040"}
    return len(ref & got) / len(ref)


def verdict_score(record: Record, answer: str) -> float | None:
    """For compliance checks, 1 if the answer opens with the expected verdict.

    Explicit labels take precedence; records without labels keep Yes/No grading.
    Returns ``None`` for tasks without a verdict.
    """
    if record.task != "compliance_check":
        return None
    labels = record.metadata.get("labels")
    if labels:
        given = re.match(r"^\W*(\w+)", answer)
        expected_label = record.metadata.get("expected_label")
        return float(
            bool(given and expected_label in labels and given.group(1).lower() == expected_label)
        )
    expected = _YES_NO.match(record.reference)
    if not expected:
        return None
    given = _YES_NO.match(answer)
    if not given:
        return 0.0
    return 1.0 if given.group(1).lower() == expected.group(1).lower() else 0.0


def grade(record: Record, answer: str, *, verdict_gate: bool = False) -> Grade:
    """Score ``answer`` against ``record``.

    For compliance checks the verdict carries most of the weight. A wrong
    verdict caps the score at the citation and grounding share, and an answer
    that names no citation loses the citation share. For other tasks the
    verdict weight is spread over citation and grounding.

    With ``verdict_gate``, an answer whose verdict is wrong or missing scores 0
    whatever its citation and grounding. Those components are still reported,
    and tasks without a verdict are not affected.
    """
    answer = answer or ""
    citation = citation_score(record, answer)
    grounding = grounding_score(record, answer)
    verdict = verdict_score(record, answer)
    if verdict is None:
        total = WEIGHTS["citation"] + WEIGHTS["grounding"]
        score = (WEIGHTS["citation"] * citation + WEIGHTS["grounding"] * grounding) / total
    elif verdict_gate and verdict == 0:
        score = 0.0
    else:
        score = (
            WEIGHTS["verdict"] * verdict
            + WEIGHTS["citation"] * citation
            + WEIGHTS["grounding"] * grounding
        )
    return Grade(round(score, 6), round(citation, 6), round(grounding, 6), verdict)
