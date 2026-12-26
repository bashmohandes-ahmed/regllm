"""Heuristic checks on generated records.

These are cheap, rule-based filters, not a measure of legal correctness. They
catch structural problems (missing citations, stale provenance, placeholder
text, answers that drift away from the source) so that obviously bad rows never
reach a training or evaluation set.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial

from regllm.errors import SchemaError
from regllm.schema import Provision, Record
from regllm.text import word_tokens

PLACEHOLDER_RE = re.compile(
    r"\[[^\]]*\b(?:detailed|placeholder|insert|todo|tbd|step \d+|description|explanation|"
    r"answer|analysis|example|scenario|comparison|how to)\b[^\]]*\]"
    r"|\bTODO\b|\bTBD\b|lorem ipsum|(?:\.\.\.|…)\s*$",
    re.IGNORECASE,
)

#: Minimum share of reference-answer words that must appear in the cited source
#: text, per generator kind. Template answers quote the source, so they are held
#: to a higher bar. People cite facts of a case that the source does not hold, so
#: 0 (no minimum) is the default for human answers.
GROUNDING_THRESHOLD = {"template": 0.6, "llm": 0.3, "human": 0.0}

_BOILERPLATE = {
    "cfr",
    "states",
    "defines",
    "it",
    "as",
    "follows",
    "the",
    "yes",
    "no",
    "statement",
    "reverses",
    "requirement",
    "requires",
    "provides",
    "following",
}


@dataclass
class CheckFailure:
    check: str
    detail: str


@dataclass
class CheckReport:
    """Outcome of running every heuristic check over a set of records."""

    passed: list[Record] = field(default_factory=list)
    failed: list[tuple[Record, list[CheckFailure]]] = field(default_factory=list)
    #: Minimum grounding share applied to each generator kind; empty if the
    #: grounding check did not run.
    grounding_thresholds: dict[str, float] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.passed) + len(self.failed)

    def failure_counts(self) -> Counter[str]:
        return Counter(f.check for _, fails in self.failed for f in fails)


Check = Callable[[Record, Mapping[str, Provision]], "str | None"]


def check_schema(record: Record, provisions: Mapping[str, Provision]) -> str | None:
    try:
        record.validate()
    except SchemaError as exc:
        return str(exc)
    return None


def check_citations_known(record: Record, provisions: Mapping[str, Provision]) -> str | None:
    if not provisions:
        return None
    unknown = [c for c in record.citations if c not in provisions]
    return f"cites unknown provision(s): {unknown}" if unknown else None


def check_provenance(record: Record, provisions: Mapping[str, Provision]) -> str | None:
    stale = [
        c
        for c in record.citations
        if c in provisions and provisions[c].content_hash != record.provenance.get(c)
    ]
    return f"source text changed since generation for: {stale}" if stale else None


def check_no_placeholders(record: Record, provisions: Mapping[str, Provision]) -> str | None:
    for text in [record.reference, *(m["content"] for m in record.messages)]:
        match = PLACEHOLDER_RE.search(text)
        if match:
            return f"placeholder text {match.group(0)!r}"
    return None


def check_min_length(record: Record, provisions: Mapping[str, Provision]) -> str | None:
    if len(word_tokens(record.prompt)) < 4:
        return "prompt is too short"
    if len(word_tokens(record.reference)) < 3:
        return "reference answer is too short"
    return None


def resolve_grounding_thresholds(
    overrides: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """:data:`GROUNDING_THRESHOLD` with *overrides* applied, after validating them."""
    thresholds = dict(GROUNDING_THRESHOLD)
    for kind, value in (overrides or {}).items():
        if kind not in GROUNDING_THRESHOLD:
            raise ValueError(
                f"grounding threshold kind must be one of {', '.join(GROUNDING_THRESHOLD)}; "
                f"got {kind!r}"
            )
        # The range test also rejects NaN, which compares false to everything.
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(
                f"grounding threshold for {kind} must be a number from 0 to 1, got {value!r}"
            )
        thresholds[kind] = float(value)
    return thresholds


def check_grounded(
    record: Record,
    provisions: Mapping[str, Provision],
    thresholds: Mapping[str, float] = GROUNDING_THRESHOLD,
) -> str | None:
    sources = [provisions[c].text or "" for c in record.citations if c in provisions]
    if not sources:
        return None
    source_words = set(word_tokens(" ".join(sources)))
    citation_words = set(word_tokens(" ".join(record.citations)))
    words = [
        w
        for w in word_tokens(record.reference)
        if w not in _BOILERPLATE and w not in citation_words
    ]
    for c in record.citations:
        title = provisions[c].title if c in provisions else ""
        title_words = set(word_tokens(title))
        words = [w for w in words if w not in title_words]
    if not words:
        return None
    share = sum(w in source_words for w in words) / len(words)
    # "llm:<model>" and "human:<role>" share the threshold of their kind. Any
    # other value fails the schema check and is held to the llm bar here.
    kind = record.generator.partition(":")[0]
    threshold = thresholds.get(kind, thresholds["llm"])
    if share < threshold:
        return f"only {share:.0%} of answer words appear in the source (need {threshold:.0%})"
    return None


DEFAULT_CHECKS: dict[str, Check] = {
    "schema": check_schema,
    "citations_known": check_citations_known,
    "provenance": check_provenance,
    "no_placeholders": check_no_placeholders,
    "min_length": check_min_length,
    "grounded": check_grounded,
}


def run_checks(
    records: Iterable[Record],
    provisions: Iterable[Provision] = (),
    checks: Mapping[str, Check] | None = None,
    *,
    grounding_thresholds: Mapping[str, float] | None = None,
) -> CheckReport:
    """Run heuristic checks; records with any failure are moved to ``failed``.

    ``grounding_thresholds`` overrides :data:`GROUNDING_THRESHOLD` for the
    generator kinds it names.
    """
    by_id = {p.citation: p for p in provisions}
    checks = checks or DEFAULT_CHECKS
    thresholds = resolve_grounding_thresholds(grounding_thresholds)
    report = CheckReport()
    if check_grounded in checks.values():
        report.grounding_thresholds = thresholds
        grounded = partial(check_grounded, thresholds=thresholds)
        checks = {n: grounded if c is check_grounded else c for n, c in checks.items()}
    for record in records:
        fails = []
        for name, check in checks.items():
            detail = check(record, by_id)
            if detail:
                fails.append(CheckFailure(name, detail))
        if fails:
            report.failed.append((record, fails))
        else:
            report.passed.append(record)
    return report
