"""Generate a self-contained copy of the scoring core for platform graders.

Hosted graders (the OpenAI/Azure ``python`` grader, the Bedrock grader Lambda,
the TRL reward file, the MLflow scorer, the Fireworks evaluator) run where
regllm is not installed. Each of them embeds the source produced here, which is
assembled at export time from the live :mod:`regllm.graders` and
:mod:`regllm.text` functions with :func:`inspect.getsource`. The copy therefore
cannot drift from the real scoring core; the parity tests run the embedded
copy against :func:`regllm.graders.grade` on real records.

The generated module exposes one entry point::

    score(task, reference, citations, answer, labels=None, expected_label=None,
          citation_jurisdictions=None) -> dict
        # {"score", "citation", "grounding", "verdict"}

Its ``VERDICT_GATE`` constant is the ``verdict_gate`` setting it passes to ``grade``.
"""

from __future__ import annotations

import inspect
import sys
import textwrap
import types

from regllm import graders, text

_HEADER = """\
# --- regllm scoring core (generated from regllm.graders; do not edit) ---
# Deterministic: no network, no model, standard library only.
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
"""

_RECORD_SHIM = '''\
class Record:
    """The record fields the scoring core reads."""

    def __init__(
        self,
        task,
        reference,
        citations,
        labels=None,
        expected_label=None,
        citation_jurisdictions=None,
    ):
        self.task = task
        self.reference = reference or ""
        self.citations = citations
        self.metadata = {
            "labels": labels,
            "expected_label": expected_label,
            "citation_jurisdictions": citation_jurisdictions,
        }
'''

_ENTRY = '''\
# Bound here so that a platform entry point named ``grade`` (the OpenAI python
# grader convention) can be defined below without shadowing the scoring core.
_regllm_grade = grade


def score(
    task,
    reference,
    citations,
    answer,
    labels=None,
    expected_label=None,
    citation_jurisdictions=None,
):
    """Score ``answer`` exactly as ``regllm.graders.grade`` does; returns a dict."""
    record = Record(
        task, reference, citations, labels, expected_label, citation_jurisdictions
    )
    return _regllm_grade(record, answer or "", verdict_gate=VERDICT_GATE).to_dict()
# --- end of regllm scoring core ---
'''


def scoring_core_source(verdict_gate: bool = False) -> str:
    """Return the scoring core as standalone Python source (standard library only).

    ``verdict_gate`` fixes the setting that the generated ``score`` uses.
    """
    parts = [
        _HEADER,
        f"WEIGHTS = {graders.WEIGHTS!r}",
        "# True: a wrong or missing verdict scores 0 (regllm export --verdict-gate).\n"
        f"VERDICT_GATE = {bool(verdict_gate)}",
        f"_YES_NO = re.compile({graders._YES_NO.pattern!r}, {int(graders._YES_NO.flags)})",
        "",
        _RECORD_SHIM,
    ]
    for obj in (
        text.word_tokens,
        graders.Grade,
        graders._norm_citation,
        graders._citation_list,
        graders._citation_jurisdictions,
        graders.citation_score,
        graders.grounding_score,
        graders.verdict_score,
        graders.grade,
    ):
        parts.append(textwrap.dedent(inspect.getsource(obj)))
    parts.append(_ENTRY)
    return "\n\n\n".join(p.rstrip("\n") for p in parts) + "\n"


def load_module(source: str, name: str = "regllm_generated") -> types.ModuleType:
    """Execute generated source as a module (used to test generated grader files).

    The module is registered in :data:`sys.modules` while it executes, because
    :mod:`dataclasses` looks its defining module up there.
    """
    module = types.ModuleType(name)
    module.__file__ = f"<{name}>"
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module
