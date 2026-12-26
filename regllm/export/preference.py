"""Deterministic preference pairs for DPO-style targets.

regllm never asks a model to write the losing answer. Preference rows are
built only from ``compliance_check`` records, whose reference opens with a
Yes/No verdict:

* ``chosen`` is the record's reference answer;
* ``rejected`` is the same answer with the verdict reversed, which is exactly
  the reference of the record's twin (the template emits a Yes item for the
  verbatim obligation and a No item for the flipped one, both quoting the same
  source sentence). For a Yes reference ``"Yes. <cit> states: <quote>"`` the
  rejected answer is ``"No. The statement reverses the requirement. <cit>
  states: <quote>"`` and vice versa.

Both answers cite the same provision and quote the same text, so the only
difference the model can learn from is the verdict. Records of other tasks
have no deterministic wrong answer and are skipped (the export reports how
many). Explicit-label checks replace the first label in the reference with
the first different allowed label, when one exists.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from regllm.graders import _YES_NO
from regllm.schema import Record

REVERSAL = "The statement reverses the requirement."
# Punctuation that belongs to the verdict: "Yes.", "No,", "No:", "Yes - ", "Yes\u2014". A hyphen
# only counts before a space, so "-5" keeps its sign.
_PUNCTUATION = ".,:;!"
_AFTER = re.compile(rf"^[{_PUNCTUATION}]*\s*(?:(?:[\u2013\u2014]|-+(?=\s))\s*)?")
_LEADING_REVERSAL = re.compile(r"^" + re.escape(REVERSAL) + r"\s*", re.IGNORECASE)
_CLOSERS = {
    "*": "*",
    "`": "`",
    '"': '"',
    "'": "'",
    "“": "”",
    "‘": "’",
    "(": ")",
    "[": "]",
}


@dataclass(frozen=True)
class PreferencePair:
    record: Record
    chosen: str
    rejected: str


def reverse_verdict(reference: str) -> str | None:
    """The reference with its Yes/No verdict reversed; ``None`` without a verdict.

    Wrappers and punctuation belonging to the old verdict go with it:
    ``"No, the firm ..."`` becomes ``"Yes. the firm ..."``.
    """
    verdict = _YES_NO.match(reference)
    if verdict is None:
        return None

    rest = reference[verdict.end() :]
    # Remove only matching closing markers attached to the verdict, so markers
    # opening the explanation (e.g. "Yes. **Required**") stay in the answer.
    after_punctuation = rest.lstrip(_PUNCTUATION)
    for opener in reversed(reference[: verdict.start(1)].rstrip()):
        closer = _CLOSERS.get(opener)
        if closer is None or not after_punctuation.startswith(closer):
            break
        after_punctuation = rest = after_punctuation[1:]

    rest = _AFTER.sub("", rest, count=1)
    if verdict.group(1).lower() == "yes":
        return f"No. {REVERSAL} " + rest
    return "Yes. " + _LEADING_REVERSAL.sub("", rest, count=1)


def _wrong_label(record: Record) -> str | None:
    labels = record.metadata["labels"]
    expected = record.metadata["expected_label"]
    match = re.match(r"^\W*(\w+)", record.reference)
    alternative = next((label for label in labels if label != expected), None)
    if not match or match.group(1).lower() != expected or alternative is None:
        return None
    original = match.group(1)
    if original.isupper():
        alternative = alternative.upper()
    elif original.istitle():
        alternative = alternative.capitalize()
    start, end = match.span(1)
    return record.reference[:start] + alternative + record.reference[end:]


def preference_pairs(records: list[Record]) -> tuple[list[PreferencePair], int]:
    """Pairs for every compliance check with a verdict, and the number skipped."""
    pairs = []
    skipped = 0
    for r in records:
        rejected = None
        if r.task == "compliance_check":
            rejected = _wrong_label(r) if r.metadata.get("labels") else reverse_verdict(r.reference)
        if rejected is None:
            skipped += 1
            continue
        pairs.append(PreferencePair(r, r.reference, rejected))
    return pairs, skipped


def openai_dpo_row(pair: PreferencePair) -> dict:
    """OpenAI-style preference row (Azure Foundry DPO, Together DPO)."""
    return {
        "input": {"messages": [dict(m) for m in pair.record.messages]},
        "preferred_output": [{"role": "assistant", "content": pair.chosen}],
        "non_preferred_output": [{"role": "assistant", "content": pair.rejected}],
    }


def write_pair_files(
    ctx, target: str, train_name: str, eval_name: str, row_fn, required: bool = True
) -> list[str]:
    """Write preference rows per split; returns the file names written.

    With ``required=False`` an export without any verdict records writes no
    preference files and warns instead of failing.
    """
    from regllm.export.base import require_rows

    names = []
    total_skipped = 0
    for split, name in (("train", train_name), ("eval", eval_name)):
        pairs, skipped = preference_pairs(ctx.records_for(split))
        total_skipped += skipped
        if pairs:
            ctx.write_jsonl(name, (row_fn(p) for p in pairs), [p.record for p in pairs])
            names.append(name)
    if required:
        require_rows(ctx, target, len(names))
    elif not names:
        ctx.warn(
            f"{target}: no compliance checks with a deterministic rejected answer, so no preference files written"
        )
        return names
    if total_skipped:
        ctx.warn(
            f"{target}: {total_skipped} records without a reversible verdict have no "
            "deterministic rejected answer and were skipped"
        )
    return names
