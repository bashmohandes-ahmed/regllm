"""Rubric-RL data for tinker-cookbook's ``recipes/rubric``.

The recipe reads JSONL with one ``RubricBasedDatapoint`` per line:
``{"convo": [...messages...], "rubric_items": [{"rubric_str",
"extraction_regex", "grader_output_format_instruction"}, ...]}``. A grader LLM
scores the policy's reply against each item, and the reward is the sum of
the item scores.

This route is LLM-judged, so its scores are not the deterministic regllm
score. Use it when you want a judge to weigh meaning and paraphrase. The rubric
items mirror the deterministic grader's components (verdict, citation and
grounding in the reference answer), so the two signals line up. Use
:mod:`regllm_tinker.env` for the deterministic reward.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from regllm.schema import Record

#: The cookbook's defaults for ``Rubric.extraction_regex`` and the format line.
EXTRACTION_REGEX = r"<score>(.*?)</score>"
FORMAT_INSTRUCTION = "Please output your score between 0 and 1 wrapped in <score> ... </score>"

_YES_NO = re.compile(r"^\W*(yes|no)\b", re.IGNORECASE)


def _item(text: str) -> dict[str, str]:
    return {
        "rubric_str": text,
        "extraction_regex": EXTRACTION_REGEX,
        "grader_output_format_instruction": FORMAT_INSTRUCTION,
    }


def rubric_items(record: Record) -> list[dict[str, str]]:
    """Rubric items for one record, built only from the record itself."""
    items = []
    verdict = _YES_NO.match(record.reference)
    if record.task == "compliance_check" and record.metadata.get("labels"):
        word = record.metadata["expected_label"]
        items.append(
            _item(
                f'Does the chatbot open its answer with the verdict "{word}"? '
                "Score 1 for the exact first word (ignoring case and punctuation), "
                "0 for any other label or none."
            )
        )
    elif record.task == "compliance_check" and verdict:
        word = verdict.group(1).capitalize()
        items.append(
            _item(
                f'Does the chatbot open its answer with the verdict "{word}"? '
                "Score 1 if it does, 0 if it opens with the opposite verdict or none."
            )
        )
    cites = "; ".join(record.citations)
    items.append(
        _item(
            f"Does the chatbot cite the governing provision(s) by citation: {cites}? "
            "Score the share of these citations it names, from 0 to 1."
        )
    )
    items.append(
        _item(
            "Is the chatbot's answer consistent with, and grounded in, this reference "
            f"answer?\n<reference>\n{record.reference}\n</reference>\n"
            "Score 1 if it states the same requirement without contradicting the reference "
            "or adding unsupported obligations, 0 if it contradicts or misses it, and "
            "partial credit in between."
        )
    )
    return items


def datapoint(record: Record) -> dict[str, Any]:
    """One ``RubricBasedDatapoint`` as a JSON-ready dict."""
    return {
        "convo": [dict(m) for m in record.messages],
        "rubric_items": rubric_items(record),
    }


def write_rubric_jsonl(records: Iterable[Record], path: str | Path) -> int:
    """Write rubric datapoints as JSONL; returns the number of lines written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(datapoint(record), ensure_ascii=False) + "\n")
            count += 1
    return count
