"""Shared, dependency-free helpers for the RL environment integrations.

Every integration under ``integrations/`` (verifiers, Tinker, NeMo Gym,
OpenPipe ART, Eval Protocol, AWS Nova Forge) turns records into its own row
format and turns a model's reply back into a score. This module holds the
parts they share so that:

* every row carries the record's citations and enough data to rebuild the
  record, and
* every reward is computed by :func:`regllm.graders.grade` and nothing else.

Nothing here imports a training library; the integrations do that themselves.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from regllm.graders import grade
from regllm.pipeline import RECORDS_FILE
from regllm.schema import SPLITS, Record, read_records

#: Split names accepted by :func:`load_split`; ``"all"`` keeps every record.
SPLIT_CHOICES = (*SPLITS, "all")

#: Names of the per-answer metrics, in a stable order. ``score`` is the reward.
METRIC_NAMES = ("score", "citation", "grounding", "verdict")


def records_file(path: str | Path) -> Path:
    """Resolve a build output directory or a records file to the records file."""
    path = Path(path)
    return path / RECORDS_FILE if path.is_dir() else path


def load_split(path: str | Path, split: str = "train") -> list[Record]:
    """Read records from ``path`` and keep those in ``split``.

    ``path`` may be a ``regllm build`` output directory or a records JSONL file.
    ``split`` is ``"train"``, ``"eval"`` or ``"all"``.
    """
    if split not in SPLIT_CHOICES:
        raise ValueError(f"split must be one of {SPLIT_CHOICES}, got {split!r}")
    file = records_file(path)
    if not file.is_file():
        raise FileNotFoundError(f"records file not found: {file}")
    records = read_records(file)
    if split == "all":
        return records
    return [r for r in records if r.split == split]


def record_json(record: Record) -> str:
    """Serialise a record to a compact JSON string (safe to store in any column)."""
    return json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True)


def record_from_json(data: str | Mapping[str, Any]) -> Record:
    """Rebuild a record from :func:`record_json` output or a record dict."""
    if isinstance(data, str):
        data = json.loads(data)
    return Record.from_dict(dict(data))


def record_info(record: Record) -> dict[str, Any]:
    """Metadata carried next to a prompt so a reward can find its record.

    The shape is the same for every row (Arrow-friendly): ``citations`` is a
    list of strings and the full record, provenance hashes included, is a JSON
    string under ``record``.
    """
    return {
        "record_id": record.id,
        "task": record.task,
        "split": record.split,
        "citations": list(record.citations),
        "record": record_json(record),
    }


def record_to_row(record: Record) -> dict[str, Any]:
    """Map a record to a ``question`` / ``answer`` / ``info`` row.

    ``prompt`` holds the full chat prompt (system and user turns) so that
    environments which accept a prompt column use the record's own wording;
    ``question`` is the final user turn for those that do not.
    """
    return {
        "prompt": [dict(m) for m in record.messages],
        "question": record.prompt,
        "answer": record.reference,
        "task": record.task,
        "info": record_info(record),
    }


def response_text(completion: Any) -> str:
    """Extract the answer text from the shapes trainers hand to reward code.

    Accepts a plain string, a list of chat messages (dicts or objects with
    ``role`` / ``content``; the last assistant turn wins), a single message, or
    an OpenAI-style choice with ``.message.content``.
    """
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Mapping):
        return _content_text(completion.get("content"))
    message = getattr(completion, "message", None)
    if message is not None:
        return _content_text(getattr(message, "content", None))
    if isinstance(completion, Iterable):
        items = list(completion)
        for item in reversed(items):
            role = item.get("role") if isinstance(item, Mapping) else getattr(item, "role", None)
            if role == "assistant":
                return response_text(item)
        return response_text(items[-1]) if items else ""
    return _content_text(getattr(completion, "content", None))


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        # A single content part. A dict is iterable too, so the loop below would join its keys.
        return str(content.get("text") or "")
    if isinstance(content, Iterable):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping):
                parts.append(str(part.get("text") or ""))
            else:
                parts.append(str(getattr(part, "text", "") or ""))
        return "".join(parts)
    return str(content)


def score_metrics(record: Record, answer: str) -> dict[str, float]:
    """Score ``answer`` with :func:`regllm.graders.grade` as a flat float dict.

    ``score`` is the reward. ``verdict`` is ``1.0`` or ``0.0`` for labelled or Yes/No
    compliance checks and ``0.0`` when the task has no verdict; read it
    together with the task type.
    """
    g = grade(record, answer)
    return {
        "score": g.score,
        "citation": g.citation,
        "grounding": g.grounding,
        "verdict": 0.0 if g.verdict is None else g.verdict,
    }


class RecordIndex:
    """Look up the record behind a reward call.

    Trainers pass rows back to reward code in different ways: some keep the
    ``info`` column, some keep only the prompt. The index resolves, in order,
    the full record JSON in ``info``, then the record id, then the prompt text.
    """

    def __init__(self, records: Iterable[Record]):
        self.by_id: dict[str, Record] = {}
        self.by_prompt: dict[str, Record] = {}
        for record in records:
            self.by_id[record.id] = record
            self.by_prompt.setdefault(record.prompt.strip(), record)

    def __len__(self) -> int:
        return len(self.by_id)

    def resolve(self, info: Any = None, prompt: Any = None) -> Record:
        if isinstance(info, str):
            try:
                info = json.loads(info)
            except json.JSONDecodeError:
                info = None
        if isinstance(info, Mapping):
            if info.get("record"):
                return record_from_json(info["record"])
            rid = info.get("record_id")
            if rid in self.by_id:
                return self.by_id[rid]
        text = _prompt_text(prompt).strip()
        if text in self.by_prompt:
            return self.by_prompt[text]
        raise KeyError("cannot find the regllm record for this rollout (no info, id or prompt)")


def _prompt_text(prompt: Any) -> str:
    if prompt is None:
        return ""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, Mapping):
        return response_text(prompt) if prompt.get("role") == "user" else ""
    if isinstance(prompt, Iterable):
        items = list(prompt)
        for item in reversed(items):
            role = item.get("role") if isinstance(item, Mapping) else getattr(item, "role", None)
            if role == "user":
                return response_text(item)
    return ""
