"""Shared pieces for every exporter: targets, split handling and file helpers.

An exporter is a function that takes an :class:`ExportContext` and writes the
files one fine-tuning service expects into ``ctx.out_dir``. Three rules hold
for every target:

* Split rule: train records only ever go to train files and eval records only
  to eval / validation files. ``--split`` narrows what is written; it never
  moves a record across splits.
* Traceability: citations and provenance hashes travel with every row, inside
  the row where the format allows extra fields, and always in the
  ``provenance.jsonl`` sidecar (one line per written row, with file and line).
* Every output directory gets a ``README.md`` with the upload and training
  steps for that service.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from regllm.errors import RegllmError
from regllm.graders import _citation_jurisdictions
from regllm.schema import Record

EXPORT_SPLITS = ("train", "eval", "all")
PROVENANCE_FILE = "provenance.jsonl"

VERDICT_GATE_README = """## Verdict gate

This export was written with `--verdict-gate`. For compliance checks with a verdict, the
grader scores an answer with a wrong or missing verdict as 0, whatever its
citation and grounding. Other tasks are not affected. Pass `--verdict-gate` to
`regllm eval` too, so that its scores match this grader.
"""


class ExportError(RegllmError):
    """An export cannot produce a valid upload for the target service."""


@dataclass
class ExportContext:
    records: list[Record]
    out_dir: Path
    split: str = "all"
    #: Write files even when a service's documented record limits are not met.
    ignore_limits: bool = False
    #: Generated graders score a wrong verdict as 0.
    verdict_gate: bool = False
    written: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    _provenance: list[dict[str, Any]] = field(default_factory=list)

    def records_for(self, split: str) -> list[Record]:
        """Records of one split, or ``[]`` if ``--split`` excludes it."""
        if split not in ("train", "eval"):
            raise ValueError(f"unknown split {split!r}")
        if self.split not in ("all", split):
            return []
        return [r for r in self.records if r.split == split]

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"regllm: warning: {message}", file=sys.stderr)

    def check_limits(
        self, service: str, count: int, minimum: int | None, maximum: int | None, what: str
    ) -> None:
        """Fail (or warn with ``ignore_limits``) outside a service's record limits."""
        problem = None
        if minimum is not None and count < minimum:
            problem = f"{service} needs at least {minimum} {what}; this export has {count}"
        elif maximum is not None and count > maximum:
            problem = f"{service} accepts at most {maximum} {what}; this export has {count}"
        if problem is None:
            return
        if not self.ignore_limits:
            raise ExportError(
                f"{problem}. Build more records (or fewer), or pass --ignore-limits to "
                "write the files anyway (the service will reject the upload)."
            )
        self.warn(problem)

    def write_jsonl(
        self,
        name: str,
        rows: Iterable[dict[str, Any]],
        records: Sequence[Record | None] | None = None,
    ) -> Path:
        """Write JSONL rows; ``records`` (aligned with rows) feeds the provenance sidecar."""
        path = self.out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(rows)
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False))
                fh.write("\n")
        if records is not None:
            if len(records) != len(rows):
                raise ValueError("records must be aligned with rows")
            for line, rec in enumerate(records, start=1):
                if rec is not None:
                    self.add_provenance(name, line, rec)
        self.written.append(path)
        return path

    def write_text(self, name: str, content: str) -> Path:
        path = self.out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        self.written.append(path)
        return path

    def add_provenance(self, file: str, line: int, record: Record, **extra: Any) -> None:
        self._provenance.append({"file": file, "line": line, **provenance_fields(record), **extra})

    def finish(self, readme: str) -> None:
        if self._provenance:
            self.write_jsonl(PROVENANCE_FILE, self._provenance)
        if self.verdict_gate:
            readme = readme.rstrip() + "\n\n" + VERDICT_GATE_README
        self.write_text("README.md", readme.rstrip() + "\n")


@dataclass(frozen=True)
class Target:
    name: str
    family: str
    summary: str
    write: Callable[[ExportContext], None]
    aliases: tuple[str, ...] = ()
    #: Whether the target writes a regllm grader, so grader options apply to it.
    has_grader: bool = False


# ----------------------------------------------------------------- row helpers


def provenance_fields(record: Record) -> dict[str, Any]:
    """Traceability fields carried with every exported row."""
    raw_urls = record.metadata.get("source_urls", [])
    source_urls = [raw_urls] if isinstance(raw_urls, str) else list(raw_urls or [])
    return {
        "regllm_id": record.id,
        "task": record.task,
        "split": record.split,
        "citations": list(record.citations),
        "provenance": dict(record.provenance),
        "source_urls": source_urls,
    }


def prompt_messages(record: Record) -> list[dict[str, str]]:
    return [dict(m) for m in record.messages]


def verdict_fields(record: Record) -> dict:
    """Optional explicit verdict metadata suitable for grader rows."""
    if record.task != "compliance_check" or "labels" not in record.metadata:
        return {}
    return {key: record.metadata[key] for key in ("labels", "expected_label")}


def jurisdiction_fields(record: Record) -> dict:
    """``citation_jurisdictions`` for grader rows; empty unless citations span jurisdictions."""
    jurisdictions = _citation_jurisdictions(record.metadata.get("citation_jurisdictions"))
    return {"citation_jurisdictions": jurisdictions} if jurisdictions else {}


def chat_messages(record: Record) -> list[dict[str, str]]:
    """Prompt turns plus the reference answer as the assistant turn."""
    return prompt_messages(record) + [{"role": "assistant", "content": record.reference}]


def system_text(record: Record) -> str | None:
    texts = [m["content"] for m in record.messages if m["role"] == "system"]
    return "\n\n".join(texts) if texts else None


def non_system(record: Record) -> list[dict[str, str]]:
    return [dict(m) for m in record.messages if m["role"] != "system"]


def flat_prompt(record: Record) -> str:
    """The whole prompt as one string, for prompt/completion formats."""
    parts = [m["content"] for m in record.messages]
    return "\n\n".join(parts)


def split_file_names(ctx: ExportContext, train: str, eval_: str) -> list[tuple[str, str]]:
    """``(split, file name)`` pairs to write, in order, skipping empty splits."""
    out = []
    for split, name in (("train", train), ("eval", eval_)):
        if ctx.records_for(split):
            out.append((split, name))
    return out


def require_rows(ctx: ExportContext, target: str, count: int) -> None:
    if count == 0:
        raise ExportError(
            f"{target}: nothing to export for --split {ctx.split} "
            f"({len(ctx.records)} input records)"
        )


def citation_note() -> str:
    return (
        "Every row is traceable: `provenance.jsonl` has one line per exported row "
        "(file, line, regllm id, citations, provenance hashes and source URLs)."
    )
