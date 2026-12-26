"""``regllm-tinker export``: write Tinker-ready JSONL from ``regllm build`` output.

Writes four files into ``--out``:

* ``sft_train.jsonl`` / ``sft_eval.jsonl``: conversations for
  ``FromConversationFileBuilder``
* ``rubric_train.jsonl`` / ``rubric_test.jsonl``: ``{convo, rubric_items}`` rows for
  ``tinker_cookbook.recipes.rubric.train``
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from regllm.environments import load_split
from regllm.errors import RegllmError
from regllm_tinker.rubric import write_rubric_jsonl
from regllm_tinker.sft import write_conversations


def export(records_path: str | Path, out: str | Path) -> dict[str, int]:
    out = Path(out)
    train = load_split(records_path, "train")
    evals = load_split(records_path, "eval")
    return {
        "sft_train.jsonl": write_conversations(train, out / "sft_train.jsonl"),
        "sft_eval.jsonl": write_conversations(evals, out / "sft_eval.jsonl"),
        "rubric_train.jsonl": write_rubric_jsonl(train, out / "rubric_train.jsonl"),
        "rubric_test.jsonl": write_rubric_jsonl(evals, out / "rubric_test.jsonl"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="regllm-tinker")
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="write SFT and rubric JSONL for tinker-cookbook")
    e.add_argument("records", help="regllm build output directory or records.jsonl")
    e.add_argument("-o", "--out", required=True, help="output directory")
    args = parser.parse_args(argv)
    try:
        counts = export(args.records, args.out)
    except (RegllmError, ValueError, OSError) as exc:
        print(f"regllm-tinker: error: {exc}", file=sys.stderr)
        return 1
    for name, n in counts.items():
        print(f"{name}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
