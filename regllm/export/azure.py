"""Azure AI Foundry (and other OpenAI-format services): SFT, DPO and RFT.

OpenAI closed its own self-serve fine-tuning API on 2026-12-15
(https://developers.openai.com/api/docs/deprecations). Azure AI Foundry keeps
the same data schemas and grader objects, so these files are written for
Foundry first; the ``openai-compatible-*`` aliases are for any other service
that accepts the OpenAI fine-tuning formats.

Docs (checked 2026-12-20):
* RFT: https://learn.microsoft.com/azure/foundry/openai/how-to/reinforcement-fine-tuning
* Models: https://learn.microsoft.com/azure/foundry/fine-tuning/overview
* Grader objects: https://developers.openai.com/api/docs/guides/graders
"""

from __future__ import annotations

import json

from regllm.export.base import (
    ExportContext,
    Target,
    chat_messages,
    citation_note,
    jurisdiction_fields,
    prompt_messages,
    require_rows,
    split_file_names,
    verdict_fields,
)
from regllm.export.grader_files import openai_python_grader_source, rubric
from regllm.export.preference import openai_dpo_row, write_pair_files

#: Grader model for the score_model alternative; change it to a model deployed
#: in your Foundry resource that can act as an RFT grader.
RUBRIC_GRADER_MODEL = "o3-mini"

EVAL_STEP = """## Evaluate

Deploy the tuned model, save its answers to the eval records as
`{"id": "<regllm_id>", "answer": "..."}` lines and run
`regllm eval predictions.jsonl --records records.jsonl`.
"""

_CLIENT = """```python
from openai import OpenAI

# Foundry resource endpoint; the key is under Keys and Endpoint in the portal.
client = OpenAI(base_url="https://<resource>.openai.azure.com/openai/v1/", api_key="<key>")
train = client.files.create(file=open("train.jsonl", "rb"), purpose="fine-tune")
valid = client.files.create(file=open("validation.jsonl", "rb"), purpose="fine-tune")
```"""


def write_sft(ctx: ExportContext) -> None:
    names = []
    for split, name in split_file_names(ctx, "train.jsonl", "validation.jsonl"):
        recs = ctx.records_for(split)
        ctx.write_jsonl(name, ({"messages": chat_messages(r)} for r in recs), recs)
        names.append(name)
    require_rows(ctx, "azure-foundry-sft", len(names))
    train = ctx.records_for("train")
    if train and len(train) < 10:
        ctx.warn(f"OpenAI-format fine-tuning needs at least 10 training examples; got {len(train)}")
    ctx.finish(
        f"""# Azure AI Foundry supervised fine-tuning (OpenAI chat format)

Files: {", ".join(f"`{n}`" for n in names)} — one
`{{"messages": [system, user, assistant]}}` object per line; the assistant turn is
the regllm reference answer. {citation_note()}

## Upload and train

{_CLIENT}

```python
job = client.fine_tuning.jobs.create(
    model="gpt-4.1-mini",  # any SFT-capable model in your region
    training_file=train.id,
    validation_file=valid.id,
)
print(job.id, job.status)
```

Portal: Build > Fine-tune > Supervised, then upload both files.

{EVAL_STEP}"""
    )


def write_dpo(ctx: ExportContext) -> None:
    names = write_pair_files(
        ctx, "azure-foundry-dpo", "train.jsonl", "validation.jsonl", openai_dpo_row
    )
    ctx.finish(
        f"""# Azure AI Foundry direct preference optimization (DPO)

Files: {", ".join(f"`{n}`" for n in names)} — one
`{{"input": {{"messages": [...]}}, "preferred_output": [...], "non_preferred_output": [...]}}`
object per line.

Rows come from compliance checks with a deterministic alternative. The preferred answer is the
regllm reference; the non-preferred answer is the same text with the verdict
replaced (for Yes/No, the record's twin question; for explicit labels, another allowed label), so both cite and quote
the same provision and differ only in the verdict. {citation_note()}

## Upload and train

{_CLIENT}

```python
job = client.fine_tuning.jobs.create(
    model="gpt-4.1-mini",  # a DPO-capable model in your region
    training_file=train.id,
    validation_file=valid.id,
    method={{"type": "dpo", "dpo": {{"hyperparameters": {{"beta": 0.1}}}}}},
)
```

{EVAL_STEP}"""
    )


def rft_row(record) -> dict:
    verdict = verdict_fields(record)
    context = (
        f"Allowed labels: {', '.join(verdict['labels'])}\n"
        f"Expected label: {verdict['expected_label']}\n"
        if verdict
        else ""
    )
    return {
        "messages": prompt_messages(record),
        "reference": record.reference,
        "citations": list(record.citations),
        "task": record.task,
        "regllm_id": record.id,
        "provenance": dict(record.provenance),
        "labels": [],
        "expected_label": "",
        **verdict,
        "verdict_context": context,
        **jurisdiction_fields(record),
    }


def python_grader(name: str = "regllm", verdict_gate: bool = False) -> dict:
    return {"type": "python", "name": name, "source": openai_python_grader_source(verdict_gate)}


def score_model_grader(model: str = RUBRIC_GRADER_MODEL, verdict_gate: bool = False) -> dict:
    return {
        "type": "score_model",
        "name": "regllm_rubric",
        "model": model,
        "range": [0, 1],
        "input": [
            {"role": "system", "content": rubric(verdict_gate)},
            {
                "role": "user",
                "content": (
                    "Task type: {{ item.task }}\nCitations: {{ item.citations }}\n"
                    "{{ item.verdict_context }}\n"
                    "Reference answer:\n{{ item.reference }}\n\n"
                    "Answer to grade:\n{{ sample.output_text }}"
                ),
            },
        ],
    }


def write_rft(ctx: ExportContext) -> None:
    names = []
    for split, name in split_file_names(ctx, "train.jsonl", "validation.jsonl"):
        recs = ctx.records_for(split)
        ctx.write_jsonl(name, (rft_row(r) for r in recs), recs)
        names.append(name)
    require_rows(ctx, "azure-foundry-rft", len(names))
    grader = python_grader(verdict_gate=ctx.verdict_gate)
    ctx.write_text("grader.json", json.dumps(grader, indent=2) + "\n")
    judged = score_model_grader(verdict_gate=ctx.verdict_gate)
    ctx.write_text("grader_score_model.json", json.dumps(judged, indent=2) + "\n")
    ctx.write_text("grader.py", grader["source"])
    ctx.finish(
        f"""# Azure AI Foundry reinforcement fine-tuning (RFT)

| File | What it is |
| --- | --- |
| {", ".join(f"`{n}`" for n in names)} | Prompt `messages` ending in the user turn (no assistant turn) plus `reference`, `citations`, `task`, `regllm_id` and `provenance`; graders read them as `item.*` |
| `grader.json` | `python` grader; its `source` embeds the regllm scoring core and returns the same score as `regllm.graders.grade` |
| `grader.py` | The same source as a file, to read or run locally |
| `grader_score_model.json` | Alternative LLM rubric grader (`score_model`); set `model` to a grader model you can use |
| `provenance.jsonl` | One line per row: file, line, citations, provenance hashes, source URLs |

The python grader returns a score in [0, 1]: 0.4 for the verdict (Yes/No or explicit-label
compliance checks), 0.3 for naming the citations and 0.3 for grounding in the
reference; tasks without a verdict split the weight between citation and
grounding. Python graders run without network access.

## Upload, validate the grader, train

{_CLIENT}

```python
import json
grader = json.load(open("grader.json"))
client.fine_tuning.alpha.graders.validate(grader=grader)  # catches errors before a paid job
job = client.fine_tuning.jobs.create(
    model="o4-mini",  # an RFT-capable model in your region
    training_file=train.id,
    validation_file=valid.id,
    extra_body={{"method": {{"type": "reinforcement", "reinforcement": {{"grader": grader}}}}}},
)
```

To use the rubric grader, load `grader_score_model.json` instead. Portal:
Build > Fine-tune > Reinforcement, upload both files and paste the grader JSON.
CLI: `azd ext install azure.ai.finetune`, then `azd ai finetuning init` and
`azd ai finetuning jobs submit -f job.yaml`.

{EVAL_STEP}"""
    )


TARGETS = [
    Target(
        "azure-foundry-sft",
        "azure-foundry",
        "Azure AI Foundry SFT: OpenAI chat JSONL",
        write_sft,
        aliases=("openai-compatible-sft",),
    ),
    Target(
        "azure-foundry-dpo",
        "azure-foundry",
        "Azure AI Foundry DPO: OpenAI preference JSONL from compliance-check pairs",
        write_dpo,
        aliases=("openai-compatible-dpo",),
    ),
    Target(
        "azure-foundry-rft",
        "azure-foundry",
        "Azure AI Foundry RFT: prompts + python grader (scoring core) + score_model rubric",
        write_rft,
        has_grader=True,
        aliases=("openai-compatible-rft", "azure-openai-rft"),
    ),
]
