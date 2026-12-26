"""Google Vertex AI (Gemini) targets: supervised, preference and reinforcement tuning.

Docs (checked 2026-12-20):
* SFT data: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning-prepare
* SFT job: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-use-supervised-tuning
* Preference data: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-preference-tuning-prepare
* Preference job: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-use-preference-tuning
* RLFT (pre-GA): https://docs.cloud.google.com/gemini/platform/models/capabilities/tuning/reinforcement-tuning
* RLFT rewards: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/reinforcement-tuning/reinforcement-tuning-job/reward-functions
"""

from __future__ import annotations

import json

from regllm.export.base import (
    ExportContext,
    Target,
    citation_note,
    jurisdiction_fields,
    non_system,
    require_rows,
    split_file_names,
    system_text,
    verdict_fields,
)
from regllm.export.grader_files import vertex_cloud_run_source, vertex_evaluate_source
from regllm.export.preference import write_pair_files

EVAL_STEP = """## Evaluate

Call the tuned endpoint on the eval records, save its answers as
`{"id": "<regllm_id>", "answer": "..."}` lines and run
`regllm eval predictions.jsonl --records records.jsonl`.
"""


def _contents(record) -> list[dict]:
    return [
        {"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
        for m in non_system(record)
    ]


def _system(record) -> dict | None:
    text = system_text(record)
    return {"parts": [{"text": text}]} if text else None


def sft_row(record) -> dict:
    row: dict = {}
    if _system(record):
        row["systemInstruction"] = _system(record)
    row["contents"] = _contents(record) + [{"role": "model", "parts": [{"text": record.reference}]}]
    return row


def preference_row(pair) -> dict:
    row: dict = {}
    if _system(pair.record):
        # The preference format documents snake_case here, unlike SFT.
        row["system_instruction"] = _system(pair.record)
    row["contents"] = _contents(pair.record)
    row["completions"] = [
        {"score": 1, "completion": {"role": "model", "parts": [{"text": pair.chosen}]}},
        {"score": 0, "completion": {"role": "model", "parts": [{"text": pair.rejected}]}},
    ]
    return row


def rlft_row(record) -> dict:
    row: dict = {}
    if _system(record):
        row["systemInstruction"] = _system(record)
    row["contents"] = _contents(record)
    row["references"] = {
        "reference": record.reference,
        "citations": json.dumps(list(record.citations)),
        "task": record.task,
        "regllm_id": record.id,
    }
    labels = verdict_fields(record)
    if labels:
        row["references"].update(
            labels=json.dumps(labels["labels"]), expected_label=labels["expected_label"]
        )
    # JSON-encoded, like citations: the references map holds strings only.
    row["references"].update({k: json.dumps(v) for k, v in jurisdiction_fields(record).items()})
    return row


_SDK = """```bash
gcloud storage cp {files} gs://<bucket>/regllm/
pip install google-genai
```"""


def write_sft(ctx: ExportContext) -> None:
    names = []
    for split, name in split_file_names(ctx, "train.jsonl", "validation.jsonl"):
        recs = ctx.records_for(split)
        ctx.write_jsonl(name, (sft_row(r) for r in recs), recs)
        names.append(name)
    require_rows(ctx, "vertex-gemini", len(names))
    ctx.finish(
        f"""# Vertex AI Gemini supervised tuning

Files: {", ".join(f"`{n}`" for n in names)} — one
`{{"systemInstruction": {{"parts": [...]}}, "contents": [user, model]}}` object per
line; the model turn is the regllm reference. {citation_note()}

## Upload and train

{_SDK.format(files=" ".join(names))}

```python
from google import genai
from google.genai import types

client = genai.Client(vertexai=True, project="<project>", location="us-central1")
job = client.tunings.tune(
    base_model="gemini-2.5-flash",  # any tunable Gemini model in your region
    training_dataset=types.TuningDataset(gcs_uri="gs://<bucket>/regllm/train.jsonl"),
    config=types.CreateTuningJobConfig(
        tuned_model_display_name="regllm-gemini",
        validation_dataset=types.TuningValidationDataset(
            gcs_uri="gs://<bucket>/regllm/validation.jsonl"
        ),
    ),
)
print(job.name, job.state)
```

Console: Vertex AI > Tuning > Create tuned model > Supervised.

{EVAL_STEP}"""
    )


def write_preference(ctx: ExportContext) -> None:
    names = write_pair_files(
        ctx, "vertex-gemini-preference", "train.jsonl", "validation.jsonl", preference_row
    )
    ctx.finish(
        f"""# Vertex AI Gemini preference tuning

Files: {", ".join(f"`{n}`" for n in names)} — `{{"system_instruction", "contents"
(ending in the user turn), "completions": [{{"score": 1, ...}}, {{"score": 0, ...}}]}}`.

Pairs come from compliance checks with a deterministic alternative: the preferred completion
(score 1) is the regllm reference, the other (score 0) is the same answer with
the verdict reversed (Yes/No) or replaced by a different allowed label. {citation_note()}

## Upload and train

{_SDK.format(files=" ".join(names))}

```python
from google import genai
from google.genai import types

client = genai.Client(vertexai=True, project="<project>", location="us-central1")
job = client.tunings.tune(
    base_model="gemini-2.5-flash",
    training_dataset=types.TuningDataset(gcs_uri="gs://<bucket>/regllm/train.jsonl"),
    config=types.CreateTuningJobConfig(
        method="PREFERENCE_TUNING",
        tuned_model_display_name="regllm-gemini-pref",
        validation_dataset=types.TuningValidationDataset(
            gcs_uri="gs://<bucket>/regllm/validation.jsonl"
        ),
    ),
)
```

REST alternative: `POST .../tuningJobs` with `preferenceOptimizationSpec`
(`trainingDatasetUri`, `validationDatasetUri`, `hyperParameters.beta`).

{EVAL_STEP}"""
    )


def write_rlft(ctx: ExportContext) -> None:
    names = []
    for split, name in split_file_names(ctx, "train.jsonl", "validation.jsonl"):
        recs = ctx.records_for(split)
        ctx.write_jsonl(name, (rlft_row(r) for r in recs), recs)
        names.append(name)
    require_rows(ctx, "vertex-gemini-rlft", len(names))
    ctx.write_text("reward.py", vertex_evaluate_source(ctx.verdict_gate))
    ctx.write_text("cloud_run/main.py", vertex_cloud_run_source(ctx.verdict_gate))
    ctx.write_text("cloud_run/requirements.txt", "# standard library only\n")
    ctx.write_text("cloud_run/Procfile", "web: python main.py\n")
    ctx.finish(
        f"""# Vertex AI Gemini reinforcement fine-tuning (RLFT, pre-GA)

RLFT is a pre-GA Google feature (checked 2026-12-20: Gemini 3.5 Flash and
3.1 Flash-Lite). Its job API may change; regllm's files follow the documented
data and reward contracts.

| File | What it is |
| --- | --- |
| {", ".join(f"`{n}`" for n in names)} | `systemInstruction`, `contents` (ending in the user turn) and a `references` map with `reference`, `citations` (JSON-encoded list), `task`, `regllm_id` |
| `reward.py` | Code execution reward: `evaluate(example, response) -> float`, the regllm scoring core |
| `cloud_run/` | The same reward as a Cloud Run service: POST `{{example, response, metadata}}` returns `{{"reward": float}}` |
| `provenance.jsonl` | One line per row: file, line, citations, provenance hashes, source URLs |

The reward is the regllm score in [0, 1] (Vertex clips rewards to [-1, 1]).

## Upload and train (console)

```bash
gcloud storage cp {" ".join(names)} gs://<bucket>/regllm/
```

Vertex AI > Tuning > Create tuned model > Reinforcement learning: pick the
dataset files, add a Code execution reward and upload `reward.py` (or paste it
into the editor).

To use Cloud Run instead:

```bash
gcloud run deploy regllm-reward --source cloud_run --region us-central1 --no-allow-unauthenticated
```

Grant the Secure Fine Tuning Service Agent `roles/run.invoker` on the service
and add a Cloud Run reward with its URL.

{EVAL_STEP}"""
    )


TARGETS = [
    Target("vertex-gemini", "vertex", "Vertex AI Gemini supervised tuning JSONL", write_sft),
    Target(
        "vertex-gemini-preference",
        "vertex",
        "Vertex AI Gemini preference tuning JSONL from compliance-check pairs",
        write_preference,
    ),
    Target(
        "vertex-gemini-rlft",
        "vertex",
        "Vertex AI Gemini RLFT (pre-GA): references JSONL + evaluate() reward + Cloud Run",
        write_rlft,
        has_grader=True,
    ),
]
