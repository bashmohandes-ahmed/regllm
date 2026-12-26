"""Data-platform targets: Snowflake Cortex and MLflow (Databricks) evaluation.

Docs (checked 2026-12-20):
* Cortex FINETUNE: https://docs.snowflake.com/en/sql-reference/functions/finetune-create
* Cortex Fine-tuning status: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-finetuning
* Cortex Training: https://github.com/snowflakedb/cortex-training
* MLflow custom scorers: https://mlflow.org/docs/latest/genai/eval-monitor/scorers/custom/
* Databricks Foundation Model Fine-tuning end of life:
  https://docs.databricks.com/aws/en/large-language-models/foundation-model-training/create-fine-tune-run
"""

from __future__ import annotations

import csv
import io
import json

from regllm.export.base import (
    ExportContext,
    ExportError,
    Target,
    chat_messages,
    citation_note,
    flat_prompt,
    jurisdiction_fields,
    prompt_messages,
    require_rows,
    split_file_names,
    verdict_fields,
)
from regllm.export.chat import trl_grpo_row
from regllm.export.grader_files import (
    mlflow_scorer_source,
    pydantic_evals_evaluator_source,
    trl_reward_source,
)

CSV_COLUMNS = ("prompt", "completion", "regllm_id", "task", "citations", "provenance")


def _csv_row(record) -> dict:
    return {
        "prompt": flat_prompt(record),
        "completion": record.reference,
        "regllm_id": record.id,
        "task": record.task,
        "citations": json.dumps(record.citations, ensure_ascii=False),
        "provenance": json.dumps(record.provenance, ensure_ascii=False),
    }


def write_snowflake(ctx: ExportContext) -> None:
    names = []
    for split, stem in split_file_names(ctx, "train", "validation"):
        recs = ctx.records_for(split)
        rows = [_csv_row(r) for r in recs]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        ctx.write_text(f"{stem}.csv", buf.getvalue())
        ctx.write_jsonl(f"{stem}.jsonl", rows, recs)
        ctx.write_jsonl(
            f"cortex_training/sft_{stem}.jsonl",
            ({"messages": chat_messages(r)} for r in recs),
            recs,
        )
        ctx.write_jsonl(f"cortex_training/grpo_{stem}.jsonl", (trl_grpo_row(r) for r in recs), recs)
        names.append(stem)
    require_rows(ctx, "snowflake", len(names))
    ctx.write_text("cortex_training/reward.py", trl_reward_source(ctx.verdict_gate))
    val = "validation" in names
    val_query = ",\n  'SELECT prompt, completion FROM regllm_validation'" if val else ""
    ctx.finish(
        f"""# Snowflake Cortex

Snowflake lists Cortex Fine-tuning (`SNOWFLAKE.CORTEX.FINETUNE`, base model
`llama3.1-8b`) for deprecation in Q1 2027, with Cortex Training as the
replacement. regllm writes files for both.

| File | Use |
| --- | --- |
| {
            ", ".join(f"`{n}.csv` / `{n}.jsonl`" for n in names)
        } | `prompt`, `completion` columns for FINETUNE, plus `regllm_id`, `task`, `citations`, `provenance` (ignored by FINETUNE, kept for traceability) |
| `cortex_training/sft_*.jsonl` | Chat `messages` rows (TRL conversational format) for Cortex Training SFT |
| `cortex_training/grpo_*.jsonl`, `cortex_training/reward.py` | Prompt rows with `reference`, `citations`, `task` and the TRL-style `regllm_reward` function for GRPO recipes |

{citation_note()}

## Cortex Fine-tuning (SQL)

```sql
CREATE OR REPLACE STAGE regllm_stage;
-- from SnowSQL / Snowflake CLI on your machine:
PUT file://train.csv @regllm_stage AUTO_COMPRESS=FALSE;
{"PUT file://validation.csv @regllm_stage AUTO_COMPRESS=FALSE;" if val else ""}

CREATE OR REPLACE FILE FORMAT regllm_csv TYPE = CSV PARSE_HEADER = TRUE
  FIELD_OPTIONALLY_ENCLOSED_BY = '"';
CREATE OR REPLACE TABLE regllm_train (prompt STRING, completion STRING, regllm_id STRING,
  task STRING, citations STRING, provenance STRING);
COPY INTO regllm_train FROM @regllm_stage/train.csv FILE_FORMAT = regllm_csv
  MATCH_BY_COLUMN_NAME = CASE_INSENSITIVE;
{
            '''CREATE OR REPLACE TABLE regllm_validation LIKE regllm_train;
COPY INTO regllm_validation FROM @regllm_stage/validation.csv FILE_FORMAT = regllm_csv
  MATCH_BY_COLUMN_NAME = CASE_INSENSITIVE;'''
            if val
            else ""
        }

SELECT SNOWFLAKE.CORTEX.FINETUNE(
  'CREATE', 'regllm_llama31', 'llama3.1-8b',
  'SELECT prompt, completion FROM regllm_train'{val_query}
);
-- then: SELECT SNOWFLAKE.CORTEX.FINETUNE('DESCRIBE', '<job id>');
```

## Cortex Training

Install the `cortex-training` package and point its SFT or GRPO recipe at the
files in `cortex_training/` (stage them first). The SFT rows are chat
`messages`; for GRPO use `reward.py`'s `regllm_reward` as the reward function.
Check the recipe's dataset column settings in the cortex-training repository.

## Evaluate

Run the tuned model on the eval records (for example with
`SNOWFLAKE.CORTEX.COMPLETE`), save `{{"id": "<regllm_id>", "answer": "..."}}`
lines and run `regllm eval predictions.jsonl --records records.jsonl`.
"""
    )


def mlflow_row(record) -> dict:
    return {
        "inputs": {"messages": prompt_messages(record)},
        "expectations": {
            "reference": record.reference,
            "citations": list(record.citations),
            "task": record.task,
            "regllm_id": record.id,
            **verdict_fields(record),
            **jurisdiction_fields(record),
        },
    }


def write_mlflow(ctx: ExportContext) -> None:
    recs = ctx.records_for("eval")
    if not recs:
        raise ExportError(
            "mlflow exports evaluation data only: it needs eval records "
            "(use --split eval or --split all)"
        )
    ctx.write_jsonl("eval_mlflow.jsonl", (mlflow_row(r) for r in recs), recs)
    ctx.write_text("mlflow_scorer.py", mlflow_scorer_source(ctx.verdict_gate))
    ctx.finish(
        f"""# MLflow GenAI evaluation (Databricks)

Databricks Foundation Model Fine-tuning has reached end of life, so regllm
does not write a Databricks training format. Train with the TRL files
(`regllm export --to trl-sft|trl-dpo|trl-grpo`) on Databricks AI Runtime or
elsewhere, then score the model here.

| File | What it is |
| --- | --- |
| `eval_mlflow.jsonl` | Eval records only: `inputs.messages` and `expectations` (`reference`, `citations`, `task`, `regllm_id`) |
| `mlflow_scorer.py` | `regllm_score`, an MLflow `@scorer` that returns the regllm score (0 to 1); a plain function when MLflow is not installed |

{citation_note()}

```python
import json
import mlflow
from mlflow_scorer import regllm_score

rows = [json.loads(line) for line in open("eval_mlflow.jsonl")]

def predict_fn(messages):
    ...  # call your tuned model and return its answer text

mlflow.genai.evaluate(data=rows, predict_fn=predict_fn, scorers=[regllm_score])
```

Or score saved answers without MLflow:
`regllm eval predictions.jsonl --records records.jsonl`.
"""
    )


def write_pydantic_evals(ctx: ExportContext) -> None:
    recs = ctx.records_for("eval")
    if not recs:
        raise ExportError(
            "pydantic-evals exports evaluation data only: it needs eval records "
            "(use --split eval or --split all)"
        )
    cases = [
        {
            "name": r.id,
            "inputs": {"messages": prompt_messages(r)},
            "expected_output": r.reference,
            "metadata": {
                "reference": r.reference,
                "citations": list(r.citations),
                "task": r.task,
                "regllm_id": r.id,
                **verdict_fields(r),
                **jurisdiction_fields(r),
            },
        }
        for r in recs
    ]
    # Dataset is a single JSON document, not JSONL. Keep provenance's
    # one-based line field as the case ordinal and include a precise pointer.
    dataset_name = "eval_dataset.json"
    dataset = {"name": "regllm eval", "cases": cases, "evaluators": ["RegllmScore"]}
    ctx.write_text(dataset_name, json.dumps(dataset, ensure_ascii=False, indent=2) + "\n")
    for index, record in enumerate(recs):
        ctx.add_provenance(dataset_name, index + 1, record, json_pointer=f"/cases/{index}")
    ctx.write_text("regllm_pydantic_evals.py", pydantic_evals_evaluator_source(ctx.verdict_gate))
    ctx.finish(
        """# Pydantic AI / Pydantic Evals

This export contains only the held-out eval split. Install `pydantic-evals`
and `pydantic-ai-slim` in your evaluation environment (Python 3.11+ for the
version tested here). regllm itself does not require either package.

| File | What it is |
| --- | --- |
| `eval_dataset.json` | One named Pydantic Evals case per eval record, with prompt messages, reference answer, citations and task |
| `regllm_pydantic_evals.py` | Standalone deterministic `RegllmScore` evaluator |
| `provenance.jsonl` | One row per case, with one-based case ordinal (`line`), JSON pointer, regllm id and source provenance |

```python
from pydantic_evals import Dataset
from regllm_pydantic_evals import RegllmScore

dataset = Dataset.from_file("eval_dataset.json", custom_evaluator_types=[RegllmScore])

async def task(inputs: dict) -> str:
    result = await agent.run(inputs["messages"][-1]["content"])
    return result.output

report = dataset.evaluate_sync(task)
report.print()
```

Replace `agent` with your configured Pydantic AI agent. The case includes all
prompt messages; preserve any system instructions and history when adapting
the example to your agent. The evaluator scores answer text only and makes no
network calls. A score is not a certificate of legal correctness.
"""
    )


TARGETS = [
    Target(
        "snowflake",
        "snowflake",
        "Cortex FINETUNE prompt/completion CSV+JSONL and Cortex Training chat/GRPO files",
        write_snowflake,
        has_grader=True,
    ),
    Target(
        "mlflow",
        "mlflow",
        "MLflow GenAI eval rows + @scorer over the scoring core (Databricks)",
        write_mlflow,
        has_grader=True,
        aliases=("databricks",),
    ),
    Target(
        "pydantic-evals",
        "pydantic-evals",
        "Pydantic Evals Dataset + Evaluator over the scoring core",
        write_pydantic_evals,
        aliases=("pydantic-ai",),
        has_grader=True,
    ),
]
