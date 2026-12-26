"""AWS Bedrock targets: reinforcement fine-tuning, Nova Converse SFT/DPO, prompt/completion SFT.

Docs (checked 2026-12-20):
* RFT overview and models: https://docs.aws.amazon.com/bedrock/latest/userguide/reinforcement-fine-tuning.html
* RFT data: https://docs.aws.amazon.com/bedrock/latest/userguide/rft-prepare-data.html
* Reward Lambda contract: https://docs.aws.amazon.com/bedrock/latest/userguide/reward-functions.html
* RFT job (Nova): https://docs.aws.amazon.com/bedrock/latest/userguide/rft-submit-job.html
* RFT job (open-weight, OpenAI-compatible API):
  https://docs.aws.amazon.com/bedrock/latest/userguide/fine-tuning-openai-job-create.html
* SFT formats: https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-prepare.html
* Nova data: https://docs.aws.amazon.com/nova/latest/userguide/fine-tune-prepare-data-understanding.html
"""

from __future__ import annotations

from regllm.export.base import (
    ExportContext,
    Target,
    citation_note,
    flat_prompt,
    jurisdiction_fields,
    non_system,
    prompt_messages,
    require_rows,
    split_file_names,
    system_text,
    verdict_fields,
)
from regllm.export.grader_files import (
    BEDROCK_RLVR_HANDLER,
    bedrock_rlaif_handler_source,
    bedrock_scoring_module_source,
)
from regllm.export.preference import write_pair_files

RFT_MIN, RFT_MAX = 100, 20_000
NOVA_SFT_MIN, NOVA_SFT_MAX = 8, 20_000
DOMAIN = "financial_regulation"

EVAL_STEP = """## Evaluate

Run the custom model on the eval records, save its answers as
`{"id": "<regllm_id>", "answer": "..."}` lines and run
`regllm eval predictions.jsonl --records records.jsonl`.
"""


def write_lambda(ctx: ExportContext) -> None:
    ctx.write_text(
        "lambda_grader/regllm_scoring.py", bedrock_scoring_module_source(ctx.verdict_gate)
    )
    ctx.write_text("lambda_grader/handler.py", BEDROCK_RLVR_HANDLER)
    ctx.write_text("lambda_grader/rlaif_handler.py", bedrock_rlaif_handler_source(ctx.verdict_gate))


def rft_row(record) -> dict:
    return {
        "id": record.id,
        "messages": prompt_messages(record),
        "reference_answer": {
            "reference": record.reference,
            "citations": list(record.citations),
            "task": record.task,
            **verdict_fields(record),
            **jurisdiction_fields(record),
        },
        "domain": DOMAIN,
        "task_id": record.id,
        "provenance": dict(record.provenance),
    }


def write_rft(ctx: ExportContext) -> None:
    names = []
    for split, name in split_file_names(ctx, "train.jsonl", "validation.jsonl"):
        recs = ctx.records_for(split)
        if split == "train":
            ctx.check_limits("Bedrock RFT", len(recs), RFT_MIN, RFT_MAX, "training records")
        ctx.write_jsonl(name, (rft_row(r) for r in recs), recs)
        names.append(name)
    require_rows(ctx, "bedrock-rft", len(names))
    write_lambda(ctx)
    ctx.finish(
        f"""# AWS Bedrock reinforcement fine-tuning (RFT)

| File | What it is |
| --- | --- |
| {", ".join(f"`{n}`" for n in names)} | OpenAI chat-format prompts (`messages`, no assistant turn) with `reference_answer` (`reference`, `citations`, `task`), `domain`, `task_id`, `provenance` |
| `lambda_grader/handler.py` | Reward Lambda (RLVR): the regllm scoring core, deterministic |
| `lambda_grader/rlaif_handler.py` | Optional reward Lambda (RLAIF): a Bedrock model judges against a rubric |
| `lambda_grader/regllm_scoring.py` | Scoring core generated from `regllm.graders` (same scores) |
| `provenance.jsonl` | One line per row: file, line, citations, provenance hashes, source URLs |

Bedrock RFT needs {RFT_MIN} to {RFT_MAX:,} training records; regllm refuses to
write fewer or more unless you pass `--ignore-limits`. Supported base models
(checked 2026-12-20): `amazon.nova-2-lite-v1:0:256k` (us-east-1),
`openai.gpt-oss-20b` and `qwen.qwen3-32b` (us-west-2).

## Reward Lambda contract

Bedrock sends a list of samples and expects one result per sample:

```text
in : [{{"id", "messages": [..., {{"role": "assistant", "content": answer}}],
       "metadata": {{"reference_answer": {{...}}, "domain", "task_id", "provenance"}}}}]
out: [{{"id", "aggregate_reward_score": 0.85,
       "metrics_list": [{{"name": "citation", "value": 1.0, "type": "Metric"}}, ...]}}]
```

## Deploy the grader

```bash
cd lambda_grader && zip -r ../grader.zip . && cd ..
aws lambda create-function --function-name regllm-grader --runtime python3.12 \\
  --handler handler.lambda_handler --zip-file fileb://grader.zip --timeout 900 \\
  --role arn:aws:iam::<account>:role/<lambda-execution-role>
```

For the RLAIF variant use `--handler rlaif_handler.lambda_handler`, set
`--environment Variables={{JUDGE_MODEL_ID=<bedrock-model-id>}}` and allow the
role `bedrock:InvokeModel`. Grant the customization job role `lambda:InvokeFunction` on this function.

## Train: Nova (S3 + CreateModelCustomizationJob)

```bash
aws s3 cp train.jsonl s3://<bucket>/regllm/train.jsonl
```

```python
import boto3
boto3.client("bedrock", region_name="us-east-1").create_model_customization_job(
    jobName="regllm-rft", customModelName="regllm-nova-rft",
    roleArn="arn:aws:iam::<account>:role/<bedrock-customization-role>",
    baseModelIdentifier="amazon.nova-2-lite-v1:0:256k",
    customizationType="REINFORCEMENT_FINE_TUNING",
    trainingDataConfig={{"s3Uri": "s3://<bucket>/regllm/train.jsonl"}},
    outputDataConfig={{"s3Uri": "s3://<bucket>/regllm/output/"}},
    customizationConfig={{"rftConfig": {{"graderConfig": {{"lambdaGrader": {{
        "lambdaArn": "arn:aws:lambda:us-east-1:<account>:function:regllm-grader"}}}}}}}},
)
```

## Train: open-weight models (OpenAI-compatible API, us-west-2)

```python
from openai import OpenAI
client = OpenAI(base_url="https://bedrock-mantle.us-west-2.api.aws/v1", api_key="<bedrock-api-key>")
train = client.files.create(file=open("train.jsonl", "rb"), purpose="fine-tune")
client.fine_tuning.jobs.create(
    model="openai.gpt-oss-20b", training_file=train.id,
    extra_body={{"method": {{"type": "reinforcement", "reinforcement": {{"grader": {{
        "type": "lambda",
        "lambda": {{"function": "arn:aws:lambda:us-west-2:<account>:function:regllm-grader"}}}}}}}}}},
)
```

The console's model-as-judge option generates its own Lambda; use
`rlaif_handler.py` when you want the rubric under version control.

{EVAL_STEP}"""
    )


# --------------------------------------------------------------- Nova Converse


def _converse_turns(record) -> list[dict]:
    return [{"role": m["role"], "content": [{"text": m["content"]}]} for m in non_system(record)]


def _converse_base(record) -> dict:
    row: dict = {"schemaVersion": "bedrock-conversation-2024"}
    system = system_text(record)
    if system:
        row["system"] = [{"text": system}]
    return row


def nova_sft_row(record) -> dict:
    row = _converse_base(record)
    row["messages"] = _converse_turns(record) + [
        {"role": "assistant", "content": [{"text": record.reference}]}
    ]
    return row


def nova_dpo_row(pair) -> dict:
    row = _converse_base(pair.record)
    row["messages"] = _converse_turns(pair.record) + [
        {
            "role": "assistant",
            "candidates": [
                {"content": [{"text": pair.chosen}], "preferenceLabel": "preferred"},
                {"content": [{"text": pair.rejected}], "preferenceLabel": "non-preferred"},
            ],
        }
    ]
    return row


def write_nova(ctx: ExportContext) -> None:
    names = []
    for split, name in split_file_names(ctx, "sft_train.jsonl", "sft_validation.jsonl"):
        recs = ctx.records_for(split)
        if split == "train":
            ctx.check_limits("Nova SFT", len(recs), NOVA_SFT_MIN, NOVA_SFT_MAX, "training records")
        ctx.write_jsonl(name, (nova_sft_row(r) for r in recs), recs)
        names.append(name)
    require_rows(ctx, "bedrock-nova", len(names))
    names += write_pair_files(
        ctx,
        "bedrock-nova (DPO)",
        "dpo_train.jsonl",
        "dpo_validation.jsonl",
        nova_dpo_row,
        required=False,
    )
    write_lambda(ctx)
    ctx.finish(
        f"""# Amazon Nova customization (Bedrock, SageMaker AI, Nova Forge)

Files: {", ".join(f"`{n}`" for n in names)}, plus `lambda_grader/` (the same
reward Lambda as `bedrock-rft`, for Nova RFT).

* `sft_*.jsonl` use the `bedrock-conversation-2024` Converse schema:
  `{{"schemaVersion", "system": [{{"text"}}], "messages": [user, assistant]}}` with
  content as `[{{"text": ...}}]` blocks. The same schema serves Llama 3.2 / 3.3
  fine-tuning on Bedrock. Nova SFT needs {NOVA_SFT_MIN} to {NOVA_SFT_MAX:,} samples.
* `dpo_*.jsonl` put the two answers in the last assistant turn as
  `candidates` labelled `preferred` / `non-preferred`. Pairs come from
  compliance checks with a deterministic alternative: the rejected answer is the reference
  with its verdict reversed (Yes/No) or replaced by another allowed label. Nova DPO runs through SageMaker AI Nova recipes or Nova
  Forge; check which Nova models your account can tune with DPO.

{citation_note()}

## Train (Bedrock SFT)

```bash
aws s3 cp sft_train.jsonl s3://<bucket>/regllm/sft_train.jsonl
aws s3 cp sft_validation.jsonl s3://<bucket>/regllm/sft_validation.jsonl
aws bedrock create-model-customization-job --region us-east-1 \\
  --job-name regllm-nova-sft --custom-model-name regllm-nova-lite \\
  --role-arn arn:aws:iam::<account>:role/<bedrock-customization-role> \\
  --base-model-identifier amazon.nova-lite-v1:0:300k --customization-type FINE_TUNING \\
  --training-data-config '{{"s3Uri": "s3://<bucket>/regllm/sft_train.jsonl"}}' \\
  --validation-data-config 'validators=[{{s3Uri=s3://<bucket>/regllm/sft_validation.jsonl}}]' \\
  --output-data-config s3Uri=s3://<bucket>/regllm/output/ \\
  --hyper-parameters epochCount=2
```

Console: Bedrock > Custom models > Create fine-tuning job.

{EVAL_STEP}"""
    )


# ------------------------------------------------------------ prompt/completion


def write_prompt_completion(ctx: ExportContext) -> None:
    names = []
    for split, name in split_file_names(ctx, "train.jsonl", "validation.jsonl"):
        recs = ctx.records_for(split)
        rows = ({"prompt": flat_prompt(r), "completion": r.reference} for r in recs)
        ctx.write_jsonl(name, rows, recs)
        names.append(name)
    require_rows(ctx, "bedrock-prompt-completion", len(names))
    train = ctx.records_for("train")
    if train and not 100 <= len(train) <= 10_000:
        ctx.warn(
            f"Llama 3.x fine-tuning on Bedrock expects 100 to 10,000 records; got {len(train)}"
        )
    ctx.finish(
        f"""# Bedrock supervised fine-tuning: prompt/completion format

Files: {", ".join(f"`{n}`" for n in names)} — `{{"prompt": ..., "completion": ...}}`
per line, for models that take the non-conversational format (Meta Llama 3.1,
Amazon Titan Text, Cohere Command on Bedrock). The prompt is the system and
user turns joined by blank lines; the completion is the regllm reference.
For Nova and Llama 3.2 / 3.3 use `regllm export --to bedrock-nova` instead.
Llama 3.x accepts 100 to 10,000 records. {citation_note()}

## Train

```bash
aws s3 cp train.jsonl s3://<bucket>/regllm/train.jsonl
aws bedrock create-model-customization-job --region us-west-2 \\
  --job-name regllm-llama-sft --custom-model-name regllm-llama31 \\
  --role-arn arn:aws:iam::<account>:role/<bedrock-customization-role> \\
  --base-model-identifier meta.llama3-1-8b-instruct-v1:0:128k --customization-type FINE_TUNING \\
  --training-data-config '{{"s3Uri": "s3://<bucket>/regllm/train.jsonl"}}' \\
  --output-data-config s3Uri=s3://<bucket>/regllm/output/ \\
  --hyper-parameters epochCount=2
```

{EVAL_STEP}"""
    )


TARGETS = [
    Target(
        "bedrock-rft",
        "bedrock",
        "Bedrock RFT JSONL (reference_answer) + reward Lambda (RLVR and RLAIF)",
        write_rft,
        has_grader=True,
    ),
    Target(
        "bedrock-nova",
        "bedrock",
        "Nova Converse SFT + DPO JSONL (bedrock-conversation-2024) + reward Lambda",
        write_nova,
        has_grader=True,
        aliases=("bedrock-sft",),
    ),
    Target(
        "bedrock-prompt-completion",
        "bedrock",
        "Bedrock prompt/completion SFT JSONL (Llama 3.1, Titan)",
        write_prompt_completion,
    ),
]
