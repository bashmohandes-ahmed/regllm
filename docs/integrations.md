# Training integrations

regllm doesn't train models. It writes your records in the format a
fine-tuning service expects, together with a grader that scores answers the
same way everywhere. You then upload those files and start the job on the
service you choose.

```bash
regllm build examples/corpus -o out                       # records.jsonl + provisions.jsonl
regllm export out --to <target> -o export/<target>        # files + README.md with the steps
# ... upload, train, collect the tuned model's answers ...
regllm eval predictions.jsonl --records out/records.jsonl # score per task
```

Every export directory contains a `README.md` with the exact upload and
training steps for that service.

## Status of each service

All service facts below were checked against vendor documentation on
2026-12-20.

"Supported" means regllm's side is ready to use. The target has a tested
exporter, plus a grader where the service runs RL or evaluation. Its README
gives a command sequence you can run from start to finish.

| Service | Target(s) | What regllm writes | Status |
| --- | --- | --- | --- |
| Azure AI Foundry | `azure-foundry-sft`, `azure-foundry-dpo`, `azure-foundry-rft` | OpenAI chat JSONL; DPO preference JSONL; RFT prompts + `python` grader + `score_model` rubric | Supported |
| Any OpenAI-format service | aliases `openai-compatible-sft`, `-dpo`, `-rft` | Same files as Azure AI Foundry | Supported (files); the steps depend on the service |
| AWS Bedrock RFT (Nova 2 Lite, gpt-oss-20b, Qwen3-32B) | `bedrock-rft` | RFT JSONL with `reference_answer`; reward Lambda (RLVR) and optional RLAIF Lambda | Supported |
| Amazon Nova (Bedrock, SageMaker AI, Nova Forge) | `bedrock-nova` (alias `bedrock-sft`) | Converse `bedrock-conversation-2024` SFT and DPO JSONL; the same reward Lambda | Supported for Bedrock SFT. Nova DPO: regllm writes the files, and the README points to SageMaker AI / Nova Forge |
| Bedrock prompt/completion models (Llama 3.1, Titan) | `bedrock-prompt-completion` | `{"prompt","completion"}` JSONL | Supported |
| Vertex AI Gemini SFT | `vertex-gemini` | `systemInstruction` / `contents` JSONL | Supported |
| Vertex AI Gemini preference tuning | `vertex-gemini-preference` | `contents` + `completions` scored 1/0 | Supported |
| Vertex AI Gemini RLFT | `vertex-gemini-rlft` | `references` JSONL; `evaluate()` reward; Cloud Run reward service | Supported on regllm's side. The service is pre-GA, and the steps use the console because Google does not document the job API field names |
| Hugging Face TRL | `trl-sft`, `trl-dpo`, `trl-grpo` | Conversational SFT; `prompt`/`chosen`/`rejected`; GRPO prompts + `reward.py` | Supported |
| Together AI | `together` | SFT messages JSONL + DPO preference JSONL | Supported (SFT, DPO) |
| Nebius Token Factory | `nebius` | OpenAI chat JSONL | Supported (SFT) |
| Axolotl / Unsloth | `axolotl` (alias `unsloth`) | Chat JSONL, `axolotl.yml`, an Unsloth snippet | Supported |
| Snowflake Cortex | `snowflake` | `prompt`/`completion` CSV and JSONL for `CORTEX.FINETUNE`; chat and GRPO files for Cortex Training | Supported for FINETUNE (deprecated by Snowflake in Q1 2027). Cortex Training is Planned: the recipe's dataset settings are not yet verified |
| Databricks / MLflow | `mlflow` (alias `databricks`) | Eval rows + an MLflow `@scorer` | Supported (evaluation). For training, use the TRL files on Databricks AI Runtime |
| Pydantic AI / Pydantic Evals | `pydantic-evals` (alias `pydantic-ai`) | Eval Dataset + deterministic `RegllmScore` | Supported (evaluation) |
| Alibaba Cloud Model Studio | none yet | | Planned. RL training is invitation-only, and its reward class (`AbstractRewardProcessor` in the `dashscope` SDK) and SFT/DPO formats are not yet verified or tested |

The TRL formats also feed the Gemma cookbook recipes (SFT, DPO, GRPO), NVIDIA
NeMo Customizer DPO (`prompt`/`chosen`/`rejected`), Databricks AI Runtime,
Snowflake Cortex Training and Red Hat `training_hub`. Azure Programmed Training
and Together's GRPO post-training run your own training loop. regllm's RL
environments cover those (see [environments.md](environments.md)); `trl-grpo`'s
`reward.py` can serve as the reward there. NVIDIA NeMo Gym is covered there
too. Both routes are Supported: `verifiers_agent` with `regllm-env`, and
regllm's own Gym resources server and environment (`integrations/nemo-gym`).

### Retired by the vendor

There is no exporter for these, because the vendor no longer runs
fine-tuning jobs:

| Service | Status | Source |
| --- | --- | --- |
| OpenAI self-serve fine-tuning and RFT | Shut down on 2026-12-15; the fine-tuning and grader endpoints return HTTP 410. The data and grader formats live on in Azure AI Foundry | https://developers.openai.com/api/docs/deprecations |
| Cohere fine-tuning | Retired | https://docs.cohere.com/docs/deprecations |
| Mistral fine-tuning API | Deprecated; `mistral-finetune` archived | https://docs.mistral.ai/resources/deprecated/finetuning/text-vision-finetuning |
| IBM watsonx.ai tuning; InstructLab taxonomy | Tuning removed on 2026-09-10; taxonomy repository archived | https://github.com/instructlab/taxonomy |
| Databricks Foundation Model Fine-tuning | End of life; regllm keeps the MLflow scorer for evaluation | https://docs.databricks.com/aws/en/large-language-models/foundation-model-training/create-fine-tune-run |
| Fireworks managed SFT / DPO / RFT | Managed jobs paused or removed; replaced by the Training API, where you write the loop | https://docs.fireworks.ai/fine-tuning/migrate-from-managed-training |

## Rules every export follows

- **Split rule.** Train records go only to train files, and eval records only
  to eval or validation files. `--split train|eval|all` (default `all`)
  chooses what to write. It never moves a record across splits.
- **Traceability.** Citations and provenance hashes go inside the row wherever
  the format allows extra fields. Every export also writes
  `provenance.jsonl`, with one line per written row: file, line, regllm id,
  citations, provenance hashes and source URLs.
- **Limits.** Where a service documents hard record limits, regllm refuses to
  write files the service would reject. Bedrock RFT, for example, needs 100 to
  20,000 training records. Pass `--ignore-limits` to write them anyway, with a
  warning. Softer limits only produce warnings.
- **Preference pairs** (`azure-foundry-dpo`, `bedrock-nova`, `vertex-gemini-preference`,
  `trl-dpo`, `together`) come from compliance checks with a deterministic alternative. The chosen
  answer is the reference. The rejected answer is the same answer with the
  verdict reversed: `Yes. <cit> states: "…"` becomes
  `No. The statement reverses the requirement. <cit> states: "…"`, and the
  reverse. This is exactly the reference of the record's twin question, so the
  two answers differ only in the verdict. For explicit labels, the rejected answer
  replaces the expected opening label with the first different allowed label.
  Records without a deterministic alternative are skipped
  and counted in a warning.

## Graders

Every grader file regllm writes contains a copy of the scoring core. The copy
is generated at export time from `regllm.graders` (using `inspect`), so it
cannot drift from it. The parity tests (`tests/test_export_graders.py`) run
each generated grader against `regllm.graders.grade` on the example corpus.
The score is in [0, 1]:

- 0.4 for the verdict (compliance checks with Yes/No or explicit labels);
- 0.3 for naming the citations (when they span jurisdictions, the lowest share
  named for any one jurisdiction; see
  [record schema](schema.md#citations-across-jurisdictions));
- 0.3 for grounding in the reference.

Tasks without a verdict split the weight between citation and grounding.
Explicit-label grading reads the optional `labels` and `expected_label` metadata
(see [record schema](schema.md#explicit-compliance-verdicts)). Exporters carry
these in the grader rows, using a JSON-encoded label list for Vertex's string-valued
references map and the `verdict_labels` column for TRL/Snowflake GRPO (avoiding
Trainer's reserved `labels` column). Rows without explicit labels keep Yes/No grading.
Rows whose citations span jurisdictions also carry `citation_jurisdictions`,
JSON-encoded for Vertex and TRL/Snowflake GRPO; other rows omit it.

By default an answer with the wrong verdict can still score up to 0.6. To score
it 0 instead, pass `--verdict-gate` to `regllm export` and to `regllm eval`. A
compliance-check answer whose verdict is wrong or missing then scores 0,
whatever its citation and grounding; other tasks score the same as before. The
setting is the `VERDICT_GATE` constant in each generated grader. The
model-judged graders get the same rule as an instruction in their rubric, so
there it depends on the judge. Targets that write no grader reject the flag.

| File | Platform contract |
| --- | --- |
| `azure-foundry-rft/grader.json` | `{"type": "python", "source": ...}` with `grade(sample, item) -> float`; `item` is the row, `sample["output_text"]` is the answer |
| `azure-foundry-rft/grader_score_model.json` | `score_model` rubric grader using `{{ item.* }}` / `{{ sample.output_text }}` |
| `bedrock-*/lambda_grader/handler.py` | Input `[{id, messages, metadata}]`; output `[{id, aggregate_reward_score, metrics_list: [{name, value, type}]}]` |
| `bedrock-*/lambda_grader/rlaif_handler.py` | Same contract; a Bedrock model (`JUDGE_MODEL_ID`) scores against a rubric via `converse`, and the deterministic score is the fallback |
| `vertex-gemini-rlft/reward.py` | `evaluate(example, response) -> float` (code execution reward) |
| `vertex-gemini-rlft/cloud_run/main.py` | POST `{example, response, metadata}` returns `{"reward": float}` |
| `trl-grpo/reward.py` | `regllm_reward(completions, **kwargs) -> list[float]`, reading the `reference`, `citations` and `task` columns |
| `mlflow/mlflow_scorer.py` | `@scorer def regllm_score(outputs, expectations) -> float`; a plain function when MLflow is absent |
| `pydantic-evals/regllm_pydantic_evals.py` | `RegllmScore.evaluate(ctx)` returns the score, citation, grounding and (when applicable) verdict |

## Per service

Each section lists the commands. The export's `README.md` has the full
upload and train steps, including the identifiers you need to fill in.

### Azure AI Foundry

```bash
regllm export out --to azure-foundry-sft -o export/azure-sft
regllm export out --to azure-foundry-dpo -o export/azure-dpo
regllm export out --to azure-foundry-rft -o export/azure-rft
```

Upload `train.jsonl` and `validation.jsonl` with the OpenAI SDK pointed at
`https://<resource>.openai.azure.com/openai/v1/` (`purpose="fine-tune"`).
Validate the grader with `client.fine_tuning.alpha.graders.validate`, then
create the job. For RFT, pass
`method={"type": "reinforcement", "reinforcement": {"grader": <grader.json>}}`.
You can also use the portal (Build > Fine-tune) or `azd ai finetuning jobs submit`.
RFT models listed by Azure include o4-mini, plus preview open-weight models.
Docs: https://learn.microsoft.com/azure/foundry/openai/how-to/reinforcement-fine-tuning

### AWS Bedrock reinforcement fine-tuning

```bash
regllm export out --to bedrock-rft -o export/bedrock-rft   # needs >= 100 train records
cd export/bedrock-rft/lambda_grader && zip -r ../grader.zip . && cd -
aws lambda create-function --function-name regllm-grader --runtime python3.12 \
  --handler handler.lambda_handler --zip-file fileb://export/bedrock-rft/grader.zip \
  --timeout 900 --role <lambda-role-arn>
```

**Nova.** Upload `train.jsonl` to S3, then call `create_model_customization_job`
with `customizationType="REINFORCEMENT_FINE_TUNING"` and
`customizationConfig.rftConfig.graderConfig.lambdaGrader.lambdaArn`.

**Open-weight models** (`openai.gpt-oss-20b`, `qwen.qwen3-32b` in us-west-2).
Use the OpenAI SDK at `https://bedrock-mantle.us-west-2.api.aws/v1`, with
`files.create` and `fine_tuning.jobs.create`. Pass a
`{"type": "lambda", "lambda": {"function": <arn>}}` grader.

The console's model-as-judge option generates its own Lambda. Use
`rlaif_handler.py` when you want the rubric under version control.

Docs: https://docs.aws.amazon.com/bedrock/latest/userguide/reinforcement-fine-tuning.html,
https://docs.aws.amazon.com/bedrock/latest/userguide/reward-functions.html

### Amazon Nova SFT and DPO; Bedrock prompt/completion SFT

```bash
regllm export out --to bedrock-nova -o export/nova
regllm export out --to bedrock-prompt-completion -o export/bedrock-pc
aws s3 cp export/nova/sft_train.jsonl s3://<bucket>/regllm/
aws bedrock create-model-customization-job --customization-type FINE_TUNING \
  --base-model-identifier amazon.nova-lite-v1:0:300k ...   # full command in README.md
```

Nova SFT accepts 8 to 20,000 samples. The Converse schema also serves Llama
3.2 and 3.3. Use `bedrock-prompt-completion` for Llama 3.1 and Titan Text.
Docs: https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-prepare.html

### Vertex AI Gemini

```bash
regllm export out --to vertex-gemini -o export/vertex-sft
regllm export out --to vertex-gemini-preference -o export/vertex-pref
regllm export out --to vertex-gemini-rlft -o export/vertex-rlft
gcloud storage cp export/vertex-sft/*.jsonl gs://<bucket>/regllm/
```

To train, call `client.tunings.tune(...)` from `google-genai`. Preference
tuning adds `method="PREFERENCE_TUNING"`. For RLFT (pre-GA), create the job in
the console and upload `reward.py` as a code execution reward, or deploy
`cloud_run/` with `gcloud run deploy` and add it as a Cloud Run reward.
RLFT rows carry `citations` as a JSON-encoded string, so every value in the
`references` map stays a string.
Docs: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning-prepare,
https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-preference-tuning-prepare,
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/reinforcement-tuning/reinforcement-tuning-job/reward-functions

### Hugging Face TRL (and trainers that take TRL formats)

```bash
regllm export out --to trl-grpo -o export/trl-grpo
```

```python
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
from reward import regllm_reward  # export/trl-grpo/reward.py

data = load_dataset("json", data_files={"train": "train.jsonl"})["train"]
GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=regllm_reward,
    train_dataset=data,
    args=GRPOConfig(output_dir="regllm-grpo"),
).train()
```

`trl-sft` and `trl-dpo` work the same way with `SFTTrainer` and `DPOTrainer`.
Docs: https://huggingface.co/docs/trl/main/en/dataset_formats

### Together AI

```bash
regllm export out --to together -o export/together
tg files upload export/together/sft_train.jsonl
tg fine-tuning create --training-file <id> --model <base-model> --lora
tg fine-tuning create --training-file <dpo-id> --model <base-model> --lora \
  --training-method dpo --dpo-beta 0.1
```

Docs: https://docs.together.ai/docs/fine-tuning-data-preparation,
https://docs.together.ai/docs/preference-fine-tuning

### Nebius Token Factory

```bash
regllm export out --to nebius -o export/nebius
```

Use the OpenAI SDK with `base_url="https://api.tokenfactory.nebius.com/v1/"`:
call `files.create(purpose="fine-tune")`, then `fine_tuning.jobs.create`.
Docs: https://docs.tokenfactory.nebius.com/fine-tuning/how-to-fine-tune

### Axolotl and Unsloth

```bash
regllm export out --to axolotl -o export/axolotl
cd export/axolotl && axolotl train axolotl.yml
```

The Unsloth snippet is in the export's README.
Docs: https://docs.axolotl.ai/docs/dataset-formats/conversation.html

### Snowflake Cortex

```bash
regllm export out --to snowflake -o export/snowflake
```

1. `PUT` `train.csv` (and `validation.csv`) to a stage.
2. `COPY INTO` a table.
3. Run `SELECT SNOWFLAKE.CORTEX.FINETUNE('CREATE', 'regllm_llama31', 'llama3.1-8b', 'SELECT prompt, completion FROM regllm_train', ...)`.

The full SQL is in the export's README. Snowflake lists Cortex Fine-tuning for
deprecation in Q1 2027, with Cortex Training as the replacement. The
`cortex_training/` files are a start for that, but are not yet verified
against its recipes.
Docs: https://docs.snowflake.com/en/sql-reference/functions/finetune-create

### Databricks / MLflow (evaluation)

```bash
regllm export out --to mlflow -o export/mlflow
```

```python
mlflow.genai.evaluate(data=rows, predict_fn=predict_fn, scorers=[regllm_score])
```

Docs: https://mlflow.org/docs/latest/genai/eval-monitor/scorers/custom/

### Pydantic AI / Pydantic Evals (evaluation)

```bash
regllm export out --to pydantic-evals -o export/pydantic-evals
```

The export contains the held-out eval cases only, the generated
`regllm_pydantic_evals.py` evaluator, and one provenance row per case.
The sidecar's `line` is the one-based case ordinal, with a JSON pointer
to that case in the Dataset.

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

Use your own configured agent and preserve any system instructions/history
from the full prompt as appropriate. The score uses regllm's deterministic
rule, not an LLM judge, and has no external calls. Install Pydantic Evals in
the evaluation environment using `pip install "regllm[pydantic-evals]"`
(tested with 2.84.0 and Python 3.11+).

Docs: https://pydantic.dev/docs/ai/evals/

## Evaluate after training (any platform)

1. Run the tuned model on the eval records.
2. Write one JSON object per line with the record id and the answer:
   `{"id": "<regllm id>", "answer": "..."}`. The keys `output`, `completion`,
   `response` or `prediction` also work for the answer, and `regllm_id`,
   `record_id` or `task_id` for the id.
3. Score the answers:

```bash
regllm eval predictions.jsonl --records out/records.jsonl
regllm eval predictions.jsonl --records out/records.jsonl --json
regllm eval predictions.jsonl --records out/records.jsonl --verdict-gate   # wrong verdict scores 0
```

The output gives the count and the mean score, citation, grounding and
verdict for each task, plus overall figures. It also reports how many records
in the scored split have no prediction.
