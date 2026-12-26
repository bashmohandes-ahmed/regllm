# Demos

Four short walkthroughs you can run on a laptop, or show to a colleague. Each
page lists the exact commands, the output they print and a few plain sentences
that explain what the viewer has just seen.

None of them needs a cloud account, credentials or network access once the
dependencies are installed. Nothing is uploaded and no model is trained.

| Demo | For | Time | What it shows |
| --- | --- | --- | --- |
| [1. Five-minute tour](01-five-minute-tour.md) | Anyone new to regllm | 5 min | `make try` from start to finish: the records, their provenance hashes, the train/eval split and the score table |
| [2. Your own regulation files](02-your-own-regulation-files.md) | Compliance teams, platform architects | 10 min | Building records from a folder of your own provision files, reading their citations, and how a changed rule is caught by the hash check |
| [3. One dataset, many services](03-one-dataset-many-services.md) | Platform architects | 10 min | The same records exported for Azure AI Foundry, Amazon Bedrock RFT, Vertex AI and Hugging Face TRL, each with its upload README and the same grader |
| [4. Same score everywhere](04-same-score-everywhere.md) | Model risk, compliance and platform teams | 5 min | One set of sample answers scored by `regllm eval` and by four exported graders, with the same result, and what that score does not prove |

## Before you start

- You need [uv](https://docs.astral.sh/uv/) and a copy of this repository.
  Run every command from the repository root.
- The first `uv run` installs the dependencies, which needs network access
  once. After that, every command here runs offline. To make sure, set
  `REGLLM_OFFLINE=1`; regllm then refuses any network access.
  Accepted offline values are `1`, `true`, `yes` and `on`; `0`, `false`, `no`,
  `off`, an empty value or an unset variable mean online. Values are
  case-insensitive and surrounding whitespace is ignored. Any other value
  is an error before a network source starts.
- Demos 3 and 4 reuse the records that demo 1 builds in `out/try/records`.
  Demo 4 also reuses the exports from demo 3.
- Every file the demos write goes under `out/`. Delete it with `make clean`
  when you are done.

## Run them all at once

```bash
scripts/demo.sh
```

This runs the commands of demos 1 to 3 in order and stops at the first
failure. CI runs it on every pull request, and `tests/test_demos.py` runs
demo 4, so the commands on these pages stay correct.

## Use them from Claude Code or Codex

Every page ends with a prompt you can paste into Claude Code or Codex, opened
in this repository. The agent runs the same commands and explains the output.
It does not upload anything or start a training job unless you ask it to.

## What the demos do not show

The score in these demos measures whether an answer names the right citation,
repeats the source's key words and gives the right Yes/No verdict. It does not
show that an answer is legally correct, and it does not make a model
compliant. See [What regllm can and cannot do](../scope.md).
