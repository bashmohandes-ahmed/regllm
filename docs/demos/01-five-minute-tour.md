# Demo 1: Five-minute tour

**For:** anyone new to regllm. **Time:** 5 minutes. **Needs:** uv. No cloud
account, no credentials, no network after the first install.

You will turn five short US federal regulations into training and test
records, check them, write them in the format Hugging Face TRL reads, and
score a set of hand-written sample answers.

## 1. Run the whole path

```bash
make try
```

Expected output (the first run also prints uv installing dependencies):

```text
uv run regllm build examples/corpus -o out/try/records
provisions: 5
records:    21 kept, 0 rejected (train 10, eval 11)
grounding:  template 0.6, llm 0.3, human 0
written to: out/try/records
uv run regllm validate out/try/records
21/21 records passed heuristic checks, with provisions
uv run regllm export out/try/records --to trl-sft -o out/try/trl-sft
target:     trl-sft
written to: out/try/trl-sft
  train.jsonl
  eval.jsonl
  provenance.jsonl
  README.md
next steps: out/try/trl-sft/README.md
uv run regllm eval examples/try/predictions.jsonl --records out/try/records
task                  n   score  citation  grounding  verdict
comparison            1   0.538     1.000      0.077        -
compliance_check      8   0.517     0.500      0.224    0.750
qa                    2   0.396     0.500      0.291        -
all                  11   0.497     0.545      0.223    0.750
```

Four commands ran:

1. **build** read the five files in `examples/corpus` and wrote 21
   question-and-answer records.
2. **validate** checked every record: it has a citation, no placeholder text,
   and its answer still matches the source.
3. **export** wrote the records in the format Hugging Face TRL reads.
4. **eval** scored the answers in `examples/try/predictions.jsonl`. They were
   written by hand, some right and some wrong, so the score is mixed.

## 2. Look at one record

```bash
uv run python -I -c 'import json
r = json.loads(open("out/try/records/records.jsonl").readlines()[4])
for key in ("id", "task", "split", "citations", "provenance"): print(f"{key}: {r[key]}")
print("question:", r["messages"][-1]["content"].splitlines()[-1])
print("reference:", r["reference"])'
```

Expected output:

```text
id: qa-3d44a2815ad66de6
task: qa
split: eval
citations: ['31 CFR 1010.311']
provenance: {'31 CFR 1010.311': 'sha256:8ca325d5da20ec4b72ca92d9fc10749195e1e9c8bc8bb9347871362952e1a798'}
question: What does 31 CFR 1010.311 (Filing obligations for reports of transactions in currency) require?
reference: 31 CFR 1010.311 requires the following:
- “Each financial institution other than a casino shall file a report of each deposit, ... of more than $10,000, except as otherwise provided in this section.”
- “In the case of the U.S. Postal Service, the obligation contained in the preceding sentence shall not apply to payments or transfers made solely in connection with the purchase of postage or philatelic products.”
```

Every record has:

- a **question** (the full prompt also includes the provision text);
- a **reference** answer, quoted from the source, never invented;
- the **citations** it is based on;
- a **provenance** hash: a fingerprint of the exact source text;
- a **split**: `train` for training, `eval` for testing.

## 3. Check the provenance hashes

The hash is a SHA-256 of the provision text, with whitespace evened out. This
command recomputes it for every record:

```bash
uv run python -I -c 'import json
from regllm.schema import text_hash
texts = {p["provision_id"]: p["text"] for p in map(json.loads, open("out/try/records/provisions.jsonl"))}
for r in map(json.loads, open("out/try/records/records.jsonl")):
    for c, h in r["provenance"].items(): assert h == text_hash(texts[c]), (r["id"], c)
print("every provenance hash matches the provision text it names")'
```

Expected output:

```text
every provenance hash matches the provision text it names
```

Every exported folder carries the same hashes in `provenance.jsonl`, one line
per training or test row:

```bash
head -n 1 out/try/trl-sft/provenance.jsonl
```

```text
{"file": "train.jsonl", "line": 1, "regllm_id": "qa-152237ffce104c9f", "task": "qa", "split": "train", "citations": ["12 CFR 1005.2"], "provenance": {"12 CFR 1005.2": "sha256:f2188761550012ae47188ad9b13e2cf2c72348490f21808cb9ddf27480e84a49"}, "source_urls": ["https://www.ecfr.gov/on/2026-12-17/title-12/section-1005.2"]}
```

## 4. See the train/eval split

```bash
uv run regllm stats out/try/records
```

```text
records: 21
provisions_cited: 5
by_task: compliance_check=11, qa=5, definition=3, comparison=2
by_split: eval=11, train=10
by_generator: template=21
by_jurisdiction: US=21
by_position: ships=21
```

The split is made per provision, not per record. A provision is either used
for training or held back for testing, never both:

```bash
uv run python -I -c 'import json
from collections import Counter
seen = Counter()
for r in map(json.loads, open("out/try/records/records.jsonl")):
    for c in r["citations"]: seen[c, r["split"]] += 1
for (c, split), n in sorted(seen.items()): print(f"{c:20} {split:5} {n} records")'
```

```text
12 CFR 1005.2        train 4 records
17 CFR 240.10b-5     train 4 records
17 CFR 240.14a-9(a)  train 3 records
31 CFR 1010.311      eval  6 records
31 CFR 1010.313      eval  6 records
```

So a model is never tested on a rule it was trained on.

## 5. Read the score table

The last table from `make try` scores each answer from 0 to 1 on three things:

| Column | What it checks |
| --- | --- |
| `citation` | Does the answer name the provision it should cite? |
| `grounding` | How many of the reference answer's key words appear in the answer? |
| `verdict` | For Yes/No questions, is the Yes or No right? |
| `score` | The weighted total: 0.4 verdict, 0.3 citation, 0.3 grounding (when there is no verdict, citation and grounding count equally) |

The `all` row is the average over the 11 test records: 0.497.

> **What to say**
>
> regllm turned five regulations into 21 question-and-answer records. Every
> record names its source and carries a fingerprint of the exact text it came
> from, and the rules used for testing are kept out of training. The score
> table checks citations, key words and Yes/No verdicts; it is a repeatable
> measure, not a judgment on the law.

## Use it from Claude Code or Codex

> Run `make try` in this repository. Then show me one record from
> `out/try/records/records.jsonl` and explain its question, reference answer,
> citations, provenance hash and split. Check that every provenance hash
> matches the provision text. Finally explain each column of the score table
> in plain words. Do not upload anything.

Next: [Demo 2: Your own regulation files](02-your-own-regulation-files.md).
