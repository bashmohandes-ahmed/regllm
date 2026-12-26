# Demo 2: Your own regulation files

**For:** compliance teams and platform architects. **Time:** 10 minutes.
**Needs:** uv. No cloud account, no credentials, no network after the first
install.

Many rulebooks can't be downloaded by a tool. Your firm holds its own copies.
This demo builds records from a folder of provision files, shows the citation
each record carries, and shows what happens when a rule changes.

The folder used here, [`docs/demos/fictional-rules`](fictional-rules/), holds
three short provisions of a made-up regulator, the "Northmere Conduct Office".
They are not real rules. Use them to see the shape, then point regllm at your
own files.

## 1. Look at one provision file

```bash
cat docs/demos/fictional-rules/ncr-4-1.md
```

```text
---
jurisdiction: ZZ
regulator: Northmere Conduct Office (fictional)
instrument: Northmere Conduct Rules (fictional)
provision_id: NCR 4.1
title: Complaint acknowledgement
source_url: https://example.org/northmere/ncr/4.1
source_licence: 'Fictional text written for the regllm demos. Not a real regulation. MIT licence.'
position: ships
retrieved_at: 2026-12-21
---
A firm must acknowledge a complaint in writing within five business days of
receiving it.

The acknowledgement must give the name of the person handling the complaint
and explain how the customer can contact that person.
```

The block between the `---` lines says what the provision is and where it came
from. The text below it is the provision itself. `provision_id` becomes the
citation in every record. `position` records whether the text may be shared
outside your firm; leave it out and regllm assumes the strictest setting,
`user-files` (inside your firm only). See [legal-positions.md](../legal-positions.md).

## 2. Build, check and count

```bash
uv run regllm build docs/demos/fictional-rules -o out/demo/my-rules
uv run regllm validate out/demo/my-rules
uv run regllm stats out/demo/my-rules
```

```text
provisions: 3
records:    18 kept, 0 rejected (train 12, eval 6)
grounding:  template 0.6, llm 0.3, human 0
written to: out/demo/my-rules
18/18 records passed heuristic checks, with provisions
records: 18
provisions_cited: 3
by_task: compliance_check=12, qa=3, comparison=2, definition=1
by_split: train=12, eval=6
by_generator: template=18
by_jurisdiction: ZZ=18
by_position: ships=18
```

## 3. See the citations

```bash
uv run python -I -c 'import json
for r in map(json.loads, open("out/demo/my-rules/records.jsonl")):
    print(r["split"], r["task"], r["citations"][0], "|", r["messages"][-1]["content"].splitlines()[-1][:70])'
```

```text
train qa NCR 4.1 | What does NCR 4.1 (Complaint acknowledgement) require?
train compliance_check NCR 4.1 | Statement: “A firm must acknowledge a complaint in writing within five
train compliance_check NCR 4.1 | Statement: “A firm need not acknowledge a complaint in writing within 
train compliance_check NCR 4.1 | Statement: “The acknowledgement must give the name of the person handl
train compliance_check NCR 4.1 | Statement: “The acknowledgement need not give the name of the person h
train qa NCR 4.2 | What does NCR 4.2 (Final response) require?
train definition NCR 4.2 | Under NCR 4.2, what does the term “Final response” mean?
train compliance_check NCR 4.2 | Statement: “A firm shall send a final response within thirty business 
train compliance_check NCR 4.2 | Statement: “A firm shall not send a final response within thirty busin
train compliance_check NCR 4.2 | Statement: “A firm shall not charge the customer a fee for handling a 
train compliance_check NCR 4.2 | Statement: “A firm shall charge the customer a fee for handling a comp
eval qa NCR 4.3 | What does NCR 4.3 (Complaint records) require?
eval compliance_check NCR 4.3 | Statement: “A firm must keep a record of each complaint and of its fin
eval compliance_check NCR 4.3 | Statement: “A firm need not keep a record of each complaint and of its
eval compliance_check NCR 4.3 | Statement: “The firm is required to make these records available to th
eval compliance_check NCR 4.3 | Statement: “The firm is not required to make these records available t
train comparison NCR 4.1 | Compare what NCR 4.1 (Complaint acknowledgement) and NCR 4.2 (Final re
eval comparison NCR 4.2 | Compare what NCR 4.2 (Final response) and NCR 4.3 (Complaint records)
```

Each Yes/No check comes in a pair: the rule as written ("must") and the rule
turned around ("need not"). The model has to tell them apart. All records for
NCR 4.3 went to the eval split, so they are held back for testing.

One record in full:

```bash
uv run python -I -c 'import json
r = [json.loads(l) for l in open("out/demo/my-rules/records.jsonl")][6]
print(json.dumps({k: r[k] for k in ("id", "task", "split", "citations", "provenance", "reference")}, indent=2, ensure_ascii=False))
print("source_url:", r["metadata"]["source_urls"][0])'
```

```text
{
  "id": "definition-935136135588d947",
  "task": "definition",
  "split": "train",
  "citations": [
    "NCR 4.2"
  ],
  "provenance": {
    "NCR 4.2": "sha256:b5e08373ce5a672fbdb1d14a287e84a9c32d853e13dbfad51e9d4f1f2f07d41b"
  },
  "reference": "NCR 4.2 defines it as follows: “\"Final response\" means a written reply that accepts or rejects a complaint and gives the reasons.”"
}
source_url: https://example.org/northmere/ncr/4.2
```

## 4. Change a rule and watch the hash check catch it

Suppose the regulator changes NCR 4.1 from "five business days" to "ten
business days". Make that change in a copy of the folder and rebuild:

```bash
cp -R docs/demos/fictional-rules out/demo/changed-rules
sed -i.bak 's/within five business days/within ten business days/' out/demo/changed-rules/ncr-4-1.md
rm out/demo/changed-rules/ncr-4-1.md.bak
uv run regllm build out/demo/changed-rules -o out/demo/changed-build
```

```text
provisions: 3
records:    18 kept, 0 rejected (train 12, eval 6)
grounding:  template 0.6, llm 0.3, human 0
written to: out/demo/changed-build
```

The fingerprint of NCR 4.1 is now different:

```bash
grep -o '"NCR 4.1": "sha256:[0-9a-f]*"' out/demo/my-rules/records.jsonl | sort -u
grep -o '"NCR 4.1": "sha256:[0-9a-f]*"' out/demo/changed-build/records.jsonl | sort -u
```

```text
"NCR 4.1": "sha256:0121513dc79a9d0eb951cc5fa4c4db34e4e073916d33d1906ac674b35ea006c4"
"NCR 4.1": "sha256:3b3d9369bfb22ef237ea0675efb6e5a2c4c2b41f4c886c1b2890e2236c6c2815"
```

Now check the old records against the new text:

```bash
uv run regllm validate out/demo/my-rules --provisions out/demo/changed-build/provisions.jsonl
```

```text
FAIL qa-9878714b37cf053f [provenance] source text changed since generation for: ['NCR 4.1']
FAIL compliance_check-318c144c00dd0ddc [provenance] source text changed since generation for: ['NCR 4.1']
FAIL compliance_check-e0a2686bce1d2a7f [provenance] source text changed since generation for: ['NCR 4.1']
FAIL compliance_check-22a1f61d103bfd8b [provenance] source text changed since generation for: ['NCR 4.1']
FAIL compliance_check-9edc3322483ae7f1 [provenance] source text changed since generation for: ['NCR 4.1']
FAIL comparison-fb35e9c5bc0a2761 [provenance] source text changed since generation for: ['NCR 4.1']
12/18 records passed heuristic checks, with provisions
```

The command exits with status 1. The six records built from the old NCR 4.1
are flagged. The twelve records for the provisions that did not change still
pass.

## Using your own files

- Write one file per provision, in the format above, in one folder. `.md` and
  `.txt` files with that header work, and so do `.json` and `.jsonl` files
  (see [schema.md](../schema.md)).
- For the FCA, MAS, SEBI, RBI, IFSCA and the Gulf regulators, regllm has
  named sources that read files you obtained yourself and never contact the
  site, for example `regllm build --offline --source fca --path my-export/ -o out/`.
  See [sources.md](../sources.md).
- Read a sample of the records yourself before you train on them.

> **What to say**
>
> regllm read three provision files from a folder and wrote 18 records, each
> naming the provision it came from. Every record carries a fingerprint of the
> exact text, so when a rule changes, the records built from the old wording
> are flagged and the rest still pass.

## Use it from Claude Code or Codex

> In this repository, build regllm records from the provision files in
> `docs/demos/fictional-rules` (they are fictional). Validate them, list each
> record's split, task and citation, and show one record in full. Then copy
> the folder, change "five business days" to "ten business days" in
> `ncr-4-1.md`, rebuild the copy, and validate the original records against
> the new provisions. Explain in plain words which records were flagged and
> why. Do not upload anything.

To use your own files instead, replace the folder in the prompt with yours,
for example: "Here are regulation files we downloaded ourselves, in
`./our-rules`. Turn them into provision files like those in
`docs/demos/fictional-rules`, then build and validate records from them."

Next: [Demo 3: One dataset, many services](03-one-dataset-many-services.md).
