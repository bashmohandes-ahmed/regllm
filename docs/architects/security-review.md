# Security review pack

This page answers the questions an architecture or security review board
usually asks. Each answer says how you can check it yourself. It describes
regllm 0.1.0 at the commit that added this page. Re-check when you take a new
version.

## Summary

| Question | Answer |
| --- | --- |
| What is it? | A Python command-line tool (MIT licence). No server, no daemon, no hosted service, no account |
| Where does it run? | On your laptop, VM, CI runner or container, inside your network |
| Does it call out? | Only when you ask. `regllm fetch` contacts the official regulation site you name, and `--llm-model` calls the model API you name. `--offline` blocks both. See [Network egress](#network-egress) |
| Does it store secrets? | No. It reads no credentials. Vendor credentials stay with the vendor's CLI or SDK |
| Telemetry? | None in regllm |
| What does it write? | Plain JSON Lines, JSON, Python and markdown files in the output directory you name |
| Does it train models? | No. It prepares files. Training runs on your chosen service, under your account |
| Can its score sign off a model? | No. See [Grader limits](#grader-limits) |

## Network egress

| Command | Outbound connections | Data sent |
| --- | --- | --- |
| `regllm fetch --source` `ecfr`, `eurlex`, `uk-legislation`, `sg-statutes`, `india-code`, `br-planalto`, `br-bcb`, `jp-egov`, `au-frl`, `uae-cma`, `vara`, `ksa-cma` (or `build` with those flags and no `--path`) | That source's official site, through your proxy if set | HTTP GET requests for public pages; nothing about you except the `regllm` User-Agent |
| `regllm fetch` / `build` with `--path`, or `--source` `fca`, `mas`, `sebi`, `rbi`, `ifsca`, `br-cvm`, `jp-fsa`, `jp-jlt`, `uae-federal`, `cbuae`, `dfsa`, `difc`, `adgm`, `ksa-boe` or `sama` | None | None |
| `regllm build` on a local corpus | None | None |
| Any command with `--offline` or `REGLLM_OFFLINE=1` | None; network sources refuse to start | None |
| `regllm build --llm-model <model>` (needs the `llm` extra) | The model API you name, via `litellm`. On import, `litellm` also fetches a model list from `raw.githubusercontent.com`; set `LITELLM_LOCAL_MODEL_COST_MAP=True` to stop that | Provision text and the prompt, to the model API |
| `regllm validate`, `regllm stats` | None | None |
| `regllm export` | None | None. Upload is a separate step you run with the vendor's tools |
| `regllm eval` | None | None |
| Installing the package | Your package index or mirror, unless you use a wheelhouse | Package requests only |

`REGLLM_OFFLINE` accepts `1`, `true`, `yes` and `on` for offline mode;
`0`, `false`, `no`, `off`, an empty value or an unset variable mean online.
Values are case-insensitive and surrounding whitespace is ignored. Any other
value is an error before a network source starts.

Generated grader code runs in your cloud account, not on the machine running
regllm. Only one optional file makes calls: `lambda_grader/rlaif_handler.py`
calls Amazon Bedrock `converse` in your own account. The full list is in
[overview.md](overview.md#which-code-makes-network-calls).

How to check:

```bash
grep -rnE "urllib|requests|httpx|http\.client|socket|litellm|boto3|urlopen" regllm/
docker run --rm --network none ... regllm build ...    # works with networking off
```

`tests/test_try_path.py` runs build, validate, export and eval with Python's
`socket` functions replaced by ones that fail, so any network call would fail
the test suite.

## Data at rest

| File | Contents | Sensitive? |
| --- | --- | --- |
| `provisions.jsonl` | The regulation text you supplied, with source URL, licence and a SHA-256 hash | Only as sensitive as your input |
| `records.jsonl` (and `rejected.jsonl` if any records fail checks) | Questions and reference answers built from that text | As above |
| Export directory | Service-format JSONL, grader code, `README.md`, `provenance.jsonl` | As above |

regllm does not encrypt its output. It relies on your disk, file share or
bucket encryption. It adds no personal data. If your source files contain
personal or confidential data, so will the output.

Content licensing is a separate question from security. Some sources may be
used only inside your firm. See [legal-positions.md](../legal-positions.md).

## Secrets

- regllm reads no credentials and writes none.
- Uploads and training use the vendor's own CLI or SDK (`aws`, `az`,
  `gcloud`, the OpenAI SDK pointed at Azure). Their normal credential chains
  apply: IAM roles, managed identities, workload identity.
- The generated `README.md` files show placeholders such as `api_key="<key>"`.
  Replace them with your standard secret source, such as environment
  variables from a vault or managed identity. Do not paste keys into files.
- With `--llm-model`, `litellm` reads the model provider's key from its usual
  environment variable. regllm does not see or store it.

## Dependencies and licences

Licences are taken from each package's metadata, as installed from `uv.lock`.

| Group | Package | Licence |
| --- | --- | --- |
| Required | `PyYAML` 6.0.5 | MIT |
| Required | Python standard library | PSF |
| Extra `llm` | `litellm` 1.114.2 and about 65 transitive packages | `litellm`: MIT. Mostly MIT, BSD and Apache-2.0. Weak copyleft: `certifi` (MPL-2.0), `tqdm` (MPL-2.0 AND MIT). Also `regex` (Apache-2.0 AND CNRI-Python) |
| Development only | `pytest`, `ruff` | MIT |

The core install is two packages: regllm and PyYAML. Leave out the `llm`
extra unless you plan to generate records with a model.

To list them yourself:

```bash
uv export --frozen --no-dev --format requirements.txt               # core
uv export --frozen --no-dev --all-extras --format requirements.txt  # with extras
```

## SBOM

Produce it yourself, offline. Nothing is sent to an outside service.

```bash
make sbom
# runs: uv export --frozen --no-dev --format cyclonedx1.5 --preview-features sbom-export -o out/sbom.cdx.json
```

uv marks this format as experimental. It records names, versions and package
URLs, but not licences. To add licences, install into a clean environment and
run your firm's scanner, or the CycloneDX tool for Python environments
(`cyclonedx-py environment`, from the `cyclonedx-bom` package). We did not run
that tool.

## Supply chain

| Control | Where |
| --- | --- |
| Locked versions with SHA-256 hashes | `uv.lock`; `uv export` keeps the hashes; installs use `--require-hashes` |
| Base images pinned by digest | `Dockerfile` (`PYTHON_IMAGE`, `UV_IMAGE`) |
| CI actions pinned by commit SHA | `.github/workflows/ci.yml` |
| Container runs as non-root (uid 10001) with no network needed | `Dockerfile` |
| No published packages or images | You build from source you mirrored. See [install-offline.md](install-offline.md) |

## Deterministic output

- Template generation has no randomness. The train/eval split is a SHA-256
  hash of each provision's citation. Two builds from the same input give
  byte-identical files. We checked this for `build` and for an export.
- Record ids are derived from the record content.
- Records made with `--llm-model` are not deterministic. They are marked
  `generator: llm:<model>` so you can filter them.

## Grader limits

The grader is the same scoring rule on every service. It is **lexical and
deterministic, and it does not judge legal correctness.**

| It checks | It does not check |
| --- | --- |
| Whether the expected citations are named (0.3) | Whether the legal reasoning is right |
| How many of the reference answer's key words appear (0.3) | Whether different wording means the same thing |
| Whether a Yes/No verdict matches the reference (0.4, compliance checks only) | Facts outside the provision the record was built from |

Tasks without a Yes/No verdict split the whole score between citation and
key words. A wrong answer that uses the right words can score well, and a correct answer
in different words can score badly. Treat the score as one signal. Your
compliance and legal teams decide whether a model is fit for use. See
[scope.md](../scope.md).

The optional rubric graders (`grader_score_model.json` on Azure,
`rlaif_handler.py` on AWS) ask a model to judge. They are not deterministic,
and they send answers to that model in your account.

## Provenance

Every export writes `provenance.jsonl`, one line per row written:

```json
{"file": "train.jsonl", "line": 1, "regllm_id": "qa-…", "task": "qa", "split": "train",
 "citations": ["12 CFR 1005.2"], "provenance": {"12 CFR 1005.2": "sha256:…"},
 "source_urls": ["https://www.ecfr.gov/current/title-12/section-1005.2"]}
```

The hash is of the whitespace-normalised source text, so you can show which
version of a provision a training row came from. Keep this file with the
training data in your model risk records.
