import json
from pathlib import Path

import yaml

from regllm.environments import load_split
from regllm.export.scoring_source import load_module
from regllm.graders import grade

HERE = Path(__file__).resolve().parent.parent
TREE = HERE / "gym"
SERVER = Path("resources_servers") / "regllm"


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_install_writes_rows_and_scoring_core(records_dir, tmp_path, script):
    install = script("nemo-gym/install.py", "regllm_nemo_install_test")
    counts = install.install(records_dir, tmp_path, commit="abc123")
    train = load_split(records_dir, "train")
    evals = load_split(records_dir, "eval")
    assert counts == {"example.jsonl": 5, "train.jsonl": len(train), "validation.jsonl": len(evals)}

    data = tmp_path / SERVER / "data"
    for row, record in zip(_rows(data / "train.jsonl"), train, strict=True):
        assert row["responses_create_params"]["input"] == record.messages
        assert row["agent_ref"] == {"type": "responses_api_agents", "name": "regllm_agent"}
        assert row["record_id"] == record.id
        assert row["task_type"] == record.task
        assert row["reference"] == record.reference
        assert row["citations"] == record.citations
        assert row["citation_hashes"] == record.provenance

    examples = _rows(data / "example.jsonl")
    kinds = {r["task_type"] for r in examples}
    assert kinds == {"qa", "definition", "compliance_check", "comparison"}
    checks = [r for r in examples if r["task_type"] == "compliance_check"]
    verdicts = {r["reference"].split(".")[0] for r in checks}
    assert verdicts == {"Yes", "No"}

    source = (tmp_path / SERVER / "scoring_core.py").read_text()
    assert source.startswith(install.REGLLM_HEADER)
    assert "at commit abc123 (MIT licence)" in source
    core = load_module(source, "regllm_core_t")
    for record in train + evals:
        for reply in (record.reference, "Yes.", "", "See " + record.citations[0]):
            got = core.score(record.task, record.reference, record.citations, reply)
            assert got == grade(record, reply).to_dict()


def test_install_copies_tree_and_swaps_header(records_dir, tmp_path, script):
    install = script("nemo-gym/install.py", "regllm_nemo_install_hdr")
    install.install(records_dir, tmp_path, nvidia_header=True, commit="abc123")
    for src in TREE.rglob("*"):
        rel = src.relative_to(TREE)
        if src.is_dir():
            continue
        skipped = any(p.startswith(".") or p == "__pycache__" for p in rel.parts)
        if skipped or rel.name == "ruff.toml":
            assert not (tmp_path / rel).exists(), rel
            continue
        dest = (tmp_path / src.relative_to(TREE)).read_text()
        text = src.read_text()
        if text.startswith(install.REGLLM_HEADER):
            assert dest == install.NVIDIA_HEADER + text[len(install.REGLLM_HEADER) :]
        else:
            assert dest == text
    assert (
        (tmp_path / SERVER / "scoring_core.py")
        .read_text()
        .startswith(install.ESPLORO_COPYRIGHT + install.NVIDIA_HEADER)
    )
    for path in (tmp_path / SERVER).rglob("*.py"):
        assert "MIT" not in path.read_text().splitlines()[1], path


def test_every_python_file_has_the_regllm_header():
    for path in TREE.rglob("*.py"):
        assert path.read_text().startswith(
            "# SPDX-FileCopyrightText: Copyright (c) 2026 Esploro Group\n"
        ), path


def test_configs_and_manifest_agree():
    server_cfg = yaml.safe_load((TREE / SERVER / "configs/regllm.yaml").read_text())
    server = server_cfg["regllm_resources_server"]["resources_servers"]["regllm"]
    assert server["entrypoint"] == "app.py" and server["domain"] == "knowledge"

    env_dir = TREE / "environments" / "regllm"
    env_cfg = yaml.safe_load((env_dir / "config.yaml").read_text())
    assert env_cfg["config_paths"] == ["resources_servers/regllm/configs/regllm.yaml"]
    agent = env_cfg["regllm_agent"]["responses_api_agents"]["simple_agent"]
    assert agent["resources_server"]["name"] == "regllm_resources_server"
    datasets = env_cfg["regllm_resources_server"]["resources_servers"]["regllm"]["datasets"]

    manifest = yaml.safe_load((env_dir / "manifest.yaml").read_text())
    assert manifest["name"] == "regllm" and manifest["resources_server"] == "regllm"
    assert manifest["domain"] == server["domain"]
    assert [(d["name"], d["type"], d["jsonl_fpath"]) for d in manifest["datasets"]] == [
        (d["name"], d["type"], d["jsonl_fpath"]) for d in datasets
    ]
    assert manifest["reward"] == {"range": [0.0, 1.0], "higher_is_better": True}


def test_verifier_fixture_cases_match_grade():
    from regllm.schema import Record

    path = TREE / SERVER / "tests" / "verifier_cases.jsonl"
    cases = _rows(path)
    assert {c["kind"] for c in cases} >= {"full_reward", "zero_reward", "malformed"}
    for case in cases:
        if case["kind"] == "malformed":
            continue
        req = case["request"]
        record = Record(
            id=req["record_id"],
            task=req["task_type"],
            messages=req["responses_create_params"]["input"],
            reference=req["reference"],
            citations=req["citations"],
            provenance={c: "sha256:" + "0" * 64 for c in req["citations"]},
        )
        reply = req["response"]["output"][0]["content"][0]["text"]
        assert grade(record, reply).score == case["expected_reward"]


def test_verifiers_agent_config_loads_regllm_env():
    cfg = yaml.safe_load((HERE / "verifiers_agent/regllm.yaml").read_text())
    agent = cfg["verifiers_agent"]["responses_api_agents"]["verifiers_agent"]
    assert agent["vf_env_id"] == "regllm-env"
    assert "records_path" in agent["vf_env_args"]


def test_explicit_verdict_fields_in_installed_core(records_dir, tmp_path, script):
    from dataclasses import replace

    install = script("nemo-gym/install.py", "regllm_nemo_install_labels")
    install.install(records_dir, tmp_path, commit="abc123")
    record = next(r for r in load_split(records_dir, "train") if r.task == "compliance_check")
    record = replace(
        record,
        reference="Escalate. " + record.citations[0],
        metadata=dict(record.metadata, labels=["approve", "escalate"], expected_label="escalate"),
    )
    row = install.gym_row(record)
    core = load_module((tmp_path / SERVER / "scoring_core.py").read_text())
    assert row["labels"] == record.metadata["labels"]
    assert row["expected_label"] == "escalate"
    for answer in (record.reference, "approve.", "escalated."):
        assert (
            core.score(
                row["task_type"],
                row["reference"],
                row["citations"],
                answer,
                row["labels"],
                row["expected_label"],
            )
            == grade(record, answer).to_dict()
        )


def test_cross_jurisdiction_rows_score_like_grade(records_dir, tmp_path, script):
    from dataclasses import replace

    install = script("nemo-gym/install.py", "regllm_nemo_install_jurisdictions")
    install.install(records_dir, tmp_path, commit="abc123")
    plain = next(r for r in load_split(records_dir, "all") if len(r.citations) == 2)
    assert "citation_jurisdictions" not in install.gym_row(plain)
    jurisdictions = dict(zip(plain.citations, ("UK", "AE"), strict=True))
    record = replace(plain, metadata={"citation_jurisdictions": jurisdictions})
    row = install.gym_row(record)
    core = load_module((tmp_path / SERVER / "scoring_core.py").read_text())
    for answer, citation in ((plain.citations[0], 0.0), (" and ".join(plain.citations), 1.0)):
        got = core.score(
            row["task_type"],
            row["reference"],
            row["citations"],
            answer,
            row.get("labels"),
            row.get("expected_label"),
            row["citation_jurisdictions"],
        )
        assert got == grade(record, answer).to_dict()
        assert got["citation"] == citation


def test_install_reports_missing_records(tmp_path, capsys, script):
    install = script("nemo-gym/install.py", "regllm_nemo_install_missing")
    missing = tmp_path / "missing"
    out = tmp_path / "gym"
    assert install.main([str(missing), "--gym-dir", str(out)]) == 1
    assert capsys.readouterr().err.splitlines() == [
        f"install.py: error: records file not found: {missing}"
    ]
    assert not out.exists()
