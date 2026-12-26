"""The bundle matches what sample-nova-multi-turn-rl-infra and the Nova Forge SDK expect.

Checked against the sample at commit 5a60e86 (custom-environments/my-custom-env)
and amzn-nova-forge 1.4.11 (CustomEnvironment.validate and the RFT multi-turn
dataset schema).
"""

import filecmp
import json
import os

import pytest

from regllm.environments import load_split, record_from_json

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


@pytest.fixture
def bundled(records_dir, tmp_path, script):
    bundler = script("aws-nova-forge/bundle.py", "regllm_nova_bundle_test")
    env_dir = bundler.bundle(records_dir, tmp_path)
    return bundler, env_dir, tmp_path


def sdk_validate(env_path: str) -> bool:
    """The checks of amzn_nova_forge CustomEnvironment.validate(), restated.

    pyproject.toml must exist, and ``def load_environment`` must appear in a
    non-dunder .py file at the root, in src/, or in the <env-id with _> folder.
    """
    if not os.path.isfile(os.path.join(env_path, "pyproject.toml")):
        return False
    sanitized = os.path.basename(env_path.rstrip("/")).replace("-", "_")
    for folder in (env_path, os.path.join(env_path, "src"), os.path.join(env_path, sanitized)):
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            if name.endswith(".py") and not name.startswith("__"):
                with open(os.path.join(folder, name)) as fh:
                    if "def load_environment" in fh.read():
                        return True
    return False


def test_layout_matches_the_sample(bundled):
    _, env_dir, root = bundled
    assert env_dir == root / "custom-environments" / "regllm-env"
    pkg = env_dir / "regllm_env"
    # Same shape as custom-environments/my-custom-env/my_custom_env/{__init__,my_custom_env}.py
    assert (pkg / "regllm_env.py").is_file()
    assert "load_environment" in (pkg / "__init__.py").read_text()
    assert "def load_environment(" in (pkg / "regllm_env.py").read_text()
    assert sdk_validate(str(env_dir))


def test_sdk_validation_would_reject_init_only(tmp_path):
    # Guards the reason regllm_env.py exists: the SDK skips __init__.py.
    env = tmp_path / "x-env"
    (env / "x_env").mkdir(parents=True)
    (env / "pyproject.toml").write_text("[project]\nname='x'\n")
    (env / "x_env" / "__init__.py").write_text("def load_environment(): ...\n")
    assert not sdk_validate(str(env))


def test_pyproject_is_self_contained(bundled):
    _, env_dir, _ = bundled
    text = (env_dir / "pyproject.toml").read_text()
    assert 'name = "regllm-env"' in text
    assert 'build-backend = "hatchling.build"' in text
    assert 'packages = ["regllm_env", "regllm"]' in text
    # verifiers comes from the starter kit; nothing is fetched from GitHub.
    assert "verifiers" not in text.split("dependencies")[1].split("]")[0]
    assert "git+" not in text


def test_bundle_vendors_regllm_and_env_unchanged(bundled):
    _, env_dir, _ = bundled
    for src, dst in (
        (os.path.join(REPO, "regllm"), env_dir / "regllm"),
        (os.path.join(REPO, "integrations", "verifiers", "regllm_env"), env_dir / "regllm_env"),
    ):
        cmp = filecmp.dircmp(src, dst, ignore=["__pycache__", "data"])
        assert not cmp.diff_files and not cmp.left_only


def test_training_data_uses_the_sdk_schema(bundled, records_dir):
    _, env_dir, root = bundled
    for name, split in (("training-data.jsonl", "train"), ("eval-data.jsonl", "eval")):
        rows = [json.loads(line) for line in (root / name).read_text().splitlines()]
        records = load_split(records_dir, split)
        assert len(rows) == len(records)
        for row, record in zip(rows, records, strict=True):
            assert set(row) == {"id", "metadata"}
            meta = row["metadata"]
            assert isinstance(meta["prompt"], list) and isinstance(meta["answer"], str)
            assert isinstance(meta["task"], str) and isinstance(meta["info"], dict)
            assert meta["info"]["citations"] == record.citations
            assert record_from_json(meta["info"]["record"]) == record
    packaged = env_dir / "regllm_env" / "data" / "records.jsonl"
    assert load_split(packaged, "all") == load_split(records_dir, "all")


def test_bundle_rejects_records_without_train(tmp_path, script):
    bundler = script("aws-nova-forge/bundle.py", "regllm_nova_bundle_test2")
    (tmp_path / "records.jsonl").write_text("")
    with pytest.raises(ValueError, match="no train records"):
        bundler.bundle(tmp_path, tmp_path / "dest")


def test_bundle_reports_missing_records(tmp_path, capsys, script):
    bundler = script("aws-nova-forge/bundle.py", "regllm_nova_bundle_missing")
    missing = tmp_path / "missing"
    out = tmp_path / "bundle"
    assert bundler.main([str(missing), "--dest", str(out)]) == 1
    assert capsys.readouterr().err.splitlines() == [
        f"bundle.py: error: records file not found: {missing}"
    ]
    assert not out.exists()


def test_bundle_reports_empty_records(tmp_path, capsys, script):
    bundler = script("aws-nova-forge/bundle.py", "regllm_nova_bundle_empty")
    records = tmp_path / "records.jsonl"
    records.touch()
    out = tmp_path / "bundle"
    assert bundler.main([str(records), "--dest", str(out)]) == 1
    assert capsys.readouterr().err.splitlines() == [
        f"bundle.py: error: no train records in {records}"
    ]
    assert not out.exists()
