import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

import regllm.generate.llm as llm
import regllm.pipeline as pipeline
from regllm.checks import CheckFailure, CheckReport
from regllm.cli import main
from regllm.errors import EmptyOutputError
from regllm.generate import TemplateConfig
from regllm.generate.templates import TemplateGenerator
from regllm.pipeline import BuildConfig, assign_splits, build
from regllm.schema import read_provisions, read_records, write_jsonl
from regllm.sources import LocalTextAdapter
from tests.conftest import make_provision


def test_build_examples_end_to_end(examples_dir, tmp_path):
    result = build([LocalTextAdapter(examples_dir)], out_dir=tmp_path)
    records = read_records(tmp_path / "records.jsonl")
    provisions = read_provisions(tmp_path / "provisions.jsonl")
    assert records and len(records) == len(result.records)
    assert {p.citation for p in provisions} >= {c for r in records for c in r.citations}
    assert {r.split for r in records} == {"train", "eval"}


def test_build_closed_book_applies_to_llm_records(examples_dir, monkeypatch):
    import regllm.generate.llm as llm

    provision = next(iter(LocalTextAdapter(examples_dir).provisions()))
    reply = {
        "question": "What is the requirement?",
        "answer": f"{provision.citation}: {provision.text}",
    }
    monkeypatch.setattr(
        llm,
        "_litellm_completion",
        lambda: lambda **_: {"choices": [{"message": {"content": json.dumps(reply)}}]},
    )
    result = build(
        [LocalTextAdapter(examples_dir)],
        BuildConfig(templates=TemplateConfig(include_context=False), llm_model="m"),
    )
    scenarios = [r for r in result.records if r.task == "scenario"]
    assert scenarios
    assert all(r.metadata["context"] == "closed_book" for r in result.records)
    assert all("Provision text" not in r.prompt for r in scenarios)
    by_citation = {p.citation: p for p in result.provisions}
    assert all(by_citation[r.citations[0]].text not in r.prompt for r in scenarios)


def test_splits_hold_out_whole_provisions(examples_dir):
    result = build([LocalTextAdapter(examples_dir)])
    train = {c for r in result.records if r.split == "train" for c in r.citations}
    evals = {c for r in result.records if r.split == "eval" for c in r.citations}
    assert train and evals
    assert not train & evals


def test_assign_splits_rejects_bad_fraction(examples_dir):
    with pytest.raises(ValueError):
        assign_splits([], 1.5)


def test_high_eval_fraction_keeps_training_data(examples_dir):
    result = build([LocalTextAdapter(examples_dir)], BuildConfig(eval_fraction=0.9))
    train = {c for r in result.records if r.split == "train" for c in r.citations}
    # Skip comparisons: an eval one may cite a training provision next to a held-out one.
    held_out = {
        r.citations[0] for r in result.records if r.split == "eval" and len(r.citations) == 1
    }
    assert train and held_out
    assert not train & held_out


@pytest.mark.parametrize("value", ["1", "1.5", "-0.1", "nan"])
def test_cli_build_names_eval_fraction_flag(examples_dir, tmp_path, capsys, value):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out), f"--eval-fraction={value}"]) == 1
    err = capsys.readouterr().err
    assert "--eval-fraction must be at least 0 and less than 1" in err
    assert f"got {float(value)}" in err
    assert not out.exists()


def test_empty_source_fails_loudly(tmp_path):
    with pytest.raises(EmptyOutputError, match="no provisions"):
        build([LocalTextAdapter(tmp_path)])


def test_no_generated_records_fails_loudly(tmp_path):
    (tmp_path / "p.md").write_text(
        "---\njurisdiction: US\nregulator: R\ninstrument: I\nprovision_id: X\ntitle: T\n"
        "source_url: https://www.ecfr.gov/x\nsource_licence: Public domain\n---\nReserved\n"
    )
    config = BuildConfig(templates=TemplateConfig(templates=("definition",)))
    with pytest.raises(EmptyOutputError, match="no records were generated"):
        build([LocalTextAdapter(tmp_path)], config)


def test_all_rejected_fails_loudly(examples_dir, monkeypatch):
    def reject_all(records, provisions):
        return CheckReport(failed=[(r, [CheckFailure("grounded", "forced")]) for r in records])

    monkeypatch.setattr(pipeline, "run_checks", reject_all)
    with pytest.raises(EmptyOutputError, match="failed the heuristic checks"):
        build([LocalTextAdapter(examples_dir)])


def test_cli_validate_rejects_duplicate_provision_id(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    path = out / "provisions.jsonl"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    with path.open("a", encoding="utf-8") as fh:
        fh.write(first + "\n")

    assert main(["validate", str(out / "records.jsonl"), "--provisions", str(path)]) == 1
    assert "duplicate provision_id" in capsys.readouterr().err


def test_cli_build_validate_stats(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    assert "records:" in capsys.readouterr().out
    assert main(["validate", str(out)]) == 0
    assert "with provisions" in capsys.readouterr().out
    assert main(["stats", str(out / "records.jsonl"), "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["records"] > 0
    assert stats["by_generator"] == {"template": stats["records"]}
    assert stats["by_jurisdiction"] == {"US": stats["records"]}


@pytest.mark.parametrize("use_directory", [False, True])
def test_cli_validate_explicit_provisions_file_or_folder(
    examples_dir, tmp_path, capsys, use_directory
):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    capsys.readouterr()
    provisions = out if use_directory else out / "provisions.jsonl"
    assert main(["validate", str(out), "--provisions", str(provisions)]) == 0
    assert "with provisions" in capsys.readouterr().out


@pytest.mark.parametrize("use_directory", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_cli_validate_explicit_provisions_missing_or_empty(
    examples_dir, tmp_path, capsys, use_directory, empty
):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    capsys.readouterr()
    folder = tmp_path / "other"
    folder.mkdir()
    path = folder / "provisions.jsonl"
    if empty:
        path.write_text("")
    provisions = folder if use_directory else path
    assert main(["validate", str(out), "--provisions", str(provisions)]) == 1
    message = "no provisions read from" if empty else "provisions file not found:"
    assert capsys.readouterr().err.strip() == f"regllm: error: {message} {path}"


def test_cli_validate_without_implicit_provisions(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    capsys.readouterr()
    (out / "provisions.jsonl").unlink()
    assert main(["validate", str(out)]) == 0
    assert "without provisions (citations unverified)" in capsys.readouterr().out


def test_cli_validate_flags_bad_record(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    main(["build", str(examples_dir), "-o", str(out)])
    path = out / "records.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["reference"] = "See [detailed analysis] for the answer."
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    capsys.readouterr()
    assert main(["validate", str(path)]) == 1
    assert "no_placeholders" in capsys.readouterr().err


def test_cli_out_is_a_file(examples_dir, tmp_path, capsys):
    built = tmp_path / "built"
    assert main(["build", str(examples_dir), "-o", str(built)]) == 0
    out = tmp_path / "outfile"
    out.write_text("keep me")
    for command in (
        ["build", str(examples_dir)],
        ["export", str(built), "--to", "trl-sft"],
        ["fetch", "--offline", "--source", "ecfr", "--select", "title=17,part=240"],
    ):
        capsys.readouterr()
        assert main([*command, "-o", str(out)]) == 1
        assert capsys.readouterr().err == (
            f"regllm: error: output path {out} exists and is not a directory\n"
        )
    assert out.read_text() == "keep me"


def test_cli_out_below_a_file(examples_dir, tmp_path, capsys):
    (tmp_path / "outfile").write_text("")
    assert main(["build", str(examples_dir), "-o", str(tmp_path / "outfile" / "sub")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("regllm: error: ") and err.count("\n") == 1


def test_cli_build_empty_dir_exits_nonzero(tmp_path, capsys):
    assert main(["build", str(tmp_path), "-o", str(tmp_path / "out")]) == 1
    assert "no provisions" in capsys.readouterr().err
    assert not (tmp_path / "out" / "records.jsonl").exists()


@pytest.mark.parametrize("limit", ["-1", "0"])
def test_cli_build_rejects_non_positive_max_items(examples_dir, tmp_path, capsys, limit):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out), "--max-items", limit]) == 1
    assert f"max_items_per_template must be an integer of at least 1, got {limit}" in (
        capsys.readouterr().err
    )
    assert not (out / "records.jsonl").exists()


def test_cli_build_rejects_empty_templates(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out), "--templates", ","]) == 1
    assert "at least one template" in capsys.readouterr().err
    assert not (out / "records.jsonl").exists()


def test_cli_validate_empty_file_exits_nonzero(tmp_path, capsys):
    path = tmp_path / "records.jsonl"
    path.write_text("")
    assert main(["validate", str(path)]) == 1
    assert "no records" in capsys.readouterr().err


def test_console_entry_point_runs(examples_dir, tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "regllm",
            "build",
            str(examples_dir),
            "-o",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "regllm",
            "build",
            str(tmp_path / "x"),
            "-o",
            str(tmp_path / "o2"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "error" in proc.stderr


def test_stats_counts_list_valued_jurisdiction(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    records[0]["metadata"]["jurisdiction"] = ["US", "EU"]
    records[1]["metadata"]["jurisdiction"] = 7
    listing = tmp_path / "list.jsonl"
    listing.write_text("".join(json.dumps(r) + "\n" for r in records))
    capsys.readouterr()

    assert main(["stats", str(listing)]) == 0
    output = capsys.readouterr().out
    jurisdictions = next(
        line for line in output.splitlines() if line.startswith("by_jurisdiction:")
    )
    assert f"US={len(records) - 1}" in jurisdictions
    assert "EU=1" in jurisdictions
    assert "unknown=1" in jurisdictions

    assert main(["stats", str(listing), "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["by_jurisdiction"] == {"US": len(records) - 1, "EU": 1, "unknown": 1}


def test_stats_rejects_non_object_metadata(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    record = json.loads((out / "records.jsonl").read_text().splitlines()[0])
    record["metadata"] = None
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(record) + "\n")
    assert main(["stats", str(bad)]) == 1
    assert "metadata must be a JSON object" in capsys.readouterr().err


def test_build_twice_with_output_inside_source_dir(examples_dir, tmp_path):
    import shutil

    src = tmp_path / "corpus"
    shutil.copytree(examples_dir, src)
    out = src / "out"

    assert main(["build", str(src), "-o", str(out)]) == 0
    first = (out / "records.jsonl").read_bytes()

    assert main(["build", str(src), "-o", str(out)]) == 0
    second = (out / "records.jsonl").read_bytes()
    assert second == first


def test_cli_fetch_keeps_an_earlier_fetch_unless_overwrite(tmp_path, capsys):
    first, second = tmp_path / "a.txt", tmp_path / "b.txt"
    first.write_text(
        "Article 1 A firm must keep records.\nArticle 2 A firm must report breaches.\n"
    )
    second.write_text("Article 7 A firm must train staff.\n")
    out = tmp_path / "corpus"
    path = out / "jp-fsa.jsonl"

    def fetch(source, *flags):
        args = ["--source", "jp-fsa", "--path", str(source), "--offline", "-o", str(out)]
        return main(["fetch", *args, *flags]), capsys.readouterr().err

    code, err = fetch(first)
    assert code == 0 and "already exists" not in err
    before = path.read_bytes()

    code, err = fetch(second)
    assert code == 1
    assert f"regllm: error: {path} already exists (2 provisions from an earlier fetch)" in err
    assert "--overwrite" in err and "-o folder" in err
    assert path.read_bytes() == before

    assert fetch(second, "--overwrite")[0] == 0
    (provision,) = read_provisions(path)
    assert "train staff" in provision.text


def test_cli_fetch_does_not_parse_the_earlier_file(tmp_path, capsys):
    source = tmp_path / "a.txt"
    source.write_text("Article 1 A firm must keep records.\n")
    path = tmp_path / "corpus" / "jp-fsa.jsonl"
    path.parent.mkdir()
    path.write_bytes(b"not JSON \xff\n\n")
    args = ["--source", "jp-fsa", "--path", str(source), "--offline", "-o", str(path.parent)]

    assert main(["fetch", *args]) == 1
    assert "(1 provision from an earlier fetch)" in capsys.readouterr().err


@pytest.mark.parametrize("use_alias", [True, False])
@pytest.mark.parametrize("use_directory", [True, False])
def test_cli_export_rejects_records_directory(
    examples_dir, tmp_path, capsys, use_directory, use_alias
):
    out = tmp_path / "build"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0

    records = out if use_directory else out / "records.jsonl"
    destination = out / ".." / out.name if use_alias else out

    original_files = {path.name: path.read_bytes() for path in out.iterdir()}
    capsys.readouterr()

    assert main(["export", str(records), "--to", "trl-sft", "-o", str(destination)]) == 1

    assert "folder that holds the records file" in capsys.readouterr().err
    assert not (out / "train.jsonl").exists()
    assert {path.name: path.read_bytes() for path in out.iterdir()} == original_files


@pytest.mark.parametrize("use_subdirectory", [True, False])
def test_cli_export_allows_separate_directory(examples_dir, tmp_path, use_subdirectory):
    built = tmp_path / "build"
    assert main(["build", str(examples_dir), "-o", str(built)]) == 0

    out = built / "export" if use_subdirectory else tmp_path / "export"

    assert main(["export", str(built), "--to", "trl-sft", "-o", str(out)]) == 0
    assert (out / "train.jsonl").is_file()
    assert (built / "records.jsonl").is_file()
    assert (built / "provisions.jsonl").is_file()


def test_build_config_grounding_thresholds_apply_and_are_reported(examples_dir, monkeypatch):
    answer = json.dumps({"question": "What should the firm do?", "answer": "Purple cats chase."})

    def completion(**kwargs):
        message = SimpleNamespace(content=answer, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    monkeypatch.setattr(llm, "_litellm_completion", lambda: completion)

    default = build([LocalTextAdapter(examples_dir)], BuildConfig(llm_model="m"))
    assert default.report.grounding_thresholds == {"template": 0.6, "llm": 0.3, "human": 0.0}
    assert default.report.failure_counts()["grounded"] == len(default.provisions)

    config = BuildConfig(llm_model="m", grounding_thresholds={"llm": 0})
    relaxed = build([LocalTextAdapter(examples_dir)], config)
    assert relaxed.report.grounding_thresholds == {"template": 0.6, "llm": 0.0, "human": 0.0}
    assert not relaxed.report.failed


def test_cli_grounding_threshold_applies_and_is_reported(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    flags = ["--grounding-threshold", "human=0.5", "--grounding-threshold", "llm=0.4"]
    assert main(["build", str(examples_dir), "-o", str(out), *flags]) == 0
    assert "grounding:  template 0.6, llm 0.4, human 0.5\n" in capsys.readouterr().out

    path = out / "records.jsonl"
    record = read_records(path)[0]
    record.generator = "human:reviewer"
    record.reference = "Approved because volatility exceeded quarterly capital targets."
    write_jsonl(path, [record])

    assert main(["validate", str(out)]) == 0
    capsys.readouterr()
    assert main(["validate", str(out), "--grounding-threshold", "human=0.5"]) == 1
    assert "need 50%" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["build", "validate"])
@pytest.mark.parametrize("spec", ["human", "human=high", "human=1.5", "human=nan", "robot=0.5"])
def test_cli_rejects_bad_grounding_threshold(examples_dir, tmp_path, capsys, command, spec):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    capsys.readouterr()
    target = [str(examples_dir), "-o", str(out)] if command == "build" else [str(out)]
    assert main([command, *target, "--grounding-threshold", spec]) == 1
    assert "grounding" in capsys.readouterr().err


class _TwoJurisdictions:
    name = "two-jurisdictions"

    def provisions(self):
        return [
            make_provision(provision_id="FCA 1", jurisdiction="UK"),
            make_provision(provision_id="FCA 2", jurisdiction="UK"),
            make_provision(provision_id="ADGM 1", jurisdiction="AE"),
        ]


@pytest.fixture
def pair_everything(monkeypatch):
    """Compare neighbours across jurisdictions, which no built-in template does yet."""
    monkeypatch.setattr(
        "regllm.generate.templates._neighbour_pairs",
        lambda provs: list(zip(provs, provs[1:], strict=False)),
    )


def test_build_maps_citations_to_jurisdictions_only_when_they_span_several(
    pair_everything, tmp_path
):
    records = build([_TwoJurisdictions()], out_dir=tmp_path).records
    (cross,) = [r for r in records if r.citations == ["FCA 2", "ADGM 1"]]
    assert cross.metadata["citation_jurisdictions"] == {"FCA 2": "UK", "ADGM 1": "AE"}
    others = [r for r in records if r is not cross]
    assert ["FCA 1", "FCA 2"] in [r.citations for r in others]
    assert all("citation_jurisdictions" not in r.metadata for r in others)
    assert read_records(tmp_path / "records.jsonl") == records


def test_build_never_overwrites_existing_citation_jurisdictions(pair_everything, monkeypatch):
    own = {"FCA 2": "GB", "ADGM 1": "ADGM"}
    generate = TemplateGenerator.generate

    def already_mapped(self, provisions):
        records = generate(self, provisions)
        for record in records:
            if record.citations == list(own):
                record.metadata["citation_jurisdictions"] = dict(own)
        return records

    monkeypatch.setattr(TemplateGenerator, "generate", already_mapped)
    records = build([_TwoJurisdictions()]).records
    (cross,) = [r for r in records if r.citations == list(own)]
    assert cross.metadata["citation_jurisdictions"] == own
