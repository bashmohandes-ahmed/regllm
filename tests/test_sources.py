import json
import shutil

import pytest

from regllm.cli import main
from regllm.errors import SourceError
from regllm.schema import read_provisions
from regllm.sources import EurLexAdapter, LocalTextAdapter, SourceAdapter
from tests.conftest import make_provision

FRONT = """---
jurisdiction: US
regulator: SEC
instrument: 17 CFR Part 240
provision_id: {pid}
title: Example
source_url: https://www.ecfr.gov/current/title-17
source_licence: Public domain
---
{body}
"""


def test_local_adapter_is_a_source_adapter(tmp_path):
    assert isinstance(LocalTextAdapter(tmp_path), SourceAdapter)


def test_reads_examples_corpus(examples_dir):
    provs = list(LocalTextAdapter(examples_dir).provisions())
    assert len(provs) >= 5
    ids = {p.provision_id for p in provs}
    assert "17 CFR 240.10b-5" in ids
    for p in provs:
        assert p.jurisdiction == "US"
        assert p.source_url.startswith("https://www.ecfr.gov/")
        assert p.text and "---" not in p.text


def test_reads_markdown_json_and_jsonl(tmp_path):
    (tmp_path / "a.md").write_text(FRONT.format(pid="X 1", body="A firm shall file."))
    base = json.loads(
        json.dumps(
            {
                "jurisdiction": "US",
                "regulator": "SEC",
                "instrument": "I",
                "title": "T",
                "source_url": "https://www.ecfr.gov/x",
                "source_licence": "Public domain",
            }
        )
    )
    (tmp_path / "b.json").write_text(
        json.dumps([base | {"provision_id": "X 2", "text": "A firm must report."}])
    )
    (tmp_path / "c.jsonl").write_text(
        json.dumps(base | {"provision_id": "X 3", "text_ref": "body.txt"}) + "\n"
    )
    (tmp_path / "body.txt").write_text("A firm may not delay.")
    provs = {p.provision_id: p for p in LocalTextAdapter(tmp_path).provisions()}
    assert set(provs) == {"X 1", "X 2", "X 3"}
    assert provs["X 1"].text == "A firm shall file."
    assert provs["X 3"].text == "A firm may not delay."
    assert provs["X 3"].text_ref == "body.txt"


@pytest.mark.parametrize(
    "source,target", [("a.md", "body.txt"), ("z.md", "a.txt"), ("z.txt", "a.md")]
)
def test_build_front_matter_text_ref_skips_target(tmp_path, source, target):
    root = tmp_path / "src"
    root.mkdir()
    out = tmp_path / "out"
    text = "A firm must keep records for five years. A firm must report breaches promptly."
    header = FRONT.format(pid="Example Rule 1", body="").replace(
        "\n---", f"\ntext_ref: {target}\n---"
    )
    (root / source).write_text(header)
    (root / target).write_text(text)

    assert main(["build", str(root), "-o", str(out)]) == 0
    (provision,) = read_provisions(out / "provisions.jsonl")
    assert provision.provision_id == "Example Rule 1"
    assert provision.text == text


def test_front_matter_text_ref_cannot_escape_root(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (tmp_path / "outside.txt").write_text("outside")
    header = FRONT.format(pid="X 1", body="").replace("\n---", "\ntext_ref: ../outside.txt\n---")
    (root / "a.md").write_text(header)
    with pytest.raises(SourceError, match="points outside"):
        list(LocalTextAdapter(root).provisions())


def test_markdown_front_matter_text_is_used_without_a_body(tmp_path):
    text = FRONT.format(pid="X 1", body="")
    text = text.replace(
        "source_licence: Public domain",
        "source_licence: Public domain\ntext: A broker must keep records for five years.",
    )
    (tmp_path / "a.md").write_text(text)

    (provision,) = LocalTextAdapter(tmp_path).provisions()

    assert provision.text == "A broker must keep records for five years."


def test_markdown_front_matter_text_and_body_are_rejected(tmp_path):
    text = FRONT.format(pid="X 1", body="A dealer must file a report each quarter.")
    text = text.replace(
        "source_licence: Public domain",
        "source_licence: Public domain\ntext: A broker must keep records for five years.",
    )
    (tmp_path / "a.md").write_text(text)

    with pytest.raises(
        SourceError,
        match=(
            r"a\.md: give the provision text either as 'text:' in the front matter "
            r"or below it, not both"
        ),
    ):
        list(LocalTextAdapter(tmp_path).provisions())


def test_markdown_body_is_used_without_front_matter_text(tmp_path):
    (tmp_path / "a.md").write_text(FRONT.format(pid="X 1", body="A firm shall file a report."))

    (provision,) = LocalTextAdapter(tmp_path).provisions()

    assert provision.text == "A firm shall file a report."


def test_hidden_folders_are_skipped(tmp_path):
    (tmp_path / "a.md").write_text(FRONT.format(pid="X 1", body="A shall b."))
    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "a-copy.md").write_text(FRONT.format(pid="X 1", body="A shall b."))
    provs = list(LocalTextAdapter(tmp_path).provisions())
    assert [p.provision_id for p in provs] == ["X 1"]


def test_readme_in_any_letter_case_is_ignored(tmp_path):
    (tmp_path / "a.md").write_text(FRONT.format(pid="X 1", body="A shall b."))
    (tmp_path / "Readme.md").write_text("# Notes")
    (tmp_path / "readme.txt").write_text("Notes")
    provs = list(LocalTextAdapter(tmp_path).provisions())
    assert [p.provision_id for p in provs] == ["X 1"]


def test_defaults_fill_missing_metadata(tmp_path):
    (tmp_path / "a.txt").write_text("---\nprovision_id: X 1\ntitle: T\n---\nA firm shall file.\n")
    adapter = LocalTextAdapter(
        tmp_path,
        defaults={
            "jurisdiction": "US",
            "regulator": "SEC",
            "instrument": "I",
            "source_url": "https://www.ecfr.gov/x",
            "source_licence": "Public domain",
        },
    )
    (prov,) = adapter.provisions()
    assert prov.regulator == "SEC"


def test_missing_metadata_is_an_error(tmp_path):
    (tmp_path / "a.md").write_text("A firm shall file.\n")
    with pytest.raises(SourceError, match="a.md"):
        list(LocalTextAdapter(tmp_path).provisions())


def test_duplicate_ids_rejected(tmp_path):
    (tmp_path / "a.md").write_text(FRONT.format(pid="X 1", body="A shall b."))
    (tmp_path / "b.md").write_text(FRONT.format(pid="X 1", body="C shall d."))
    with pytest.raises(SourceError, match="duplicate"):
        list(LocalTextAdapter(tmp_path).provisions())


def test_text_ref_cannot_escape_root(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("outside")
    row = {
        "jurisdiction": "US",
        "regulator": "R",
        "instrument": "I",
        "title": "T",
        "provision_id": "X",
        "source_url": "u",
        "source_licence": "l",
        "text_ref": "../secret.txt",
    }
    (root / "p.json").write_text(json.dumps(row))
    with pytest.raises(SourceError, match="outside"):
        list(LocalTextAdapter(root).provisions())


@pytest.mark.parametrize(
    "field,overrides",
    [
        ("text", {"text": 123}),
        ("text", {"text": ["paragraph"]}),
        ("text", {"text": 0, "text_ref": "body.txt"}),
        ("text_ref", {"text": None, "text_ref": 5}),
        ("text_ref", {"text_ref": []}),
        ("text_ref", {"text": None, "text_ref": ["body.txt"]}),
        ("retrieved_at", {"retrieved_at": [1]}),
        ("timestamp", {"timestamp": [1]}),
        ("timestamp", {"timestamp": "2026-13-45"}),
    ],
)
def test_invalid_optional_fields_name_source_file(tmp_path, capsys, field, overrides):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    path = corpus / "bad.jsonl"
    path.write_text(json.dumps(make_provision(**overrides).to_dict()) + "\n")
    if overrides.get("text_ref") == "body.txt":
        (corpus / "body.txt").write_text("A firm must report.")
    with pytest.raises(SourceError, match=rf"bad\.jsonl: .*{field}"):
        list(LocalTextAdapter(corpus).provisions())

    assert main(["build", str(corpus), "-o", str(tmp_path / "out")]) == 1
    error = capsys.readouterr().err.splitlines()
    assert len(error) == 1
    assert error[0].startswith(f"regllm: error: {path}:")
    assert field in error[0]


def test_yaml_retrieved_at_date_is_preserved(tmp_path):
    text = FRONT.format(pid="X 1", body="A firm shall file.")
    text = text.replace(
        "source_licence: Public domain", "source_licence: Public domain\nretrieved_at: 2026-12-20"
    )
    (tmp_path / "a.md").write_text(text)
    (prov,) = LocalTextAdapter(tmp_path).provisions()
    assert prov.retrieved_at == "2026-12-20"


def test_yaml_timestamp_date_is_preserved(tmp_path):
    text = FRONT.format(pid="X 1", body="A firm shall file.")
    text = text.replace(
        "source_licence: Public domain", "source_licence: Public domain\ntimestamp: 2026-12-20"
    )
    (tmp_path / "a.md").write_text(text)
    (prov,) = LocalTextAdapter(tmp_path).provisions()
    assert prov.timestamp == "2026-12-20"


def test_missing_directory(tmp_path):
    with pytest.raises(SourceError, match="not found"):
        list(LocalTextAdapter(tmp_path / "nope").provisions())


def test_numeric_front_matter_id_error_names_file_and_quoting(tmp_path):
    (tmp_path / "a.md").write_text(FRONT.format(pid="1.10", body="A firm shall file."))
    with pytest.raises(SourceError, match=r"a\.md: .*'provision_id'.* number 1\.1; .* quotes"):
        list(LocalTextAdapter(tmp_path).provisions())


def _bom_provision_fields():
    return {
        "jurisdiction": "US",
        "regulator": "SEC",
        "instrument": "I",
        "title": "T",
        "source_url": "https://www.ecfr.gov/x",
        "source_licence": "Public domain",
    }


def test_markdown_provision_with_a_utf8_bom_loads(tmp_path):
    (tmp_path / "a.md").write_text(
        FRONT.format(pid="X 1", body="A firm shall file."), encoding="utf-8-sig"
    )
    provs = list(LocalTextAdapter(tmp_path).provisions())
    assert [p.provision_id for p in provs] == ["X 1"]
    assert provs[0].text == "A firm shall file."


def test_json_and_jsonl_provisions_with_a_utf8_bom_load(tmp_path):
    base = _bom_provision_fields()
    (tmp_path / "b.json").write_text(
        json.dumps([base | {"provision_id": "X 2", "text": "A firm must report."}]),
        encoding="utf-8-sig",
    )
    (tmp_path / "c.jsonl").write_text(
        json.dumps(base | {"provision_id": "X 3", "text": "A firm may not delay."}) + "\n",
        encoding="utf-8-sig",
    )
    provs = {p.provision_id: p for p in LocalTextAdapter(tmp_path).provisions()}
    assert set(provs) == {"X 2", "X 3"}
    assert provs["X 2"].text == "A firm must report."
    assert provs["X 3"].text == "A firm may not delay."


def test_text_ref_file_with_a_utf8_bom_loads(tmp_path):
    base = _bom_provision_fields()
    (tmp_path / "a.json").write_text(
        json.dumps(base | {"provision_id": "X 4", "text_ref": "body.txt"})
    )
    (tmp_path / "body.txt").write_text("A firm may not delay.", encoding="utf-8-sig")
    provs = list(LocalTextAdapter(tmp_path).provisions())
    assert [p.provision_id for p in provs] == ["X 4"]
    assert provs[0].text == "A firm may not delay."


def test_exclude_skips_excluded_folder_only(tmp_path):
    (tmp_path / "a.md").write_text(FRONT.format(pid="X 1", body="A firm shall file."))
    excluded = tmp_path / "out"
    excluded.mkdir()
    (excluded / "records.jsonl").write_text('{"id": "not-a-provision"}\n')
    sibling = tmp_path / "out_other"
    sibling.mkdir()
    (sibling / "b.md").write_text(FRONT.format(pid="X 2", body="A firm must report."))

    provs = list(LocalTextAdapter(tmp_path, exclude=[excluded]).provisions())
    assert [p.provision_id for p in provs] == ["X 1", "X 2"]


def test_eurlex_directory_skips_stray_files_only_with_filter(tmp_path, fixtures_dir):
    stray = tmp_path / "00-index.html"
    stray.write_text("<html/>")
    shutil.copy(fixtures_dir / "cellar_32022R2554.xhtml", tmp_path / "32022R2554.xhtml")

    expected = list(EurLexAdapter(["DORA"], path=tmp_path / "32022R2554.xhtml").provisions())
    assert expected
    assert list(EurLexAdapter(["DORA"], path=tmp_path).provisions()) == expected
    with pytest.raises(SourceError) as exc:
        list(EurLexAdapter([], path=tmp_path).provisions())
    assert str(stray) in str(exc.value)
    assert "CELEX" in str(exc.value)
