"""Tests for cross-jurisdiction crosswalk loading, validation, and staleness."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from regllm.cli import main
from regllm.crosswalk import (
    ALLOWED_RELATIONS,
    Crosswalk,
    CrosswalkLink,
    check_crosswalk_staleness,
    connected_groups,
    load_crosswalk,
    validate_crosswalk,
)
from regllm.errors import SchemaError
from regllm.schema import read_provisions, write_jsonl
from regllm.sources.local import LocalTextAdapter

EXAMPLES_CORPUS = Path(__file__).resolve().parent.parent / "examples" / "corpus"
FIXTURE_CROSSWALK = Path(__file__).resolve().parent / "fixtures" / "crosswalk.yaml"


def _copy_us_and_uk_corpus(tmp_path: Path) -> Path:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for md in EXAMPLES_CORPUS.glob("*.md"):
        if md.name == "README.md":
            continue
        (corpus_dir / md.name).write_text(md.read_text(encoding="utf-8"), encoding="utf-8")
    (corpus_dir / "uk-cobs-1-1-1.md").write_text(
        "---\n"
        "jurisdiction: UK\n"
        "regulator: FCA\n"
        "instrument: COBS\n"
        "provision_id: UK FCA COBS 1.1.1\n"
        "title: Application of COBS\n"
        "source_url: https://www.handbook.fca.org.uk/handbook/COBS/1/1.html\n"
        "source_licence: OGL v3.0\n"
        "position: user-files\n"
        "retrieved_at: 2026-12-20\n"
        "---\n"
        "This sourcebook applies to a firm carrying on designated investment business "
        "from an establishment maintained by it in the United Kingdom.\n",
        encoding="utf-8",
    )
    return corpus_dir


def test_load_and_validate_fixture_crosswalk(tmp_path: Path) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    provisions = {p.citation: p for p in LocalTextAdapter(corpus_dir).provisions()}

    cw = load_crosswalk(FIXTURE_CROSSWALK)
    assert cw.topic == "anti-fraud and record-keeping obligations"
    assert len(cw.links) == 1
    assert cw.links[0].relation in ALLOWED_RELATIONS
    assert cw.links[0].reviewed == "2026-12-20"
    assert cw.links[0].line == 3

    validated = validate_crosswalk(cw, provisions)
    link = validated.links[0]
    assert link.source_hash == provisions["17 CFR 240.10b-5"].content_hash
    assert link.target_hash == provisions["UK FCA COBS 1.1.1"].content_hash
    assert check_crosswalk_staleness(validated, provisions) == []


def _link(source: str, target: str) -> CrosswalkLink:
    return CrosswalkLink(
        source_provision_id=source,
        target_provision_id=target,
        relation="equivalent",
        note="test link",
        author_role="tester",
        reviewed="2026-12-20",
    )


def test_connected_groups_chain_and_filter() -> None:
    crosswalk = Crosswalk(topic="test", links=[_link("B", "C"), _link("A", "B"), _link("D", "E")])
    # A-B-C is one group through B; groups come back largest first.
    assert connected_groups(crosswalk) == [("A", "B", "C"), ("D", "E")]
    # Restricting to a provision set drops outside provisions and keeps
    # unlinked members as groups of one.
    assert connected_groups(crosswalk, ["A", "B", "Z"]) == [("A", "B"), ("Z",)]
    # Connectivity is computed over the full crosswalk before restricting:
    # with B absent from the set, A and C are still one group through B.
    assert connected_groups(crosswalk, ["A", "C", "Z"]) == [("A", "C"), ("Z",)]
    assert connected_groups(crosswalk, []) == []


def test_load_crosswalk_json(tmp_path: Path) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    provisions = {p.citation: p for p in LocalTextAdapter(corpus_dir).provisions()}
    cw_path = tmp_path / "cw.json"
    cw_path.write_text(
        json.dumps(
            {
                "topic": "currency reporting",
                "links": [
                    {
                        "source_provision_id": "31 CFR 1010.311",
                        "target_provision_id": "UK FCA COBS 1.1.1",
                        "relation": "no-equivalent",
                        "note": "Distinct threshold reporting vs general conduct scope.",
                        "author_role": "legal-analyst",
                        "reviewed": "2026-12-21",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    validated = validate_crosswalk(load_crosswalk(cw_path), provisions)
    assert validated.links[0].relation == "no-equivalent"
    assert validated.links[0].source_hash == provisions["31 CFR 1010.311"].content_hash


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("topic: ''\nlinks: []\n", "topic"),
        ("topic: test\nlinks: []\n", "links"),
        ("topic: test\nlinks:\n  - just-a-string\n", "links\\[1\\]"),
        (
            "topic: test\nlinks:\n"
            "  - source_provision_id: 17 CFR 240.10b-5\n"
            "    target_provision_id: UK FCA COBS 1.1.1\n"
            "    relation: identical\n"
            "    note: x\n"
            "    author_role: lawyer\n"
            "    reviewed: 2026-12-20\n",
            ":3:.*invalid relation",
        ),
        (
            "topic: test\nlinks:\n"
            "  - source_provision_id: 17 CFR 240.10b-5\n"
            "    target_provision_id: UK FCA COBS 1.1.1\n"
            "    relation: equivalent\n"
            "    note: ''\n"
            "    author_role: lawyer\n"
            "    reviewed: 2026-12-20\n",
            ":3:.*'note'",
        ),
        (
            "topic: test\nlinks:\n"
            "  - source_provision_id: 17 CFR 240.10b-5\n"
            "    target_provision_id: UK FCA COBS 1.1.1\n"
            "    relation: equivalent\n"
            "    note: human note\n"
            "    author_role: lawyer\n"
            "    reviewed: not-a-date\n",
            ":3:.*'reviewed'",
        ),
        ("topic: [\n", "invalid YAML"),
    ],
)
def test_bad_crosswalk_files_name_file_and_line(tmp_path: Path, content: str, match: str) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(content, encoding="utf-8")
    with pytest.raises(SchemaError, match=match) as exc_info:
        load_crosswalk(bad)
    assert "bad.yaml" in str(exc_info.value)


def test_crosswalk_rejects_unknown_provision_and_same_jurisdiction(tmp_path: Path) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    provisions = {p.citation: p for p in LocalTextAdapter(corpus_dir).provisions()}

    unknown_cw = tmp_path / "unknown.yaml"
    unknown_cw.write_text(
        "topic: test\n"
        "links:\n"
        "  - source_provision_id: 17 CFR 240.10b-5\n"
        "    target_provision_id: MISSING-ID\n"
        "    relation: stricter\n"
        "    note: human note\n"
        "    author_role: counsel\n"
        "    reviewed: 2026-12-20\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="unknown.yaml:3:.*MISSING-ID"):
        validate_crosswalk(load_crosswalk(unknown_cw), provisions)

    same_jur_cw = tmp_path / "same_jur.yaml"
    same_jur_cw.write_text(
        "topic: test\n"
        "links:\n"
        "  - source_provision_id: 17 CFR 240.10b-5\n"
        "    target_provision_id: 31 CFR 1010.311\n"
        "    relation: equivalent\n"
        "    note: both US\n"
        "    author_role: counsel\n"
        "    reviewed: 2026-12-20\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="same_jur.yaml:3:.*different jurisdictions"):
        validate_crosswalk(load_crosswalk(same_jur_cw), provisions)


def test_cli_build_and_validate_detects_stale_provision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    out_dir = tmp_path / "out"

    rc = main(
        [
            "build",
            str(corpus_dir),
            "--crosswalk",
            str(FIXTURE_CROSSWALK),
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "crosswalk.json").is_file()
    assert main(["validate", str(out_dir)]) == 0

    # Mutate one linked provision's text in provisions.jsonl so its hash changes.
    provisions_path = out_dir / "provisions.jsonl"
    provisions = read_provisions(provisions_path)
    updated = []
    for p in provisions:
        if p.citation == "UK FCA COBS 1.1.1":
            updated.append(dataclasses.replace(p, text=p.text + " Amended wording."))
        else:
            updated.append(p)
    write_jsonl(provisions_path, updated)

    capsys.readouterr()
    rc_stale = main(["validate", str(out_dir)])
    captured = capsys.readouterr()
    assert rc_stale == 1
    assert "stale crosswalk link" in captured.err
    assert "UK FCA COBS 1.1.1" in captured.err


def test_build_rejects_stale_handwritten_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    provisions = {p.citation: p for p in LocalTextAdapter(corpus_dir).provisions()}

    cw_path = tmp_path / "hashed.yaml"
    cw_path.write_text(
        "topic: anti-fraud\n"
        "links:\n"
        "  - source_provision_id: 17 CFR 240.10b-5\n"
        "    target_provision_id: UK FCA COBS 1.1.1\n"
        "    relation: broader\n"
        "    note: human note\n"
        "    author_role: counsel\n"
        "    reviewed: 2026-12-20\n"
        f"    source_hash: {provisions['17 CFR 240.10b-5'].content_hash}\n"
        f"    target_hash: {provisions['UK FCA COBS 1.1.1'].content_hash}\n",
        encoding="utf-8",
    )

    uk_file = corpus_dir / "uk-cobs-1-1-1.md"
    uk_file.write_text(
        uk_file.read_text(encoding="utf-8") + "\nAmended rule text.\n",
        encoding="utf-8",
    )

    capsys.readouterr()
    rc = main(["build", str(corpus_dir), "--crosswalk", str(cw_path), "-o", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert rc == 1
    assert "hashed.yaml:3: stale crosswalk link" in captured.err


def test_validate_crosswalk_requires_provisions_and_warns_unhashed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    out_dir = tmp_path / "out"
    assert main(["build", str(corpus_dir), "-o", str(out_dir)]) == 0

    records_only = tmp_path / "records_only"
    records_only.mkdir()
    (records_only / "records.jsonl").write_text(
        (out_dir / "records.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    capsys.readouterr()
    rc_missing = main(["validate", str(records_only), "--crosswalk", str(FIXTURE_CROSSWALK)])
    err_missing = capsys.readouterr().err
    assert rc_missing == 1
    assert "--crosswalk needs provisions: pass --provisions" in err_missing

    capsys.readouterr()
    rc = main(["validate", str(out_dir), "--crosswalk", str(FIXTURE_CROSSWALK)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "WARN crosswalk" in captured.err
    assert "no hashes recorded, run build --crosswalk" in captured.err
