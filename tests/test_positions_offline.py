"""Redistribution positions, proxy/CA settings and offline (air-gapped) use."""

import json
import shutil

import pytest

import regllm.cli as cli
import regllm.sources.http as http
from regllm.cli import main
from regllm.errors import SchemaError, SourceError
from regllm.pipeline import build
from regllm.schema import POSITIONS, strictest_position
from regllm.sources import (
    SOURCES,
    EcfrAdapter,
    EurLexAdapter,
    LocalTextAdapter,
    SourceOptions,
    UkLegislationAdapter,
    create_adapter,
)
from regllm.sources.http import HttpClient, build_opener, ssl_context
from tests.conftest import make_provision
from tests.test_sources_user_supplied import FCA_TEXT

WARNING = "for use inside your firm only, see docs/legal-positions.md"

# --------------------------------------------------------------------- positions


def test_position_values_and_default():
    assert POSITIONS == ("ships", "fetch-for-user", "user-files")
    assert make_provision().position == "user-files"  # unknown origin: most restrictive
    make_provision(position="ships").validate()
    with pytest.raises(SchemaError, match="position"):
        make_provision(position="public").validate()


def test_strictest_position():
    assert strictest_position(["ships", "ships"]) == "ships"
    assert strictest_position(["ships", "fetch-for-user"]) == "fetch-for-user"
    assert strictest_position(["user-files", "ships"]) == "user-files"
    assert strictest_position(["ships", "bogus"]) == "user-files"


def test_every_source_declares_a_position():
    expected = {
        "ecfr": "ships",
        "eurlex": "ships",
        "uk-legislation": "ships",
        "sg-statutes": "ships",
        "fca": "user-files",
        "mas": "user-files",
        "lexcore": "user-files",
        "india-code": "fetch-for-user",
        "sebi": "user-files",
        "rbi": "user-files",
        "ifsca": "user-files",
        "br-planalto": "ships",
        "br-bcb": "ships",
        "br-cvm": "ships",
        "jp-egov": "ships",
        "jp-fsa": "ships",
        "jp-jlt": "user-files",
        "au-frl": "ships",
        "uae-federal": "user-files",
        "cbuae": "user-files",
        "uae-cma": "fetch-for-user",
        "vara": "fetch-for-user",
        "dfsa": "user-files",
        "difc": "user-files",
        "adgm": "user-files",
        "ksa-boe": "user-files",
        "sama": "user-files",
        "ksa-cma": "fetch-for-user",
    }
    assert {name: spec.position for name, spec in SOURCES.items()} == expected


def test_adapters_set_position(fixtures_dir, tmp_path):
    ecfr = EcfrAdapter(path=fixtures_dir / "ecfr_17_240.10b-5.xml", date="2026-12-17")
    eu = EurLexAdapter(["DORA"], path=fixtures_dir / "cellar_32022R2554.xhtml")
    (tmp_path / "f.md").write_text(FCA_TEXT)
    fca = create_adapter("fca", SourceOptions(path=str(tmp_path)))
    assert {p.position for p in ecfr.provisions()} == {"ships"}
    assert {p.position for p in eu.provisions()} == {"ships"}
    assert {p.position for p in fca.provisions()} == {"user-files"}


def test_records_take_the_strictest_cited_position(examples_dir):
    result = build([LocalTextAdapter(examples_dir)])
    assert {r.metadata["position"] for r in result.records} == {"ships"}
    restricted = [
        make_provision(provision_id="X 1", position="fetch-for-user"),
        make_provision(
            provision_id="X 2",
            position="ships",
            text="A broker must keep a record of each order. A broker shall not alter it.",
        ),
    ]

    class Static:
        name = "static"

        def provisions(self):
            return restricted

    by_cite = {}
    for r in build([Static()]).records:
        by_cite.setdefault(tuple(r.citations), set()).add(r.metadata["position"])
    assert by_cite[("X 1",)] == {"fetch-for-user"}
    assert by_cite[("X 2",)] == {"ships"}
    assert any(len(c) > 1 and p == {"fetch-for-user"} for c, p in by_cite.items())


def test_stats_counts_positions_and_build_export_warn(tmp_path, examples_dir, capsys):
    ships = tmp_path / "ships"
    assert main(["build", str(examples_dir), "-o", str(ships)]) == 0
    assert WARNING not in capsys.readouterr().err
    assert main(["stats", str(ships), "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["by_position"] == {"ships": stats["records"]}
    assert main(["export", str(ships), "--to", "trl-sft", "-o", str(tmp_path / "e1")]) == 0
    assert WARNING not in capsys.readouterr().err

    src = tmp_path / "fca"
    src.mkdir()
    (src / "a.md").write_text(FCA_TEXT)
    mixed = tmp_path / "mixed"
    args = ["build", str(examples_dir), "--source", "fca", "--path", str(src), "-o", str(mixed)]
    assert main(args) == 0
    err = capsys.readouterr().err
    assert err.count(WARNING) == 1 and "user-files" in err
    assert main(["stats", str(mixed), "--json"]) == 0
    by_position = json.loads(capsys.readouterr().out)["by_position"]
    assert set(by_position) == {"ships", "user-files"}
    assert main(["export", str(mixed), "--to", "trl-sft", "-o", str(tmp_path / "e2")]) == 0
    assert capsys.readouterr().err.count(WARNING) == 1


def test_records_without_position_count_as_user_files(tmp_path, examples_dir, capsys):
    out = tmp_path / "out"
    main(["build", str(examples_dir), "-o", str(out)])
    path = out / "records.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for row in rows:
        row["metadata"].pop("position")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    capsys.readouterr()
    main(["stats", str(out), "--json"])
    assert json.loads(capsys.readouterr().out)["by_position"] == {"user-files": len(rows)}


# ------------------------------------------------------------------- proxy / CA


def test_opener_uses_proxy_variables():
    opener = build_opener({"HTTPS_PROXY": "http://proxy.corp:8080", "http_proxy": "http://p:1"})
    (proxy,) = [h for h in opener.handlers if h.__class__.__name__ == "ProxyHandler"]
    assert proxy.proxies == {"http": "http://p:1", "https": "http://proxy.corp:8080"}


def test_ssl_context_uses_ca_bundle(tmp_path, monkeypatch):
    seen = {}

    def fake_context(**kwargs):
        seen.update(kwargs)
        return "ctx"

    monkeypatch.setattr(http.ssl, "create_default_context", fake_context)
    bundle = tmp_path / "corp-ca.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----\n")
    assert ssl_context({"SSL_CERT_FILE": str(bundle)}) == "ctx"
    assert seen == {"cafile": str(bundle), "capath": None}
    seen.clear()
    ssl_context({"REQUESTS_CA_BUNDLE": str(bundle), "SSL_CERT_DIR": str(tmp_path)})
    assert seen == {"cafile": str(bundle), "capath": str(tmp_path)}
    with pytest.raises(SourceError, match="CA bundle not found"):
        ssl_context({"SSL_CERT_FILE": str(tmp_path / "missing.pem")})


# --------------------------------------------------------------------- offline


def test_offline_client_refuses_every_request(monkeypatch):
    calls = []
    client = HttpClient(lambda u, h: calls.append(u), offline=True)
    with pytest.raises(SourceError, match="offline mode"):
        client.get("https://www.ecfr.gov/api/versioner/v1/titles.json")
    monkeypatch.setenv("REGLLM_OFFLINE", "1")
    with pytest.raises(SourceError, match="offline mode"):
        HttpClient(lambda u, h: calls.append(u)).get("https://example.test/")
    assert calls == []


@pytest.mark.parametrize(
    "name, options",
    [
        ("ecfr", SourceOptions(select=["title=17,part=240"])),
        ("eurlex", SourceOptions(celex=["DORA"])),
        ("uk-legislation", SourceOptions(url=["https://www.legislation.gov.uk/ukpga/2000/8"])),
        ("sg-statutes", SourceOptions(act="SFA2001")),
        ("au-frl", SourceOptions(select=["C2004A00818"])),
    ],
)
def test_offline_network_source_needs_local_files(name, options):
    options.offline = True
    with pytest.raises(SourceError, match="--offline"):
        create_adapter(name, options)


def test_offline_runs_every_source_from_local_files(fixtures_dir, tmp_path):
    def run(name, **kw):
        # Sockets are blocked for every test; the offline client would also refuse.
        return list(create_adapter(name, SourceOptions(offline=True, **kw)).provisions())

    ecfr = run("ecfr", path=str(fixtures_dir / "ecfr_31_1010_part.xml"), date="2026-12-17")
    assert [p.provision_id for p in ecfr] == ["31 CFR 1010.311", "31 CFR 1010.313"]
    assert ecfr[0].regulator == "FinCEN" and ecfr[0].retrieved_at is None
    assert "current as of 2026-12-17" in ecfr[0].source_licence

    eu_dir = tmp_path / "eu"
    eu_dir.mkdir()
    shutil.copy(fixtures_dir / "cellar_32022R2554.xhtml", eu_dir / "32022R2554.xhtml")
    eu = run("eurlex", path=str(eu_dir), articles=["7"])
    assert [p.provision_id for p in eu] == ["Regulation (EU) 2022/2554, Article 7"]

    uk = run("uk-legislation", path=str(fixtures_dir / "legislation_ukpga_2000_8_section_19.xml"))
    assert uk[0].provision_id == "Financial Services and Markets Act 2000, section 19"
    assert uk[0].source_url == "https://www.legislation.gov.uk/ukpga/2000/8/section/19"

    sg = run("sg-statutes", act="SFA2001", path=str(fixtures_dir / "sso_SFA2001.html"))
    assert len(sg) == 3


def test_local_file_rules(fixtures_dir):
    with pytest.raises(SourceError, match="--date"):
        EcfrAdapter(path=fixtures_dir / "ecfr_31_1010_part.xml")
    with pytest.raises(SourceError, match="exactly one --celex"):
        EurLexAdapter([], path=fixtures_dir / "cellar_32022R2554.xhtml")
    only = EcfrAdapter(
        ["title=31,section=1010.313"], path=fixtures_dir, date="2026-12-17"
    ).provisions()
    assert [p.provision_id for p in only] == ["31 CFR 1010.313"]
    uk = UkLegislationAdapter(path=fixtures_dir / "legislation_ukpga_2000_8_section_19.xml")
    assert len(list(uk.provisions())) == 1
    assert uk.client.requests == 0


def test_cli_offline_flag(fixtures_dir, tmp_path, capsys):
    out = tmp_path / "corpus"
    args = ["fetch", "--offline", "--source", "ecfr", "--select", "title=17,part=240"]
    assert main([*args, "-o", str(out)]) == 1
    assert "--offline" in capsys.readouterr().err
    args = [
        "fetch",
        "--offline",
        "--source",
        "uk-legislation",
        "--path",
        str(fixtures_dir / "legislation_ukpga_2000_8_section_19.xml"),
        "-o",
        str(out),
    ]
    assert main(args) == 0
    assert main(["build", str(out), "-o", str(tmp_path / "out")]) == 0


@pytest.mark.parametrize("command", ["fetch", "build"])
def test_cli_offline_env_blocks_network_source(command, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("REGLLM_OFFLINE", " TRUE \t")
    out = tmp_path / "out"
    assert main([command, "--source", "ecfr", "--select", "title=17,part=240", "-o", str(out)]) == 1
    assert "--offline" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("command", ["fetch", "build"])
@pytest.mark.parametrize("flags", [[], ["--offline"]])
def test_cli_invalid_offline_env_stops_before_source(command, flags, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("REGLLM_OFFLINE", "enabled")

    def refuse_source(*args, **kwargs):
        pytest.fail("a source started with an invalid REGLLM_OFFLINE value")

    monkeypatch.setattr(cli, "create_adapter", refuse_source)
    out = tmp_path / "out"
    assert main([command, *flags, "--source", "ecfr", "-o", str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("regllm: error:")
    assert "REGLLM_OFFLINE" in captured.err
    assert "enabled" in captured.err
    assert "1, true, yes, on" in captured.err
    assert "0, false, no, off" in captured.err
    assert "empty or unset" in captured.err
    assert "Traceback" not in captured.err
    assert not out.exists()
