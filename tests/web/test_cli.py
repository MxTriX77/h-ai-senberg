import json
import shutil

import httpx
import pytest

from haisenberg.config import CONFIG_ENV, PROFILE_ENV
from haisenberg.web import cli
from haisenberg.web.plugin import WebEvidence

from .conftest import REPO
from .fixtures import ARTICLE_PAGE, PROPERTIES, SEARX, FakeWeb, page, searx

ETHANOL = "https://chem.example.org/ethanol"
PDF = "https://papers.example.org/ethanol.pdf"


@pytest.fixture
def net(tmp_path, monkeypatch) -> FakeWeb:
    """The shipped config from a temp folder (cache inside it), and the command's plug-in on a fake network."""
    for name in ("WEB_PROVIDER", "SEARXNG_URL", "WEB_MODE", PROFILE_ENV):
        monkeypatch.delenv(name, raising=False)
    dest = tmp_path / "config" / "config.yaml"
    dest.parent.mkdir(parents=True)
    shutil.copy(REPO / "config" / "config.yaml", dest)
    monkeypatch.setenv(CONFIG_ENV, str(dest))
    monkeypatch.setenv("DATA_DIR", (tmp_path / "data").as_posix())
    results = searx((ETHANOL, "Ethanol facts", "Ethanol boils at 78.37 °C"), (PDF, "A paper", ""))
    fake = FakeWeb({f"{SEARX}/search": lambda r: httpx.Response(200, json=results), ETHANOL: page(ARTICLE_PAGE),
                    PDF: page("%PDF-1.7", content_type="application/pdf")})
    monkeypatch.setattr(cli, "WebEvidence", lambda cfg: WebEvidence(cfg, fake.transport, fake.resolve))
    return fake


def test_search_prints_label_url_text_and_notes(net, tmp_path, capsys):
    assert cli.main(["search", "boiling point of ethanol"]) == 0
    out = capsys.readouterr().out
    assert "Ethanol facts › Physical properties (web: chem.example.org, " in out
    assert f"    {ETHANOL}\n" in out and f"    {PROPERTIES}\n" in out
    assert f"note: skipped {PDF}: not a text page (application/pdf)" in out
    assert list((tmp_path / "data" / "web_cache" / "pages").glob("*.json"))  # under DATA_DIR


def test_search_as_json(net, capsys):
    assert cli.main(["search", "boiling point of ethanol", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    (p,) = data["passages"]
    assert p["label"].startswith("Ethanol facts › Physical properties (web: chem.example.org, ")
    assert p["citation"]["url"] == ETHANOL and p["text"] == PROPERTIES and p["web"] is True
    assert data["notes"] == [f"skipped {PDF}: not a text page (application/pdf)"] and data["misses"] == 0


def test_k(net, capsys):
    assert cli.main(["search", "ethanol", "-k", "1", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["passages"]) == 1


@pytest.mark.parametrize("k", ["0", "-1", "two"])
def test_k_at_least_one(net, capsys, k):
    with pytest.raises(SystemExit) as e:
        cli.main(["search", "ethanol", "-k", k])
    assert e.value.code == 2 and "at least 1" in capsys.readouterr().err and net.requests == []


def test_replay_miss(net, monkeypatch, capsys):
    monkeypatch.setenv("WEB_MODE", "replay")
    assert cli.main(["search", "boiling point of ethanol"]) == 0
    assert capsys.readouterr().out == "no results\nnote: not cached: the search 'boiling point of ethanol'\nmisses: 1\n"
    assert net.requests == []


@pytest.mark.parametrize("problem", ["missing", "bad"])
def test_config_that_cannot_be_loaded(net, tmp_path, monkeypatch, capsys, problem):
    if problem == "missing":
        monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "nowhere" / "config.yaml"))
    else:
        monkeypatch.setenv("WEB_MODE", "offline")
    assert cli.main(["search", "ethanol"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.startswith("error: ") and captured.err.count("\n") == 1
    assert ("config file not found" if problem == "missing" else "web.mode") in captured.err
    assert net.requests == []
