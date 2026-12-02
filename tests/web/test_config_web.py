import shutil
from pathlib import Path

import pytest
import yaml

from haisenberg.config import CONFIG_ENV, PROFILE_ENV, ConfigError, load_config

REPO = Path(__file__).resolve().parents[2]
SHIPPED = REPO / "config" / "config.yaml"


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    for name in ("WEB_PROVIDER", "SEARXNG_URL", "WEB_MODE", "DATA_DIR", CONFIG_ENV, PROFILE_ENV):
        monkeypatch.delenv(name, raising=False)


def write(root: Path, change=None) -> Path:
    path = root / "config" / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if change is None:
        shutil.copy(SHIPPED, path)
    else:
        data = yaml.safe_load(SHIPPED.read_text(encoding="utf-8"))
        change(data["web"])
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_shipped_section_loads_with_no_environment(tmp_path):
    w = load_config(write(tmp_path)).web
    assert w.provider == "searxng" and w.mode == "live"
    assert w.providers["searxng"] == {"url": "http://127.0.0.1:8888", "params": {}}
    assert w.cache_dir == tmp_path.resolve() / "data" / "web_cache"
    assert (w.results, w.pages, w.passages, w.passage_chars) == (8, 3, 4, 1200)
    assert w.timeout_s == 10 and w.max_bytes == 2_000_000 and w.user_agent.strip()


def test_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("WEB_MODE", "replay")
    monkeypatch.setenv("SEARXNG_URL", "http://10.0.0.5:8080")
    monkeypatch.setenv("DATA_DIR", (tmp_path / "elsewhere").as_posix())
    w = load_config(write(tmp_path)).web
    assert w.mode == "replay" and w.providers["searxng"]["url"] == "http://10.0.0.5:8080"
    assert w.cache_dir == tmp_path / "elsewhere" / "web_cache"


@pytest.mark.parametrize("change, field", [
    (lambda w: w.update(provider="tavily"), r"web\.provider"),
    (lambda w: w.update(mode="offline"), r"web\.mode"),
    (lambda w: w.update(pages=9), r"web\.pages"),
    (lambda w: w.update(results=0), r"web\.results"),
    (lambda w: w.update(timeout_s=0), r"web\.timeout_s"),
    (lambda w: w.update(user_agent=" "), r"web\.user_agent"),
    (lambda w: w.update(typo=1), r"web\.typo"),
])
def test_invalid_settings_named(tmp_path, change, field):
    with pytest.raises(ConfigError, match=field):
        load_config(write(tmp_path, change))


def test_unknown_provider_lists_the_known_ones(tmp_path):
    with pytest.raises(ConfigError, match=r"web\.provider: .*'tavily' is not one of \['searxng'\]"):
        load_config(write(tmp_path, lambda w: w.update(provider="tavily")))


def test_another_provider_block(tmp_path):
    def add(w):
        w["providers"]["other"] = {"key": "${OTHER_KEY:-}"}
        w["provider"] = "other"

    w = load_config(write(tmp_path, add)).web
    assert w.provider == "other" and w.providers["other"] == {"key": ""}
