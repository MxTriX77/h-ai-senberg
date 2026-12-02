import shutil
from pathlib import Path

import pytest

from haisenberg.config import CONFIG_ENV, PROFILE_ENV, load_config

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def wcfg(tmp_path, monkeypatch):
    """The shipped config (no web variables set) with the web cache in a temp folder."""
    for name in ("WEB_PROVIDER", "SEARXNG_URL", "WEB_MODE", CONFIG_ENV, PROFILE_ENV):
        monkeypatch.delenv(name, raising=False)
    dest = tmp_path / "config" / "config.yaml"
    dest.parent.mkdir(parents=True)
    shutil.copy(REPO / "config" / "config.yaml", dest)
    c = load_config(dest)
    c.web.cache_dir = tmp_path / "web_cache"
    return c
