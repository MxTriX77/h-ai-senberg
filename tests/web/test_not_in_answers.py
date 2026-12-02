"""The answer pipeline reaches the web only through the knowledge: no module outside haisenberg.web but tools.py
(where the knowledge opens the plug-in) imports it, and answering a message with the shipped config asks nothing but
the model backend."""

import re
import socket
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from haisenberg.server import create_app

REPO = Path(__file__).resolve().parents[2]
IMPORTS_WEB = re.compile(r"^\s*(?:import\s+haisenberg\.web\b|from\s+(?:haisenberg\.|\.+)web\b"
                         r"|from\s+(?:haisenberg|\.+)\s+import\s+[^\n#]*\bweb\b)", re.M)


def test_no_module_outside_the_plugin_imports_it():
    package = REPO / "src" / "haisenberg"
    files = [f for f in package.rglob("*.py") if f.relative_to(package).parts[0] != "web" and f.name != "tools.py"]
    files += list((REPO / "evals").rglob("*.py"))
    assert files and not [str(f) for f in files if IMPORTS_WEB.search(f.read_text(encoding="utf-8"))]


def test_tripwire_catches_an_import():
    assert IMPORTS_WEB.search("from haisenberg.web import WebEvidence")
    assert IMPORTS_WEB.search("from .web.plugin import WebEvidence")
    assert IMPORTS_WEB.search("x = 1\n    from . import calc, web\n")
    assert IMPORTS_WEB.search("import haisenberg.web.plugin")
    assert not IMPORTS_WEB.search("from .tools import Knowledge  # the web is not used")
    assert not IMPORTS_WEB.search('"""settings checked by the adapter (haisenberg.web.search)"""')


def test_answering_a_message_asks_only_the_model_backend(cfg, fake, monkeypatch):
    outside = []

    def refuse(*args, **kwargs):
        outside.append(args)
        raise OSError("no network in tests")

    async def refuse_async(*args, **kwargs):
        refuse(*args)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse_async)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    assert cfg.web.mode == "live" and cfg.web.provider == "searxng"  # the shipped section, live
    message = {"role": "user", "content": "What is the boiling point of ethanol?"}
    with TestClient(create_app(cfg, fake.client(cfg.model_backend))) as client:
        r = client.post("/v1/chat/completions", json={"stream": False, "messages": [message]})
    assert r.status_code == 200 and fake.requests
    assert outside == []
    assert all(str(req.url).startswith(cfg.model_backend.api_base) for req in fake.requests)
