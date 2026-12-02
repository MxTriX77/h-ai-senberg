"""Request routing (request-routing): one short model call sorts the last user message before the reasoner runs.

The route says what kind of request the message is (`request_type`, the vocabulary the general eval items are
labelled with), whether a correct answer depends on facts from outside the conversation (`facts`), whether the
offline sources are likely to hold them (`sources`) and whether it needs exact calculation (`calculation`). The
classification is the model's: the prompt and every text around it live in the config (`routing`), and what the
sources cover is read from the store and the tool texts. A failed call, one that does not fit the context or a reply
that is not a route gives `routing.fallback` as a whole, with the reason. The loop records the route (agent.py) and,
with `routing.apply`, gives the reasoner the prompt parts the route meets (`Route.meets`) and the tools it keeps
(`Route.keeps`; the web search only on the web route, `Route.may_search_web`, with web.enabled), and runs the checks
the route needs (`Route.checks_claims`, `Route.may_start_ledger`).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from .config import Config, ConfigError
from .evidence import text_of
from .llm import LLMClient, UpstreamError, estimate_tokens
from .tools import CALC_TOOLS, SEARCH, SEARCH_WEB, Knowledge
from .verifier import complete

log = logging.getLogger(__name__)

REQUEST_TYPES = ("chat", "factual", "analytic", "audit")
FLAGS = ("facts", "sources", "calculation")
NEEDS = ("always", "calculation", "audit", "sources")  # the `when` of a part of a routed prompt
WEB_NEEDS = ("web", "no_web")  # the `when` of a part sent with the web search tool, or without it
STAGE = "router"  # the call's name in a stage log
TOO_LONG = "too long for the context"
FAILED = "failed:"  # starts the reason of a call that failed upstream


@dataclass
class Route:
    request_type: str
    facts: bool
    sources: bool
    calculation: bool
    fallback: str | None = None  # why the configured fallback route was used; None for the router's own route

    def __post_init__(self) -> None:
        self.facts = self.facts or self.sources  # facts the sources hold are facts from outside the conversation

    def item(self) -> dict[str, Any]:
        """The route as the loop hands it to in-process callers (`{"route": ...}`)."""
        return asdict(self)

    def line(self) -> str:
        """The route's line in the reasoning block."""
        flags = "; ".join(f"{f}: {'yes' if getattr(self, f) else 'no'}" for f in FLAGS)
        why = f" (fallback: {self.fallback})" if self.fallback is not None else ""
        return f"\n\n> route: {self.request_type}; {flags}{why}\n"

    def meets(self, when: str, web: bool = False) -> bool:
        """Whether a prompt part tagged `when` (NEEDS, WEB_NEEDS) is for this route: `always` for every route,
        `calculation` when it needs calculation, `audit` for an audit, `sources` when it needs the sources; a chat
        route meets only `always` of those. `web` when the web search tool is offered in the answer (`web`), `no_web`
        when it is not, on every route."""
        if when in WEB_NEEDS:
            return web == (when == "web")
        if self.request_type == "chat":
            return when == "always"
        return {"always": True, "calculation": self.calculation, "audit": self.request_type == "audit",
                "sources": self.sources}[when]

    def keeps(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The tools of `tools` (the ones the configuration offers) this route is offered: the knowledge tools when
        it needs the sources, calculate and compute when it needs calculation, the web search on the web route
        (may_search_web); none for chat."""
        def kept(name: str) -> bool:
            if name == SEARCH_WEB:
                return self.may_search_web()
            return self.meets("calculation" if name in CALC_TOOLS else "sources")

        return [t for t in tools if kept(t["function"]["name"])]

    def may_search_web(self) -> bool:
        """Whether this is the web route, where the web search may be offered (with web.enabled): the router's own
        route (a fallback never is, whatever routing.fallback holds: a failed router never leads to the web), not
        chat, it needs facts from outside the conversation, and the offline sources are unlikely to hold them."""
        return self.fallback is None and self.request_type != "chat" and self.facts and not self.sources

    def checks_claims(self) -> bool:
        """Whether the checks that belong to the store's subjects run on the answer (the domain checkers and the
        claim stage: the record check, the claim judge, the re-search and its second judge call): when the route
        needs the sources."""
        return self.sources

    def may_start_ledger(self) -> bool:
        """Whether a list in the message may start the evidence ledger: for an audit only."""
        return self.request_type == "audit"


def read_route(reply: str) -> tuple[Route | None, str]:
    """(the route the reply gives, '') or (None, why it gives none). The reply's JSON object is the text from its
    first `{` to its last `}` (a code fence or other text around it is fine); it needs a known `request_type` and
    `facts`, `sources` and `calculation` as JSON booleans. Nothing is repaired."""
    start, end = reply.find("{"), reply.rfind("}")
    try:
        data = json.loads(reply[start : end + 1]) if 0 <= start < end else None
    except ValueError:  # not JSON, or a number the parser refuses (thousands of digits)
        return None, "not valid JSON"
    if not isinstance(data, dict):
        return None, "no JSON object"
    if (kind := data.get("request_type")) not in REQUEST_TYPES:
        return None, f"unknown request_type {kind!r}" if "request_type" in data else "no request_type"
    for f in FLAGS:
        if f not in data:
            return None, f"no {f}"
        if not isinstance(data[f], bool):
            return None, f"{f} is not true or false"
    return Route(kind, *(data[f] for f in FLAGS)), ""


def _fill(template: str, **values: str) -> str:
    """The template with every `{name}` of `values` replaced in one pass: a value is never read as a placeholder."""
    return re.sub("|".join(re.escape(f"{{{k}}}") for k in values), lambda m: values[m.group()[1:-1]], template)


def sources(cfg: Config, knowledge: Knowledge) -> str:
    """`{sources}` of the router prompt: one line per knowledge tool the store has, offered to the model or not, in
    the order the tools are generated (routing.source_line, tools.<name>.description and, for the text search,
    routing.source_domains with the store's domains); routing.none when the store offers no knowledge."""
    r, lines = cfg.routing, []
    for name, _ in knowledge.stored:
        if (text := cfg.tools.get(name)) is None:  # possible for a tool in reasoning_policy.tools_off
            raise ConfigError(f"tools.{name}: the store offers this tool but the config has no text for it")
        domains = _fill(r.source_domains, domains=", ".join(knowledge.domains)) if name == SEARCH else ""
        lines.append(_fill(r.source_line, description=text.description, name=name, domains=domains))
    return "\n".join(lines) or r.none


class Router:
    """The router call: `route(history)` gives the route of the conversation's last user message."""

    def __init__(self, cfg: Config, llm: LLMClient, knowledge: Knowledge):
        self.cfg = cfg.routing
        self.llm = llm
        self.context = cfg.context_tokens
        self.max_tokens = cfg.model_backend.max_tokens
        self.chars_per_token = cfg.model_backend.chars_per_token
        self.system = _fill(self.cfg.prompt, sources=sources(cfg, knowledge))

    def messages(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The router's two messages: the prompt with the sources, and the input with the earlier turns (cut from
        the start to the last routing.context_chars characters) and the last user message (its first and last halves
        around routing.cut_mark when it is longer than routing.message_chars)."""
        r = self.cfg
        last = max((i for i, m in enumerate(history) if m["role"] == "user"), default=len(history))
        message = text_of(history[last]["content"]) if last < len(history) else ""
        if len(message) > r.message_chars:
            head = r.message_chars // 2
            message = message[:head] + r.cut_mark + message[len(message) - (r.message_chars - head):]
        turns = "\n\n".join(f"{m['role']}: {text_of(m.get('content'))}" for m in history[:last]
                            if m["role"] in ("user", "assistant"))
        context = turns[-r.context_chars:] if turns and r.context_chars else r.none
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": _fill(r.input, context=context, message=message)}]

    def fallback(self, why: str) -> Route:
        return Route(**self.cfg.fallback.model_dump(), fallback=why)

    async def route(self, history: list[dict[str, Any]]) -> Route:
        """The route of the last user message: the router's reply read as a route, else the configured fallback with
        the reason. Never raises for a conversation it cannot read or a failed call: the answer goes on as without
        routing."""
        try:
            messages = self.messages(history)
        except (ValueError, TypeError) as e:  # e.g. a content part whose text is not text
            return self.fallback(f"unreadable conversation: {e}")
        room = self.context - (self.cfg.request.get("max_tokens") or self.max_tokens)
        if estimate_tokens(messages, self.chars_per_token) > room:
            return self.fallback(TOO_LONG)
        try:
            reply, _ = await complete(self.llm, messages, self.cfg.request, STAGE)  # cut: no object, the fallback
        except (UpstreamError, httpx.HTTPError, ValueError, TypeError) as e:  # also a malformed stream line
            log.error("router call failed: %s", e)
            return self.fallback(f"{FAILED} {e}")
        route, why = read_route(reply)  # never raises: an unparsable reply is a reason
        return route or self.fallback(why)
