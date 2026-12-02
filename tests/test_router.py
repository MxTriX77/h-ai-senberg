"""Request routing (request-routing spec): the config section, the reading of a reply into a route, what the router
is shown, the call and its fallback; then the loop with the router on and off (agent-loop "Route for in-process
callers") and the wire."""

import pytest

from conftest import content
from haisenberg.config import CONFIG_ENV, PROFILE_ENV, ConfigError, ToolText, load_config
from haisenberg.router import REQUEST_TYPES, Route, Router, read_route, sources
from haisenberg.stages import recording
from haisenberg.tools import Knowledge
from test_config import VARS, base, write, write_profile

FACTUAL = '{"request_type": "factual", "facts": true, "sources": false, "calculation": false}'


@pytest.fixture
def no_env(monkeypatch):
    for name in [*VARS, CONFIG_ENV, PROFILE_ENV]:
        monkeypatch.delenv(name, raising=False)


class Kinds:
    """A store that reports these kinds of knowledge and nothing else (Knowledge reads only `kinds()` to build)."""

    def __init__(self, kinds):
        self._kinds = kinds

    def kinds(self):
        return self._kinds


def router(cfg, fake, store=None):
    return Router(cfg, fake.client(cfg.model_backend), Knowledge(store, cfg))


# --- the config section ------------------------------------------------------------------------------


def test_shipped_routing_section(tmp_path, no_env):
    r = load_config(write(tmp_path)).routing
    assert r.enabled is False and r.apply is False
    assert "{sources}" in r.prompt and "{context}" in r.input and "{message}" in r.input
    assert (r.source_line, r.source_domains, r.none, r.cut_mark) == (
        "- {description}{domains}", " Subject areas: {domains}.", "(none)", "\n[...]\n")
    assert r.request == {"temperature": 0.0, "max_tokens": 80, "response_format": {"type": "json_object"},
                         "chat_template_kwargs": {"enable_thinking": False}}
    assert (r.context_chars, r.message_chars) == (1200, 4000)
    assert r.fallback.model_dump() == {"request_type": "analytic", "facts": True, "sources": True, "calculation": True}
    assert all(t in r.prompt for t in REQUEST_TYPES)


@pytest.mark.parametrize("key, value, named", [
    ("prompt", "Sort the message.", r"routing\.prompt: .*must contain \{sources\}"),
    ("input", "{message}", r"routing\.input: .*must contain \{context\}"),
    ("input", "{context}", r"routing\.input: .*must contain \{message\}"),
    ("source_line", "- {name}", r"routing\.source_line: .*must contain \{description\}"),
    ("source_domains", " Subject areas.", r"routing\.source_domains: .*must contain \{domains\}"),
    ("none", " ", r"routing\.none"),
    ("message_chars", 0, r"routing\.message_chars"),
    ("context_chars", -1, r"routing\.context_chars"),
])
def test_routing_texts_validated(tmp_path, no_env, key, value, named):
    data = base()
    data["routing"][key] = value
    with pytest.raises(ConfigError, match=named):
        load_config(write(tmp_path, data))


@pytest.mark.parametrize("change, named", [
    ({"request_type": "question"}, r"routing\.fallback\.request_type: .*'question' is not one of"),
    ({"facts": "maybe"}, r"routing\.fallback\.facts"),
    ({"calculation": None}, r"routing\.fallback\.calculation"),
])
def test_a_fallback_that_is_not_a_route_fails(tmp_path, no_env, change, named):
    data = base()
    data["routing"]["fallback"].update(change)
    with pytest.raises(ConfigError, match=named):
        load_config(write(tmp_path, data))
    data = base()
    del data["routing"]["fallback"]["sources"]
    with pytest.raises(ConfigError, match=r"routing\.fallback\.sources"):
        load_config(write(tmp_path, data))


@pytest.mark.anyio
async def test_a_profile_overrides_one_request_field(tmp_path, no_env, monkeypatch, fake):
    path = write(tmp_path)
    write_profile(tmp_path, "other", {"routing": {"request": {"max_tokens": 120}}})
    monkeypatch.setenv(PROFILE_ENV, "other")
    cfg = load_config(path)
    assert cfg.routing.request == {**base()["routing"]["request"], "max_tokens": 120}
    fake.scripts = [[content(FACTUAL)]]
    await router(cfg, fake).route([{"role": "user", "content": "hi"}])
    body = fake.last_body
    assert body["max_tokens"] == 120 and body["temperature"] == 0.0
    assert body["response_format"] == {"type": "json_object"}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


# --- the route ---------------------------------------------------------------------------------------


def test_a_readable_reply():
    route, why = read_route(FACTUAL)
    assert why == "" and route == Route("factual", True, False, False)
    assert route.item() == {"request_type": "factual", "facts": True, "sources": False, "calculation": False,
                            "fallback": None}


def test_sources_imply_facts():
    route, _ = read_route('{"request_type": "audit", "facts": false, "sources": true, "calculation": true}')
    assert (route.facts, route.sources) == (True, True)
    assert Route("chat", False, True, False).facts is True


def test_text_around_the_object():
    route, _ = read_route(f"Here it is:\n```json\n{FACTUAL}\n```\n")
    assert route == Route("factual", True, False, False)


@pytest.mark.parametrize("reply, why", [
    ("It is a factual question.", "no JSON object"),
    ("{request_type: chat}", "not valid JSON"),
    ('["chat"]', "no JSON object"),
    ('{"request_type": "question", "sources": "maybe"}', "unknown request_type 'question'"),
    ('{"facts": true, "sources": true, "calculation": true}', "no request_type"),
    ('{"request_type": "Chat", "facts": true, "sources": true, "calculation": true}', "unknown request_type 'Chat'"),
    ('{"request_type": "chat", "facts": false, "calculation": false}', "no sources"),
    ('{"request_type": "chat", "facts": "false", "sources": false, "calculation": false}', "facts is not true or false"),
    ('{"request_type": "chat", "facts": false, "sources": false, "calculation": 0}', "calculation is not true or false"),
])
def test_an_unreadable_reply_gives_no_route(reply, why):
    assert read_route(reply) == (None, why)


def test_route_line():
    assert Route("factual", True, False, False).line() == "\n\n> route: factual; facts: yes; sources: no; calculation: no\n"
    assert Route("analytic", True, True, True, "not valid JSON").line() == (
        "\n\n> route: analytic; facts: yes; sources: yes; calculation: yes (fallback: not valid JSON)\n")


# --- what the router is shown ------------------------------------------------------------------------


def test_sources_from_a_store_with_text_and_a_lookup(cfg):
    k = Knowledge(Kinds({"text": ["chemistry", "physics"], "compound": ["chemistry"]}), cfg)
    search, compound = cfg.tools["search_knowledge"].description, cfg.tools["lookup_compound"].description
    assert sources(cfg, k) == f"- {search} Subject areas: chemistry, physics.\n- {compound}"


def test_sources_list_a_tool_the_model_is_not_offered(cfg):
    cfg.reasoning_policy.tools_off = ["search_knowledge"]
    k = Knowledge(Kinds({"text": ["chemistry"], "constant": ["physics"]}), cfg)
    assert [t["function"]["name"] for t in k.tools] == ["lookup_constant", "calculate", "compute"]
    assert sources(cfg, k).splitlines()[0] == f"- {cfg.tools['search_knowledge'].description} Subject areas: chemistry."


def test_a_new_kind_of_source_needs_no_code(cfg):
    cfg.tools["lookup_isotope"] = ToolText(description="Look up an isotope.", parameters={"query": "Its name."})
    cfg.routing.source_line = "* {name}: {description}{domains}"
    k = Knowledge(Kinds({"isotope": ["physics"], "text": ["geology"]}), cfg)
    assert sources(cfg, k).splitlines() == [
        f"* search_knowledge: {cfg.tools['search_knowledge'].description} Subject areas: geology.",
        "* lookup_isotope: Look up an isotope."]


def test_no_store_no_sources(cfg, fake):
    assert sources(cfg, Knowledge(None, cfg)) == "(none)"
    cfg.reasoning_policy.max_search_depth = 0  # lookups off: the store offers nothing
    assert sources(cfg, Knowledge(Kinds({"text": ["chemistry"]}), cfg)) == "(none)"
    system = router(cfg, fake).messages([{"role": "user", "content": "hi"}])[0]["content"]
    assert system == cfg.routing.prompt.replace("{sources}", "(none)")


def test_a_follow_up_is_read_in_context(cfg, fake):
    history = [{"role": "user", "content": "What is the boiling point of ethanol?"},
               {"role": "assistant", "content": "About 78 °C at sea level."},
               {"role": "user", "content": "and why?"}]
    system, user = router(cfg, fake, Kinds({"text": ["chemistry"]})).messages(history)
    assert system["role"] == "system" and "{sources}" not in system["content"]
    assert user == {"role": "user", "content": cfg.routing.input.replace("{context}", (
        "user: What is the boiling point of ethanol?\n\nassistant: About 78 °C at sea level.")).replace(
        "{message}", "and why?")}
    cfg.routing.context_chars = 20  # the last 20 characters of the earlier turns
    assert "Earlier turns:\n 78 °C at sea level.\n" in router(cfg, fake).messages(history)[1]["content"]
    cfg.routing.context_chars = 0
    assert "Earlier turns:\n(none)\n" in router(cfg, fake).messages(history)[1]["content"]
    assert "Earlier turns:\n(none)\n" in router(cfg, fake).messages(history[2:])[1]["content"]


def test_a_pasted_document_is_shown_by_its_ends(cfg, fake):
    message = "".join(f"{i % 10}" for i in range(20000))
    shown = router(cfg, fake).messages([{"role": "user", "content": message}])[1]["content"]
    cut = message[:2000] + "\n[...]\n" + message[-2000:]
    assert shown.endswith(f"Last message:\n{cut}\n") and len(cut) == 4000 + len("\n[...]\n")


def test_values_are_never_read_as_placeholders(cfg, fake):
    shown = router(cfg, fake).messages([{"role": "user", "content": "Explain {context} and {message}."}])[1]["content"]
    assert shown.endswith("Last message:\nExplain {context} and {message}.\n")


# --- the call ----------------------------------------------------------------------------------------


@pytest.mark.anyio
async def test_the_router_call(cfg, fake):
    fake.scripts = [[content(FACTUAL)]]
    r = router(cfg, fake)
    history = [{"role": "user", "content": "When was the Eiffel Tower built?"}]
    with recording() as log:
        route = await r.route(history)
    assert route == Route("factual", True, False, False) and len(fake.requests) == 1
    body = fake.last_body
    assert body["messages"] == r.messages(history) and "tools" not in body and "tool_choice" not in body
    assert {k: body[k] for k in cfg.routing.request} == cfg.routing.request
    assert [(s["stage"], s["kind"], s["fields"]) for s in log] == [("router", "model", cfg.routing.request)]


@pytest.mark.anyio
async def test_a_failed_call_gives_the_fallback(cfg, fake):
    fake.status = 500
    route = await router(cfg, fake).route([{"role": "user", "content": "hi"}])
    assert route == Route("analytic", True, True, True, "failed: bad") and len(fake.requests) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("reply, why", [("Chat.", "no JSON object"), ('{"request_type": "chat"}', "no facts")])
async def test_an_unreadable_reply_gives_the_fallback(cfg, fake, reply, why):
    fake.scripts = [[content(reply)]]
    route = await router(cfg, fake).route([{"role": "user", "content": "hi"}])
    assert route.item() == {**cfg.routing.fallback.model_dump(), "fallback": why}


@pytest.mark.anyio
async def test_a_call_that_does_not_fit_gives_the_fallback(cfg, fake):
    cfg.routing.request = {**cfg.routing.request, "max_tokens": cfg.context_tokens - 10}
    route = await router(cfg, fake).route([{"role": "user", "content": "hi"}])
    assert route.fallback == "too long for the context" and not fake.requests
