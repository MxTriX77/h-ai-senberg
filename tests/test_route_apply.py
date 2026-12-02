"""Prompt and tools by need (request-routing "A route applies", "Prompt by need", "Tools by need", "Chat requests";
agent-loop "Tool prompt"; app-config "Routing parts and chat request"): the parts in the config, what a route meets
and keeps, and the reasoner's system message, tools and request when a route applies."""

import json
import logging

import pytest

from conftest import content, finish, reasoning, tool_call
from haisenberg.agent import Agent
from haisenberg.config import PROFILE_ENV, ConfigError, load_config
from haisenberg.l1.store import L1Store
from haisenberg.llm import estimate_tokens
from haisenberg.router import NEEDS, REQUEST_TYPES, WEB_NEEDS, Route
from haisenberg.tools import Knowledge, Sources
from test_agent import limit_output
from test_config import base, write, write_profile
from test_router import Kinds, no_env  # noqa: F401 (a fixture)

FIELD = "thinking_budget_tokens"
HI = [{"role": "user", "content": "hi"}]
FIVE = ["search_knowledge", "lookup_compound", "lookup_constant", "calculate", "compute"]
OWN = "My own rules.\nAnswer in one line.\n"


def words(text):
    """The text with every run of white space read as one space."""
    return " ".join(text.split())


def texts(parts, *whens):
    """The texts of the parts tagged one of `whens`, in their order, joined as they are sent."""
    return "".join(p.text for p in parts if p.when in whens)


def reply(request_type, sources, calculation, facts=True):
    """The router's reply giving this route."""
    return json.dumps({"request_type": request_type, "facts": facts, "sources": sources, "calculation": calculation})


def names(tools):
    return [t["function"]["name"] for t in tools]


def system(body):
    assert body["messages"][0]["role"] == "system"
    return body["messages"][0]["content"]


def trace(items):
    return "".join(i.get("reasoning_content", "") for i in items)


# --- the config --------------------------------------------------------------------------------------


def test_shipped_parts_and_chat_request(tmp_path, no_env):
    r = load_config(write(tmp_path)).routing
    assert all(p.when in (*NEEDS, *WEB_NEEDS) for p in [*r.system_parts, *r.tool_parts])
    assert [p.when for p in r.system_parts] == ["always", "calculation", "always", "audit", "calculation", "always",
                                                "no_web", "web"]
    assert [p.when for p in r.tool_parts] == ["sources", "web", "calculation"]
    assert r.chat_request == {"chat_template_kwargs": {"enable_thinking": False}}
    tagged = {when: words(texts(r.system_parts, when) + texts(r.tool_parts, when)) for when in (*NEEDS, *WEB_NEEDS)}
    for when, sentences in {  # the brief's assignment
        "always": ("careful, helpful assistant", "Answer precisely.", "If you are not sure", "Never invent sources",
                   "Follow every explicit instruction"),
        "no_web": ("You have no internet access",),
        "calculation": ("Use the units", "show the working", "check that they agree",
                        "Your conclusions and summary must agree", "Flag any result", "with the calculate tool"),
        "audit": ("give a clear verdict", "Let every verdict follow from its own reason", "A correction is a claim"),
        "sources": ("look it up before you answer", "Cite only ids you were given"),
    }.items():
        assert all(s in tagged[when] for s in sentences), when


def test_the_parts_say_what_the_prompts_say(tmp_path, no_env):
    cfg = load_config(write(tmp_path))
    r, p = cfg.routing, cfg.reasoning_policy
    assert "".join(part.text for part in r.system_parts if part.when != "web") == p.system_prompt  # character for character
    assert "".join(part.text for part in r.tool_parts if part.when != "web") == p.tool_prompt


def test_the_shipped_cut(tmp_path, no_env):
    """Each shipped part in order: its `when`, its first and its last three words (a moved boundary shows here)."""
    r = load_config(write(tmp_path)).routing
    cut = [(p.when, " ".join(p.text.split()[:3]), " ".join(p.text.split()[-3:]))
           for p in [*r.system_parts, *r.tool_parts]]
    assert cut == [
        ("always", "You are a", "assistant. Answer precisely."),
        ("calculation", "Use the units", "with its unit."),
        ("always", "If you are", "data or quotes."),
        ("audit", "When the evidence", "replacement as fact."),
        ("calculation", "Before you use", "before its cause."),
        ("always", "Follow every explicit", "the requested format."),
        ("no_web", "You have no", "how it looks."),
        ("web", "You can search", "how it looks."),
        ("sources", "You can look", "your own knowledge."),
        ("web", "You can look", "your own knowledge."),
        ("calculation", "Compute every number", "depends on it."),
    ]


@pytest.mark.parametrize("key, change, named", [
    ("system_parts", lambda parts: parts[0].update(when="maths"),
     r"routing\.system_parts\.0\.when: .*'maths' is not one of"),
    ("tool_parts", lambda parts: parts[1].update(text="  \n"), r"routing\.tool_parts\.1\.text: .*must not be empty"),
    ("system_parts", lambda parts: parts.clear(), r"routing\.system_parts"),
    ("tool_parts", lambda parts: parts[0].pop("when"), r"routing\.tool_parts\.0\.when"),
])
def test_a_part_that_is_not_one_fails(tmp_path, no_env, key, change, named):
    data = base()
    change(data["routing"][key])
    with pytest.raises(ConfigError, match=named):
        load_config(write(tmp_path, data))


# --- what a route meets and keeps --------------------------------------------------------------------


@pytest.mark.parametrize("request_type", REQUEST_TYPES)
@pytest.mark.parametrize("sources", [True, False])
@pytest.mark.parametrize("calculation", [True, False])
def test_what_a_route_meets_and_keeps(cfg, request_type, sources, calculation):
    route, chat = Route(request_type, True, sources, calculation), request_type == "chat"
    assert route.meets("always")
    assert route.meets("calculation") == (calculation and not chat)
    assert route.meets("sources") == (sources and not chat)
    assert route.meets("audit") == (request_type == "audit")
    k = Knowledge(Kinds({"text": ["chemistry"], "compound": ["chemistry"]}), cfg)
    assert names(k.tools) == ["search_knowledge", "lookup_compound", "calculate", "compute"]
    want = [] if chat else (["search_knowledge", "lookup_compound"] if sources else []) + (
        ["calculate", "compute"] if calculation else [])
    assert names(route.keeps(k.tools)) == want


def test_a_calculator_switched_off_stays_off(cfg):
    cfg.reasoning_policy.tools_off = ["calculate"]
    k = Knowledge(Kinds({"text": ["chemistry"]}), cfg)
    assert names(Route("analytic", False, False, True).keeps(k.tools)) == ["compute"]
    assert names(Route("audit", True, True, True).keeps(k.tools)) == ["search_knowledge", "compute"]
    assert names(Route("factual", True, True, False).keeps(k.tools)) == ["search_knowledge"]


# --- the loop ----------------------------------------------------------------------------------------


@pytest.fixture
def k(cfg, built_store):
    """The five tools of the fixture store, both routing switches on, and the reasoner alone (no checks)."""
    cfg.reasoning_policy.enable_multi_hop_verification = False
    cfg.routing.enabled = cfg.routing.apply = True
    return Knowledge(L1Store(built_store), cfg)


def agent(cfg, fake, knowledge):
    return Agent(cfg, fake.client(cfg.model_backend), knowledge)


async def answer(a, fake, route=None, history=HI, replies=()):
    """(the items, the request bodies after the router's) of one answer by agent `a`; `route`: the router's reply,
    None for an agent without the router; `replies`: the model's replies after it, then every call is answered
    `OK`."""
    fake.requests.clear()
    fake.scripts, fake.chunks = [*([[content(route)]] if route else []), *replies], [content("OK")]
    items = [i async for i in a.run(history)]
    return items, fake.bodies[1 if route else 0:]


def raw(fake, route):
    """The raw request bodies of the last answer, after the router's."""
    return [r.content for r in fake.requests][1 if route else 0:]


LOOKUP = [tool_call("lookup_compound", '{"query": "caffeine"}', call_id="c1"), finish("tool_calls")]


@pytest.mark.anyio
@pytest.mark.parametrize("route, fallback", [(reply("audit", True, True), None),
                                             ("Audit, I think.", "no JSON object")], ids=["audit", "fallback"])
async def test_everything_on_is_the_unrouted_request(cfg, fake, k, route, fallback):
    question = [{"role": "user", "content": "What is the molar mass of caffeine?"}]
    items, bodies = await answer(agent(cfg, fake, k), fake, route, question, [LOOKUP])
    routed = raw(fake, route)
    assert next(i["route"] for i in items if "route" in i)["fallback"] == fallback
    cfg.routing.enabled = False
    await answer(agent(cfg, fake, k), fake, None, question, [LOOKUP])
    assert routed == raw(fake, None) and len(routed) == 2  # a lookup round and the answer, byte for byte
    assert names(bodies[0]["tools"]) == FIVE


@pytest.mark.anyio
async def test_a_general_knowledge_question(cfg, fake, k):
    items, bodies = await answer(agent(cfg, fake, k), fake, reply("factual", False, False))
    assert len(bodies) == 1 and "tools" not in bodies[0] and "tool_choice" not in bodies[0]  # one reasoner call
    assert system(bodies[0]) == texts(cfg.routing.system_parts, "always", "no_web")
    assert not any(s in system(bodies[0]) for s in ("units", "working", "verdict", "look it up", "[S1]", "calculat"))
    assert "".join(i.get("content", "") for i in items) == "OK"


@pytest.mark.anyio
async def test_a_science_fact(cfg, fake, k):
    _, [body] = await answer(agent(cfg, fake, k), fake, reply("factual", True, False))
    r, p = cfg.routing, cfg.reasoning_policy
    assert names(body["tools"]) == FIVE[:3]
    assert system(body) == texts(r.system_parts, "always", "no_web").rstrip() + "\n\n" + texts(r.tool_parts, "sources")
    assert "calculate tool" not in system(body) and words(p.compute_prompt) not in words(system(body))


@pytest.mark.anyio
async def test_a_calculation_outside_the_store(cfg, fake, k):
    _, [body] = await answer(agent(cfg, fake, k), fake, reply("analytic", False, True, facts=False))
    r, p = cfg.routing, cfg.reasoning_policy
    assert names(body["tools"]) == ["calculate", "compute"]
    assert system(body) == (texts(r.system_parts, "always", "calculation", "no_web").rstrip() + "\n\n"
                            + texts(r.tool_parts, "calculation").rstrip() + "\n" + p.compute_prompt)
    assert "[S1]" not in system(body) and "search_knowledge" not in system(body)


@pytest.mark.anyio
async def test_a_calculator_switched_off_takes_its_sentences(cfg, fake, built_store):
    cfg.reasoning_policy.tools_off = ["calculate"]
    k = Knowledge(L1Store(built_store), cfg)
    cfg.reasoning_policy.enable_multi_hop_verification = False
    cfg.routing.enabled = cfg.routing.apply = True
    _, [body] = await answer(agent(cfg, fake, k), fake, reply("analytic", False, True))
    r, p = cfg.routing, cfg.reasoning_policy
    assert names(body["tools"]) == ["compute"]
    assert system(body) == texts(r.system_parts, "always", "calculation", "no_web").rstrip() + "\n" + p.compute_prompt


@pytest.mark.anyio
async def test_the_suite_prompt_switched_off(cfg, fake, k):
    p, r = cfg.reasoning_policy, cfg.routing
    p.use_system_prompt, p.bare_system_prompt = False, "Be brief."
    _, [body] = await answer(agent(cfg, fake, k), fake, reply("factual", True, False))
    assert system(body) == "Be brief.\n\n" + texts(r.tool_parts, "sources")
    p.bare_system_prompt = ""
    _, [body] = await answer(agent(cfg, fake, k), fake, reply("factual", True, False))
    assert system(body) == texts(r.tool_parts, "sources")


@pytest.mark.anyio
async def test_the_tool_prompt_switched_off(cfg, fake, k):
    p, r = cfg.reasoning_policy, cfg.routing
    p.use_tool_prompt = False
    _, [body] = await answer(agent(cfg, fake, k), fake, reply("analytic", True, True))
    assert names(body["tools"]) == FIVE
    assert system(body) == texts(r.system_parts, "always", "calculation", "no_web").rstrip() + "\n" + p.compute_prompt


@pytest.mark.anyio
async def test_a_smaller_head(cfg, fake, k):
    limit_output(cfg)  # every reasoner call may write 1,000 tokens
    question = [{"role": "user", "content": "What is the capital of France?"}]
    route = reply("factual", False, False)
    _, [routed] = await answer(agent(cfg, fake, k), fake, route, question)
    cfg.routing.enabled = False
    _, [plain] = await answer(agent(cfg, fake, k), fake, None, question)
    cpt = cfg.model_backend.chars_per_token
    counted = estimate_tokens(routed["messages"], cpt)  # the routed head: no tool offered
    every = estimate_tokens(routed["messages"], cpt, k.tools)  # the same head, had it counted every tool
    assert counted < every < estimate_tokens(plain["messages"], cpt, plain["tools"])
    cfg.llama_server.ctx_size = 1000 + every - 1  # room for the routed head, not for the tools as well
    items, bodies = await answer(agent(cfg, fake, k), fake, None, question)
    assert "too long for the model's context" in "".join(i.get("content", "") for i in items) and not bodies
    cfg.routing.enabled = True
    items, bodies = await answer(agent(cfg, fake, k), fake, route, question)
    assert next(i["route"] for i in items if "route" in i)["fallback"] is None
    assert len(bodies) == 1 and "".join(i.get("content", "") for i in items) == "OK"


@pytest.mark.anyio
@pytest.mark.parametrize("sources, calculation", [(False, False), (True, True)])
async def test_a_greeting(cfg, fake, k, sources, calculation):
    tb = cfg.reasoning_policy.thinking_budget
    items, [body] = await answer(agent(cfg, fake, k), fake, reply("chat", sources, calculation, facts=False))
    assert system(body) == texts(cfg.routing.system_parts, "always", "no_web")
    assert "tools" not in body and "tool_choice" not in body and FIELD not in body
    assert body["max_tokens"] == tb.answer_tokens and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "> route: chat;" in trace(items) and "> thinking budget" not in trace(items)
    tb.field = ""  # no budget field: the model's max_tokens
    _, [body] = await answer(agent(cfg, fake, k), fake, reply("chat", sources, calculation, facts=False))
    assert body["max_tokens"] == cfg.model_backend.max_tokens
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.anyio
async def test_a_profiles_chat_request(tmp_path, no_env, monkeypatch, fake):
    path = write(tmp_path)
    write_profile(tmp_path, "other", {"routing": {"chat_request": {"chat_template_kwargs": {"enable_thinking": True},
                                                                    "temperature": 0.2}}})
    monkeypatch.setenv(PROFILE_ENV, "other")
    monkeypatch.setenv("ROUTING", "true")
    monkeypatch.setenv("ROUTE_APPLY", "true")
    cfg = load_config(path)
    cfg.model_backend.wait_s, cfg.evidence.enabled = 0, False
    assert cfg.routing.chat_request == {"chat_template_kwargs": {"enable_thinking": True}, "temperature": 0.2}
    _, [body] = await answer(agent(cfg, fake, Knowledge(None, cfg)), fake, reply("chat", False, False))
    assert body["chat_template_kwargs"] == {"enable_thinking": True} and body["temperature"] == 0.2


# --- a prompt of one's own ---------------------------------------------------------------------------


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "haisenberg.agent" and r.levelno == logging.WARNING]


@pytest.mark.anyio
async def test_a_system_prompt_of_ones_own(cfg, fake, k, caplog):
    p, r = cfg.reasoning_policy, cfg.routing
    p.system_prompt = OWN
    with caplog.at_level(logging.WARNING):
        a = agent(cfg, fake, k)
    [warning] = warnings(caplog)
    assert "reasoning_policy.system_prompt" in warning and "whole" in warning and "tool_prompt" not in warning
    _, [chat] = await answer(a, fake, reply("chat", False, False))
    assert system(chat) == OWN and "tools" not in chat
    _, [audit] = await answer(a, fake, reply("audit", True, True))
    assert system(audit) == OWN.rstrip() + "\n\n" + texts(r.tool_parts, *NEEDS).rstrip() + "\n" + p.compute_prompt
    assert names(audit["tools"]) == FIVE
    assert len(warnings(caplog)) == 1  # at start only


@pytest.mark.anyio
async def test_a_tool_prompt_of_ones_own(cfg, fake, k, caplog):
    r = cfg.routing
    cfg.reasoning_policy.tool_prompt = "Look things up first.\n"
    with caplog.at_level(logging.WARNING):
        a = agent(cfg, fake, k)
    [warning] = warnings(caplog)
    assert "reasoning_policy.tool_prompt" in warning and "system_prompt" not in warning
    _, [science] = await answer(a, fake, reply("factual", True, False))
    assert system(science) == texts(r.system_parts, "always", "no_web").rstrip() + "\n\nLook things up first.\n"
    _, [general] = await answer(a, fake, reply("factual", False, False))
    assert system(general) == texts(r.system_parts, "always", "no_web") and "tools" not in general


@pytest.mark.anyio
async def test_no_warning_when_routing_does_not_apply(cfg, fake, k, caplog):
    p = cfg.reasoning_policy
    cfg.routing.apply = False
    p.system_prompt = OWN
    with caplog.at_level(logging.WARNING):
        a = agent(cfg, fake, k)
    assert warnings(caplog) == []
    _, [body] = await answer(a, fake, reply("factual", False, False))
    assert system(body) == OWN.rstrip() + "\n\n" + p.tool_prompt.rstrip() + "\n" + p.compute_prompt
    assert names(body["tools"]) == FIVE


# --- no applying route -------------------------------------------------------------------------------


@pytest.mark.anyio
async def test_recorded_only(cfg, fake, k):
    cfg.routing.apply = False
    items, on = await answer(agent(cfg, fake, k), fake, reply("factual", False, False))
    cfg.routing.enabled = False
    _, off = await answer(agent(cfg, fake, k), fake)
    assert on == off and "> route: factual;" in trace(items)


# --- tools a route does not keep, and the final-answer retry -----------------------------------------

XML_CALC = ("<tool_call>\n<function=calculate>\n<parameter=expressions>\n0.48 * 1000\n</parameter>\n</function>\n"
            "</tool_call>")


@pytest.mark.anyio
@pytest.mark.parametrize("route, kept", [(reply("factual", False, False), []),
                                         (reply("chat", False, False, facts=False), []),
                                         (reply("factual", True, False), FIVE[:3])], ids=["no-tool", "chat", "sources"])
async def test_a_calculation_written_on_a_route_without_the_calculator(cfg, fake, k, route, kept):
    items, bodies = await answer(agent(cfg, fake, k), fake, route, replies=[[content(XML_CALC)], [content("480 g.")]])
    assert "\n\n> tool call written as text: removed, final answer asked again\n" in trace(items)
    assert "> calculate(" not in trace(items) and len(bodies) == 2  # not run: the draft, then the retry
    retry = bodies[1]
    assert not any(m["role"] == "tool" or m.get("tool_calls") for m in retry["messages"])
    if kept:
        assert names(retry["tools"]) == kept and retry["tool_choice"] == "none"
    else:
        assert "tools" not in retry and "tool_choice" not in retry
    assert "".join(i.get("content", "") for i in items) == "480 g."


@pytest.mark.anyio
async def test_a_tool_call_the_route_does_not_keep(cfg, fake, k, built_store):
    args = '{"expressions": ["2 * 3"]}'
    cfg.reasoning_policy.tools_off = ["calculate", "compute"]  # what Knowledge itself answers for an unknown tool
    unknown = Knowledge(L1Store(built_store), cfg).run("calculate", args, Sources())[0]
    cfg.reasoning_policy.tools_off = []
    calc = [tool_call("calculate", args, call_id="k1"), finish("tool_calls")]
    items, bodies = await answer(agent(cfg, fake, k), fake, reply("factual", True, False), replies=[calc])
    assert unknown == "Error: unknown tool 'calculate'; available: search_knowledge, lookup_compound, lookup_constant"
    assert bodies[1]["messages"][-1] == {"role": "tool", "tool_call_id": "k1", "content": unknown}
    assert f"- error: {unknown[len('Error: '):]}\n" in trace(items) and "2 * 3 = 6" not in trace(items)


@pytest.mark.anyio
async def test_a_routed_retry_without_tools(cfg, fake, k):
    empty = [reasoning("all of it in the thinking"), finish("stop")]
    items, bodies = await answer(agent(cfg, fake, k), fake, reply("factual", False, False), replies=[empty])
    assert "\n\n> empty answer: final answer asked again\n" in trace(items) and len(bodies) == 2
    retry = bodies[1]
    assert "tools" not in retry and "tool_choice" not in retry and FIELD not in retry
    assert {f: retry[f] for f in cfg.reasoning_policy.answer_retry_request} == cfg.reasoning_policy.answer_retry_request


@pytest.mark.anyio
async def test_the_chat_retry_follows_the_chat_request(cfg, fake, k):
    p, tb = cfg.reasoning_policy, cfg.reasoning_policy.thinking_budget
    cfg.routing.chat_request = {"chat_template_kwargs": {"enable_thinking": True}, "temperature": 0.3}
    p.answer_retry_request = {"chat_template_kwargs": {"enable_thinking": False}}
    empty = [reasoning("all of it in the thinking"), finish("stop")]
    _, [first, retry] = await answer(agent(cfg, fake, k), fake, reply("chat", False, False, facts=False),
                                     replies=[empty])
    assert first["max_tokens"] == retry["max_tokens"] == tb.answer_tokens
    assert first["temperature"] == retry["temperature"] == 0.3  # the chat request, in both
    assert first["chat_template_kwargs"] == {"enable_thinking": True}
    assert retry["chat_template_kwargs"] == {"enable_thinking": False}  # answer_retry_request merged last
    assert not any(f in body for body in (first, retry) for f in ("tools", "tool_choice", FIELD))


@pytest.mark.anyio
async def test_a_sources_part_needs_a_knowledge_tool(cfg, fake, built_store):
    p, r = cfg.reasoning_policy, cfg.routing
    p.tools_off = ["search_knowledge", "lookup_compound", "lookup_constant"]
    p.enable_multi_hop_verification = False
    r.enabled = r.apply = True
    _, [body] = await answer(agent(cfg, fake, Knowledge(L1Store(built_store), cfg)), fake, reply("audit", True, True))
    assert names(body["tools"]) == ["calculate", "compute"]
    assert system(body) == (p.system_prompt.rstrip() + "\n\n" + texts(r.tool_parts, "calculation").rstrip() + "\n"
                            + p.compute_prompt)
    assert "[S1]" not in system(body)
