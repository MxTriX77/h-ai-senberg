"""Room for the conversation (agent-loop "Room for the conversation", "Context budget"; app-config "Conversation room
settings"; eval-runner "History in the item log"): the switch and its two backend values, the safe count, the
reserve by tools, the head as measured, the retry on a refusal for length and the history item."""

import re
import shutil

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import REPO, content, finish, reasoning, tool_call
from evals import layers
from evals.bare import Bare
from evals.run import read_logs, run_eval
from general_items import item, ready
import haisenberg.agent as agent_module
from haisenberg.agent import CUT_NOTE, Agent
from haisenberg.config import PROFILE_ENV, ConfigError, load_config
from haisenberg.l1.store import L1Store
from haisenberg.llm import PER_MESSAGE, UpstreamError, estimate_tokens, safe_prefix, safe_tokens
from haisenberg.server import create_app
from haisenberg.tools import Knowledge
from test_agent import LONG_TASK, limit_output, lookup_round
from test_config import base, write, write_profile
from test_eval_layers import ENV, TURNS
from test_route_apply import FIVE, names
from test_route_apply import reply as route
from test_router import no_env  # noqa: F401 (a fixture)
from test_server import chat, events

LLAMA_TOO_LONG = "the request exceeds the available context size, try increasing it"  # llama-server's wording
OPENAI_TOO_LONG = "This model's maximum context length is 8192 tokens. However, your messages resulted in 9000 tokens."
CPT = 2.0  # the shipped chars_per_token


# --- the config --------------------------------------------------------------------------------------


def test_shipped_values(tmp_path, no_env, monkeypatch):
    cfg = load_config(write(tmp_path))
    mb = cfg.model_backend
    assert cfg.reasoning_policy.keep_conversation is False
    assert mb.usage_request == {"stream_options": {"include_usage": True}}
    too_long = re.compile(mb.too_long_error)
    assert too_long.search(LLAMA_TOO_LONG) and too_long.search(OPENAI_TOO_LONG)
    assert too_long.search("Input is too long for this model") and too_long.search("exceeds the context window")
    assert not too_long.search("Invalid tool call") and not too_long.search("bad")
    row = next(line.split() for line in layers.table(cfg).splitlines() if line.startswith("keep_conversation "))
    assert row[1:3] == ["off", "reasoning_policy.keep_conversation"]
    monkeypatch.setenv("KEEP_CONVERSATION", "true")
    on = load_config(write(tmp_path))
    assert on.reasoning_policy.keep_conversation is True and layers.switches(on)["keep_conversation"]
    assert layers.apply_arm(cfg, layers.BARE, plus=["keep_conversation"])[0] == "bare-plus-keep_conversation"


@pytest.mark.parametrize("value", ["(", "  "])
def test_a_bad_expression(tmp_path, no_env, value):
    data = base()
    data["model_backend"]["too_long_error"] = value
    with pytest.raises(ConfigError, match=r"model_backend\.too_long_error"):
        load_config(write(tmp_path, data))


def test_a_profile_sets_the_values(tmp_path, no_env, monkeypatch):
    path = write(tmp_path)
    write_profile(tmp_path, "other", {"model_backend": {"usage_request": None, "too_long_error": "prompt is too big"},
                                      "reasoning_policy": {"keep_conversation": True}})
    monkeypatch.setenv(PROFILE_ENV, "other")
    cfg = load_config(path)
    assert cfg.model_backend.usage_request is None  # null replaces the shipped mapping
    assert cfg.model_backend.too_long_error == "prompt is too big" and cfg.reasoning_policy.keep_conversation is True
    write_profile(tmp_path, "other", {"model_backend": {"usage_request": {"usage": True}}})
    assert load_config(path).model_backend.usage_request == {"stream_options": {"include_usage": True}, "usage": True}


# --- the safe count ----------------------------------------------------------------------------------


def one(text, role="user"):
    return [{"role": role, "content": text}]


def test_lowercase_letters_and_spaces_count_as_today():
    for text in ("hello world", "why does that happen", "привет мир", "αθήναι και σπάρτη", "straße\técole\n",
                 "նատրիում"):
        assert safe_tokens(one(text), 2.0) == estimate_tokens(one(text), 2.0), text
    assert safe_tokens(one("hello world"), 2.0) == 6 + PER_MESSAGE  # 11 characters at 2.0


def test_digits_count_as_tokens():
    assert safe_tokens(one("7" * 3000, "assistant"), 2.0) == 3000 + PER_MESSAGE
    assert estimate_tokens(one("7" * 3000, "assistant"), 2.0) == 1500 + PER_MESSAGE


@pytest.mark.parametrize("char, size", [("😀", 4), ("𝑥", 4), ("A", 1), ("Ж", 2), ("水", 3), ("7", 1), (".", 1), ("×", 2),
                                        ("ｆ", 3), ("ᴀ", 3), ("ა", 3)],
                         ids=["emoji", "mathematical italic (lowercase)", "capital Latin", "capital Cyrillic", "Chinese",
                              "digit", "mark", "multiplication sign", "fullwidth lowercase", "small capital",
                              "Georgian (lowercase of 3 bytes)"])
def test_every_other_character_counts_its_bytes(char, size):
    assert len(char.encode("utf-8")) == size
    assert safe_tokens(one(char * 1000), 2.0) == 1000 * size + PER_MESSAGE  # e.g. 1,000 emoji: 4,000 tokens


def test_mixed_text():
    # a s s g m o l and two spaces at 2.0 = 5; the capital, the 9 digits and marks one byte each
    assert safe_tokens(one("Mass: 194.19 g/mol."), 2.0) == 5 + 10 + PER_MESSAGE
    # four spaces (one of them narrow) at 2.0 = 2; H O 1 0 C K one byte each, the subscript 3, ×, ³ and ° 2 each
    assert safe_tokens(one("H₂O × 10³ °C\u202fK"), 2.0) == 2 + 6 + 3 + 6 + PER_MESSAGE
    assert safe_tokens(one("ab", "user") + one("12", "assistant"), 2.0) == 1 + 2 + 2 * PER_MESSAGE


def test_an_uncased_script_counts_its_bytes():
    assert safe_tokens(one("水是由氢和氧组成"), 2.0) == 24 + PER_MESSAGE  # Chinese: 8 letters of 3 bytes
    assert safe_tokens(one("مرحبا بالعالم"), 2.0) == 24 + 1 + PER_MESSAGE  # Arabic: 12 letters of 2 bytes; the space


def test_tool_calls_and_content_parts():
    call = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "calculate", "arguments": '{"expressions": ["2*3"]}'}}]}
    # calculate: 9 letters; the arguments: e x p r e s s i o n s and one space = 12 at 2.0, 12 other characters;
    # the allowance for the message and for the call (its markup is in no text)
    assert safe_tokens([call], 2.0) == 5 + 6 + 12 + 2 * PER_MESSAGE
    two = {**call, "tool_calls": call["tool_calls"] * 2}
    assert safe_tokens([two], 2.0) == 21 + 24 + 3 * PER_MESSAGE  # 42 letters and spaces at 2.0, 24 marks
    parts = [{"role": "user", "content": [{"type": "text", "text": "ab 12"}, {"type": "image_url"}]}]
    assert safe_tokens(parts, 2.0) == 2 + 2 + PER_MESSAGE
    assert safe_tokens([{"role": "user", "content": ""}], 2.0) == PER_MESSAGE and safe_tokens([], 2.0) == 0


def test_the_longest_start_that_fits():
    assert safe_prefix("ab" * 10, 5, 2.0) == "ab" * 5  # ten letters are 5 tokens, eleven are 6
    assert safe_prefix("12345", 3, 2.0) == "123" and safe_prefix("x", 0, 2.0) == "" and safe_prefix("x", -4, 2.0) == ""
    text = "Kc = 4.2 × 10⁻³ mol·L⁻¹ at 298 K; ΔH° = −92.4 kJ/mol.\n" * 40  # dense like the model's science answers
    assert safe_prefix(text, 10**6, 2.0) is text
    for tokens in (1, 17, 250, 999):
        start = safe_prefix(text, tokens, 2.0)
        one_more = text[:len(start) + 1]
        assert safe_tokens(one(start), 2.0) - PER_MESSAGE <= tokens < safe_tokens(one(one_more), 2.0) - PER_MESSAGE
    assert len(safe_prefix(text, 999, 2.0)) < 2 * 999  # today's cut (tokens x chars_per_token characters) keeps more
    assert safe_prefix("ÄÄÄ", 5, 2.0) == "ÄÄ" and safe_prefix("😀😀", 7, 2.0) == "😀"  # bytes: 2 and 4 each


# --- the loop: fixtures and helpers ------------------------------------------------------------------

Q = {"role": "user", "content": "And why?"}


@pytest.fixture
def k(cfg, built_store):
    """The five tools of the fixture store, the switch on, and the reasoner alone (no checks)."""
    cfg.reasoning_policy.enable_multi_hop_verification = False
    cfg.reasoning_policy.keep_conversation = True
    return Knowledge(L1Store(built_store), cfg)


def agent(cfg, fake, knowledge):
    return Agent(cfg, fake.client(cfg.model_backend), knowledge)


def usage(prompt_tokens):
    """The last chunk of a stream whose request asked for usage (OpenAI stream_options.include_usage)."""
    return {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1}}


async def answer(a, fake, history, replies=(), router=None):
    """(the items, the request bodies after the router's) of one answer by agent `a`; `router`: the router's reply,
    `replies`: the model's replies after it, then every call is answered `OK`."""
    fake.requests.clear()
    fake.scripts, fake.chunks = [*([[content(router)]] if router else []), *replies], [content("OK")]
    items = [i async for i in a.run(history)]
    return items, fake.bodies[1 if router else 0:]


def trace(items):
    return "".join(i.get("reasoning_content", "") for i in items)


def said(items):
    return "".join(i.get("content", "") for i in items)


def turns(n, chars=1000):
    """n earlier messages, user first, of `chars` letters and spaces each (the safe count is today's for them)."""
    return [{"role": ("user", "assistant")[i % 2], "content": (f"turn {chr(97 + i % 26)} " + "word " * chars)[:chars]}
            for i in range(n)]


def refuse(fake, *answers):
    """Answer the next requests with these (status, message) refusals in order (None: as scripted)."""
    handler, queue = fake.handler, list(answers)

    async def refusing(request):
        if not queue or (refusal := queue.pop(0)) is None:
            return await handler(request)
        fake.requests.append(request)
        return httpx.Response(refusal[0], json={"error": {"message": refusal[1]}})

    fake.handler = refusing


# --- the reserve and the safe count in the loop ------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize("request_type, sources, calculation, share", [
    ("factual", True, False, (1, 2)), ("analytic", False, True, (3, 5)), ("factual", False, False, (3, 5))],
    ids=["a knowledge tool", "calculator tools only", "no tool"])
async def test_the_reserve_follows_the_tools_offered(cfg, fake, k, request_type, sources, calculation, share):
    cfg.routing.enabled = cfg.routing.apply = True
    limit_output(cfg)  # every reasoner call may write 1,000 tokens
    cfg.llama_server.ctx_size = 1000 + 16000  # a prompt budget of 16,000 tokens
    history = [*turns(60), Q]
    a = agent(cfg, fake, k)
    _, [body] = await answer(a, fake, history, router=route(request_type, sources, calculation))
    tools, sent = body.get("tools", []), body["messages"]
    room, kept = 16000 * share[0] // share[1], len(sent) - 1
    assert a._estimate(sent, tools) <= room < a._estimate([sent[0], *history[-kept - 2:]], tools)  # one turn more
    assert 3 < kept < len(history) and sent[1]["role"] == "user"


@pytest.mark.parametrize("strict", [False, True], ids=["the safe count", "every character a token"])
def test_trimming_counts_each_message_once(cfg, fake, k, monkeypatch, strict):
    a = agent(cfg, fake, k)
    system = {"role": "system", "content": a._system(None, k.tools)}
    history, room = [*turns(3000, chars=50), Q], 12288 // 2  # 3,000 earlier messages; half of the budget
    counted = []

    def counting(count):
        def wrapper(messages, *args, **kwargs):
            counted.extend(id(m) for m in messages)
            return count(messages, *args, **kwargs)
        return wrapper

    for name in ("safe_tokens", "estimate_tokens"):
        monkeypatch.setattr(agent_module, name, counting(getattr(agent_module, name)))
    kept = a._fit_history([system], history, 12288, k.tools, strict)
    assert sorted(counted) == sorted(id(m) for m in [system, *history])  # the head and every message once
    monkeypatch.undo()
    assert kept == history[-len(kept):] and kept[0]["role"] == "user" and 10 < len(kept) < 200
    count = (lambda ms: estimate_tokens(ms, 1)) if strict else (lambda ms: sum(a._count(m) for m in ms))
    assert a._estimate([system], k.tools) + count(kept) <= room < a._estimate([system], k.tools) + count(
        history[-len(kept) - 2:])  # one turn more would not fit


@pytest.mark.anyio
async def test_a_digit_dense_history_is_counted_by_the_safe_rule(cfg, fake, built_store):
    cfg.reasoning_policy.keep_conversation, cfg.reasoning_policy.max_search_depth = True, 0  # no tool: three fifths
    limit_output(cfg)
    k = Knowledge(L1Store(built_store), cfg)
    digits, letters = ({"role": "assistant", "content": c * 3000} for c in ("7", "x"))
    assert agent(cfg, fake, k)._estimate([digits], []) == 3000 + PER_MESSAGE + PER_MESSAGE  # not 1,500; the request
    question, follow_up = {"role": "user", "content": "List the sevens."}, {"role": "user", "content": "Why so many?"}
    system = {"role": "system", "content": cfg.reasoning_policy.system_prompt}
    fits = agent(cfg, fake, k)._estimate([system, question, letters, follow_up], [])
    cfg.llama_server.ctx_size = 1000 + -(-fits * 5 // 3)  # three fifths of the budget hold the letters
    a = agent(cfg, fake, k)
    _, [body] = await answer(a, fake, [question, letters, follow_up])
    assert body["messages"] == [system, question, letters, follow_up]
    _, [body] = await answer(a, fake, [question, digits, follow_up])  # as many characters, twice the tokens
    assert body["messages"] == [system, follow_up]


@pytest.mark.anyio
async def test_a_tool_result_is_cut_by_the_safe_count(cfg, fake, k, monkeypatch):
    limit_output(cfg)
    cfg.llama_server.ctx_size = 1000 + 8000
    dense = "4.2 × 10⁻³ mol/L, 298 K; " * 2000  # about 1.3 characters per token by the safe count
    monkeypatch.setattr(k, "run", lambda name, args, sources, kk=None: (dense, ["[S1] X"], ["S1"]))
    a = agent(cfg, fake, k)
    items, (_, second) = await answer(a, fake, [Q], [lookup_round(), [content("answer")]])
    result = next(m["content"] for m in second["messages"] if m["role"] == "tool")
    assert result.endswith(CUT_NOTE) and "result shortened to fit" in trace(items) and second["tool_choice"] == "none"
    empty = [{**m, "content": ""} if m["role"] == "tool" else m for m in second["messages"]]
    room, kept = 8000 - a._estimate(empty, k.tools), result[: -len(CUT_NOTE)]  # tokens left for the result's text
    assert room - 30 < safe_tokens([{"content": kept}], CPT) - PER_MESSAGE <= room
    assert len(kept) < room * CPT - len(CUT_NOTE)  # today's cut keeps room x chars_per_token characters
    assert a._estimate(second["messages"], k.tools) <= 8000


@pytest.mark.anyio
@pytest.mark.parametrize("reported", [None, 2200], ids=["no usage", "usage reported"])
async def test_worst_case_tool_rounds_stay_within_context(cfg, fake, k, monkeypatch, reported):
    limit_output(cfg)
    cfg.llama_server.ctx_size = 1000 + 9000
    big = "1234567890, " * 4000  # one result is larger than all the room left
    monkeypatch.setattr(k, "run", lambda name, args, sources, kk=None: (big, ["[S1] X"], ["S1"]))
    two_calls = [tool_call("lookup_compound", '{"query": "caffeine"}', index=0, call_id="c1"),
                 tool_call("lookup_compound", '{"query": "caffeine"}', index=1, call_id="c2"), finish("tool_calls"),
                 *([usage(reported)] if reported else [])]
    a = agent(cfg, fake, k)
    items, bodies = await answer(a, fake, [*turns(8), Q], [two_calls, [content("answer")]])
    assert said(items) == "answer" and len(bodies) == 2 and bodies[1]["tool_choice"] == "none"
    assert bool(a.heads) == bool(reported)
    assert all(a._estimate(b["messages"], k.tools) + b["max_tokens"] <= cfg.context_tokens for b in bodies)
    results = [m["content"] for m in bodies[1]["messages"] if m["role"] == "tool"]
    assert len(results) == 2 and all(r.endswith(CUT_NOTE) for r in results)


# --- the head as measured ----------------------------------------------------------------------------


@pytest.mark.anyio
async def test_the_reasoner_asks_for_usage(cfg, fake, k):
    a = agent(cfg, fake, k)
    _, (first, retry) = await answer(a, fake, [Q], [[reasoning("all of it in the thinking"), finish("stop")]])
    assert first["stream_options"] == retry["stream_options"] == {"include_usage": True}  # the retry too
    cfg.routing.enabled = True
    await answer(agent(cfg, fake, k), fake, [Q], router=route("factual", True, False))
    router_call, reasoner = fake.bodies
    assert "stream_options" not in router_call and reasoner["stream_options"] == {"include_usage": True}
    cfg.reasoning_policy.keep_conversation = False
    empty = [[reasoning("x"), finish("stop")]]  # the retry follows
    await answer(agent(cfg, fake, k), fake, [Q], empty, router=route("factual", True, False))
    assert len(fake.bodies) == 3 and not any("stream_options" in b for b in fake.bodies)


@pytest.mark.anyio
async def test_the_head_is_learned(cfg, fake, k):
    a = agent(cfg, fake, k)
    _, [body] = await answer(a, fake, [Q], [[content("OK"), usage(2200)]])
    system = body["messages"][0]
    assert estimate_tokens([system], CPT, k.tools) > 2200  # its character estimate (today's rule)
    request = PER_MESSAGE  # the template's prompt for the reply, once per request
    assert a._estimate([system], k.tools) == 2200 + request
    assert a._estimate([system, Q], k.tools) == 2200 + request + safe_tokens([Q], CPT)
    await answer(a, fake, [*turns(2), Q], [[content("OK"), usage(5000)]])  # a larger prompt does not raise it
    assert a._estimate([system], k.tools) == 2200 + request
    await answer(a, fake, [Q], [[content("OK"), usage(2150)]])
    assert a._estimate([system], k.tools) == 2150 + request
    calc = [t for t in k.tools if t["function"]["name"] in ("calculate", "compute")]
    assert a._estimate([system], calc) == estimate_tokens([system], CPT, calc) + request  # another tool set
    other = {"role": "system", "content": "Be brief."}
    assert a._estimate([other], k.tools) == estimate_tokens([other], CPT, k.tools) + request  # another system text


@pytest.mark.anyio
async def test_each_head_learns_from_its_own_requests(cfg, fake, k):
    cfg.reasoning_policy.max_search_depth = 1  # a lookup round, then a round of the calculator alone, then none
    calc_round = [tool_call("calculate", '{"expressions": ["2*3"]}', call_id="k1"), finish("tool_calls")]
    a = agent(cfg, fake, k)
    _, bodies = await answer(a, fake, [Q], [[*lookup_round(), usage(1500)], [*calc_round, usage(1100)],
                                            [content("6"), usage(10)]])
    calc = ["calculate", "compute"]
    assert [names(b["tools"]) for b in bodies] == [FIVE, calc, calc]
    assert "tool_choice" not in bodies[1] and bodies[2]["tool_choice"] == "none"
    system, calc_tools = bodies[0]["messages"][0], [t for t in k.tools if t["function"]["name"] in calc]
    assert a._estimate([system], k.tools) == 1500 + PER_MESSAGE
    assert a._estimate([system], calc_tools) == 1100 + PER_MESSAGE  # not 10: tool_choice "none" teaches nothing


@pytest.mark.anyio
async def test_a_backend_without_usage(cfg, fake, k):
    a = agent(cfg, fake, k)
    items, [body] = await answer(a, fake, [Q])
    system = body["messages"][0]
    assert said(items) == "OK" and a.heads == {}
    assert a._estimate([system], k.tools) == estimate_tokens([system], CPT, k.tools) + PER_MESSAGE  # today's stays


@pytest.mark.anyio
async def test_a_report_that_cannot_be_the_whole_prompt(cfg, fake, k):
    a = agent(cfg, fake, k)
    _, [body] = await answer(a, fake, [Q], [[content("OK"), usage(12)]])
    chars = estimate_tokens(body["messages"], 1, body["tools"]) - PER_MESSAGE * len(body["messages"])
    assert chars > 7000 and a.heads == {}  # 12 tokens for 7,000 characters: what a cache hit left to read, at most
    await answer(a, fake, [Q], [[content("OK"), usage(-(-chars // 8))]])
    assert a._estimate(body["messages"][:1], k.tools) == -(-chars // 8) + PER_MESSAGE  # an eighth is believed


@pytest.mark.anyio
async def test_a_profile_without_the_usage_option(tmp_path, no_env, monkeypatch, fake, built_store):
    path = write(tmp_path)
    write_profile(tmp_path, "other", {"model_backend": {"usage_request": None}})
    monkeypatch.setenv(PROFILE_ENV, "other")
    monkeypatch.setenv("KEEP_CONVERSATION", "true")
    cfg = load_config(path)
    cfg.model_backend.wait_s, cfg.evidence.enabled = 0, False
    cfg.reasoning_policy.enable_multi_hop_verification, cfg.reasoning_policy.max_search_depth = False, 0
    a = agent(cfg, fake, Knowledge(L1Store(built_store), cfg))
    items, [body] = await answer(a, fake, [*turns(2), Q], [[content("OK"), usage(100)]])
    assert "stream_options" not in body and {"history": {"given": 2, "kept": 2}} in items
    assert a._estimate([{"role": "user", "content": "7" * 3000}], []) == 3000 + 2 * PER_MESSAGE  # the count holds
    history = [*turns(20), Q]
    kept = a._fit_history([], history, 10000, [])  # and the share without tools: three fifths
    assert a._estimate(kept, []) <= 6000 < a._estimate(history[-len(kept) - 2:], []) and len(kept) < len(history)


# --- the brief's regression: a short follow-up after a long answer ----------------------------------

QUESTION = {"role": "user", "content": "Why does water boil at a lower temperature on a mountain?"}
LONG_ANSWER = {"role": "assistant", "content": (  # 6,000 characters of prose with a few numbers
    "Water boils at a lower temperature at altitude because the air pressure is lower there. At 3,000 m the "
    "pressure is about 70 kPa, and water boils near 90 °C. " * 60)[:6000]}
FOLLOW_UP = {"role": "user", "content": "Why does that happen?"}
CONVERSATION = [QUESTION, LONG_ANSWER, FOLLOW_UP]


@pytest.mark.anyio
async def test_a_follow_up_after_a_long_answer_with_lookups_offered(cfg, fake, k):
    """A route that offers the knowledge tools (all five), the shipped context, the backend reports usage."""
    cfg.routing.enabled = cfg.routing.apply = True
    lookups = route("analytic", True, True)
    a = agent(cfg, fake, k)
    _, [first] = await answer(a, fake, [QUESTION], [[content(LONG_ANSWER["content"]), usage(2190)]], router=lookups)
    assert names(first["tools"]) == FIVE and first["thinking_budget_tokens"] == 1024
    _, [body] = await answer(a, fake, CONVERSATION, router=lookups)
    assert body["messages"] == [first["messages"][0], *CONVERSATION]
    cfg.reasoning_policy.keep_conversation = False  # today: the answer is left out
    _, [body] = await answer(agent(cfg, fake, k), fake, CONVERSATION, router=lookups)
    assert body["messages"] == [first["messages"][0], FOLLOW_UP]


@pytest.mark.anyio
async def test_a_follow_up_after_a_long_answer_without_tools(cfg, fake, k):
    """A route that offers no tool and a backend that never reports usage. With the shipped 16,384 tokens such a
    route keeps the answer without the switch too (its head is small since route-prompt-tools); with 10,752 (a
    prompt budget of 6,656) half of the budget is too small for it and three fifths are not."""
    cfg.routing.enabled = cfg.routing.apply = True
    cfg.llama_server.ctx_size = 10752
    no_tools = route("factual", False, False)
    a = agent(cfg, fake, k)
    _, [body] = await answer(a, fake, CONVERSATION, router=no_tools)
    assert "tools" not in body and body["messages"][1:] == CONVERSATION and a.heads == {}
    cfg.reasoning_policy.keep_conversation = False
    _, [body] = await answer(agent(cfg, fake, k), fake, CONVERSATION, router=no_tools)
    assert body["messages"][1:] == [FOLLOW_UP]


@pytest.mark.anyio
async def test_the_same_follow_up_today(cfg, fake, k):
    cfg.reasoning_policy.keep_conversation = False
    _, [body] = await answer(agent(cfg, fake, k), fake, CONVERSATION)
    assert names(body["tools"]) == FIVE and [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][1] == FOLLOW_UP


# --- a refusal for length ----------------------------------------------------------------------------


@pytest.fixture
def plain(cfg, built_store):
    """The switch on and no tool (all of the prompt budget for the conversation)."""
    cfg.reasoning_policy.enable_multi_hop_verification = False
    cfg.reasoning_policy.keep_conversation, cfg.reasoning_policy.max_search_depth = True, 0
    return Knowledge(L1Store(built_store), cfg)


@pytest.mark.anyio
@pytest.mark.parametrize("status, message", [(400, LLAMA_TOO_LONG), (413, OPENAI_TOO_LONG)])
async def test_refused_as_too_long(cfg, fake, plain, status, message):
    refuse(fake, (status, message))
    a = agent(cfg, fake, plain)
    history = [*turns(6), Q]
    items, (first, second) = await answer(a, fake, history)
    assert first["messages"][1:] == history  # all of it by the safe count
    sent = second["messages"]
    assert sent[0] == first["messages"][0] and sent[1:] == history[-len(sent) + 1:]
    assert 2 < len(sent) < len(first["messages"])
    budget = cfg.context_tokens - first["max_tokens"]
    assert a._estimate(sent[:1], []) + estimate_tokens(sent[1:], 1) <= budget // 2  # every character a token, half
    assert said(items) == "OK" and {"history": {"given": 6, "kept": len(sent) - 2}} in items


@pytest.mark.anyio
@pytest.mark.parametrize("keep, status, message", [(True, 400, "Invalid tool call"), (True, 500, LLAMA_TOO_LONG),
                                                    (False, 400, LLAMA_TOO_LONG)],
                         ids=["another reason", "another status", "switched off"])
async def test_refused_for_another_reason(cfg, fake, plain, keep, status, message):
    cfg.reasoning_policy.keep_conversation = keep
    refuse(fake, (status, message))
    with pytest.raises(UpstreamError) as e:
        await answer(agent(cfg, fake, plain), fake, [*turns(2), Q])
    assert (e.value.status, e.value.message) == (status, message) and len(fake.requests) == 1  # as before


@pytest.mark.anyio
async def test_refused_twice_or_after_the_first_call(cfg, fake, k):
    refuse(fake, (400, LLAMA_TOO_LONG), (400, LLAMA_TOO_LONG))
    with pytest.raises(UpstreamError, match="exceeds the available context size"):
        await answer(agent(cfg, fake, k), fake, [*turns(2), Q])
    assert len(fake.requests) == 2
    refuse(fake, None, (400, LLAMA_TOO_LONG))  # the second call of the answer, after a lookup round: not retried
    with pytest.raises(UpstreamError, match="exceeds the available context size"):
        await answer(agent(cfg, fake, k), fake, [Q], [lookup_round()])
    assert len(fake.requests) == 2


@pytest.mark.anyio
async def test_refused_on_a_chat_route(cfg, fake, k):
    cfg.routing.enabled = cfg.routing.apply = True
    refuse(fake, None, (400, LLAMA_TOO_LONG))  # the router's call goes through, the reasoner's first one is refused
    history = [*turns(6, chars=2000), Q]
    items, (first, second) = await answer(agent(cfg, fake, k), fake, history, router=route("chat", False, False, False))
    assert first["messages"][1:] == history and 2 < len(second["messages"]) < len(first["messages"])
    tb = cfg.reasoning_policy.thinking_budget
    for body in (first, second):  # the chat request both times
        assert body["max_tokens"] == tb.answer_tokens and body["chat_template_kwargs"] == {"enable_thinking": False}
        assert "tools" not in body and "thinking_budget_tokens" not in body
    assert said(items) == "OK" and {"history": {"given": 6, "kept": len(second["messages"]) - 2}} in items


@pytest.mark.anyio
async def test_refused_after_the_thinking_budget_shrank(cfg, fake, plain):
    tb = cfg.reasoning_policy.thinking_budget
    question = {"role": "user", "content": LONG_TASK}  # its own budget: over 3,900 thinking tokens
    system = {"role": "system", "content": cfg.reasoning_policy.system_prompt}
    need = agent(cfg, fake, plain)._estimate([system, question], [])
    cfg.llama_server.ctx_size = need + tb.min_tokens + 500 + tb.answer_tokens  # it fits with 1,524 thinking tokens
    refuse(fake, (400, LLAMA_TOO_LONG))
    a = agent(cfg, fake, plain)
    items, (first, second) = await answer(a, fake, [*turns(2), question])
    assert first["messages"] == second["messages"] == [system, question]  # the earlier turns were already left out
    for body in (first, second):  # the shrunk budget both times, within the context
        assert (body["thinking_budget_tokens"], body["max_tokens"]) == (1524, 1524 + tb.answer_tokens)
        assert a._estimate(body["messages"], []) + body["max_tokens"] <= cfg.context_tokens
    assert "(shrunk to fit the prompt)" in trace(items) and said(items) == "OK"


def test_the_failure_reaches_a_chat_client_as_before(cfg, fake, plain):
    refuse(fake, (400, LLAMA_TOO_LONG), (400, LLAMA_TOO_LONG))
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), plain)) as c:
        r = chat(c, [*turns(2), Q])
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events(r.text) if e != "[DONE]")
    assert "could not be completed" in text and LLAMA_TOO_LONG in text and len(fake.requests) == 2


# --- what was left out is said -----------------------------------------------------------------------


@pytest.mark.anyio
async def test_left_out_turns_are_said(cfg, fake, k):
    cfg.routing.enabled = cfg.routing.apply = True
    limit_output(cfg)  # every reasoner call may write 1,000 tokens (a thinking budget of 500)
    no_tools = route("factual", False, False)
    history = [*turns(6), Q]
    _, [body] = await answer(agent(cfg, fake, k), fake, [Q], router=no_tools)
    system = body["messages"][0]
    fits = agent(cfg, fake, k)._estimate([system, *history[2:]], [])
    cfg.llama_server.ctx_size = 1000 + -(-fits * 5 // 3)  # three fifths of the budget hold 4 of 6
    a = agent(cfg, fake, k)
    items, [body] = await answer(a, fake, history, [[reasoning("thinking"), content("Because.")]], router=no_tools)
    assert body["messages"] == [system, *history[2:]]
    line = {"reasoning_content": "\n\n> history: 2 of 6 earlier messages left out (context budget)\n"}
    at = [items.index({"reasoning_content": "Because."}), items.index({"history": {"given": 6, "kept": 4}}),
          items.index(line), next(n for n, i in enumerate(items) if "route" in i),
          next(n for n, i in enumerate(items) if "> thinking budget" in i.get("reasoning_content", "")),
          items.index({"draft": "Because."})]
    assert at == sorted(at) and at[2] == at[1] + 1  # after the reasoner, before the route, the budget and the draft
    items, _ = await answer(a, fake, history[2:], router=no_tools)
    assert {"history": {"given": 4, "kept": 4}} in items and "> history" not in trace(items)


@pytest.mark.anyio
async def test_the_history_item_follows_the_tool_rounds(cfg, fake, k):
    a = agent(cfg, fake, k)
    items, _ = await answer(a, fake, [*turns(2), Q], [lookup_round(), [content("Caffeine [S1].")]])
    hist = items.index({"history": {"given": 2, "kept": 2}})
    assert items.index({"reasoning_content": "Caffeine [S1]."}) < hist < items.index({"draft": "Caffeine [S1]."})
    assert sum("history" in i for i in items) == 1
    items, bodies = await answer(a, fake, [{"role": "user", "content": "x" * 99999}])  # refused as too long: none
    assert not bodies and "too long" in said(items) and not any("history" in i for i in items)
    cfg.reasoning_policy.keep_conversation = False
    items, _ = await answer(agent(cfg, fake, k), fake, [*turns(2), Q])
    assert not any("history" in i for i in items) and "> history" not in trace(items)


def test_nothing_of_the_item_on_the_wire(cfg, fake, k):
    history = [*turns(6), Q]
    system = {"role": "system", "content": agent(cfg, fake, k)._system(None, k.tools)}
    fits = agent(cfg, fake, k)._estimate([system, *history[2:]], k.tools)
    cfg.llama_server.ctx_size = cfg.model_backend.max_tokens + 2 * fits + 1  # half of the budget holds 4 of 6
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), k)) as c:
        r = chat(c, history)
    deltas = [e["choices"][0]["delta"] for e in events(r.text) if e != "[DONE]"]
    assert fake.bodies[0]["messages"] == [system, *history[2:]]
    assert all(set(d) <= {"role", "content", "reasoning_content"} for d in deltas)
    assert "> history: 2 of 6 earlier messages left out (context budget)" in "".join(
        d.get("reasoning_content", "") for d in deltas)


# --- the item log ------------------------------------------------------------------------------------


@pytest.fixture
def shipped(tmp_path, built_store, monkeypatch):
    """The shipped config as an eval run loads it, with the fixture store as its knowledge store."""
    for name in (*ENV, "KEEP_CONVERSATION"):
        monkeypatch.delenv(name, raising=False)
    dest = tmp_path / "config" / "config.yaml"
    dest.parent.mkdir(parents=True)
    shutil.copy(REPO / "config" / "config.yaml", dest)
    cfg = load_config(dest)
    cfg.model_backend.wait_s = 0
    cfg.retrieval.stores["encyclopedia"].path = built_store
    cfg.verifier.checkers = []
    return cfg


@pytest.mark.anyio
async def test_the_item_log_holds_the_history(shipped, fake, tmp_path):
    q = ready(item("facts-dev-001", turns=TURNS, prompt="And Kilimanjaro?"))
    too_long = ready(item("facts-dev-002", prompt="9" * 40000))
    k = Knowledge.open(shipped)
    fake.chunks = [content("5,895 m.")]
    shipped.reasoning_policy.keep_conversation = True
    await run_eval(Agent(shipped, fake.client(shipped.model_backend), k), [q, too_long], tmp_path / "on",
                   settings=shipped.evals)
    on = {log["id"]: log for log in read_logs(tmp_path / "on")}
    assert on["facts-dev-001"]["history"] == {"given": 2, "kept": 2} and on["facts-dev-002"]["history"] is None
    assert "too long" in on["facts-dev-002"]["answer"]
    shipped.reasoning_policy.keep_conversation = False
    await run_eval(Agent(shipped, fake.client(shipped.model_backend), k), [q], tmp_path / "off", settings=shipped.evals)
    assert read_logs(tmp_path / "off")[0]["history"] is None
    await run_eval(Bare(shipped, fake.client(shipped.model_backend)), [q], tmp_path / "bare", "bare")
    assert read_logs(tmp_path / "bare")[0]["history"] is None


# --- switched off: the requests of the branch before this change -------------------------------------


def parent_trim(head, history, budget, tools):
    """Agent._fit_history as it was before this change (agent-loop "Context budget")."""
    history = list(history)
    while len(history) > 1 and estimate_tokens([*head, *history], CPT, tools) > budget // 2:
        history.pop(0)
        while len(history) > 1 and history[0]["role"] != "user":
            history.pop(0)
    return history


@pytest.mark.anyio
async def test_switched_off_the_requests_are_the_ones_before(cfg, fake, k, monkeypatch):
    cfg.reasoning_policy.keep_conversation = False
    limit_output(cfg)
    cfg.llama_server.ctx_size = 1000 + 14000
    big = "1234567890 " * 3000
    monkeypatch.setattr(k, "run", lambda name, args, sources, kk=None: (big, ["[S1] X"], ["S1"]))
    history = [*turns(16), Q]
    a = agent(cfg, fake, k)
    items, (first, second) = await answer(a, fake, history, [[*lookup_round(), usage(100)],
                                                             [content("answer"), usage(50)]])
    system = first["messages"][0]
    kept = parent_trim([system], history, 14000, k.tools)
    assert first["messages"] == [system, *kept] and 1 < len(kept) < len(history)  # the same trimmed history
    assert set(first) == {"model", "messages", "stream", "temperature", "max_tokens", "top_p", "top_k", "min_p",
                          "presence_penalty", "tools", "thinking_budget_tokens"}  # no usage field
    assert set(second) == set(first) | {"tool_choice"} and a.heads == {}
    empty = [*second["messages"][:-1], {**second["messages"][-1], "content": ""}]
    room = int((14000 - estimate_tokens(empty, CPT, k.tools)) * CPT)
    assert second["messages"][-1]["content"] == big[: room - len(CUT_NOTE)] + CUT_NOTE  # the same cut
    assert not any("history" in i for i in items) and "> history" not in trace(items)
