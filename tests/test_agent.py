"""The tool loop through the chat endpoint, with the fake upstream and the fixture store (agent-loop spec)."""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from conftest import CONNECT_ERROR, content, finish, reasoning, tool_call
from haisenberg.agent import CUT_NOTE, DRAFT_MARK, NO_ANSWER, Agent, _items_named, _Markup, thinking_budget
from haisenberg.evidence import listed_items
from haisenberg.llm import estimate_tokens
from haisenberg.l1.store import L1Store
from haisenberg.server import create_app
from haisenberg.tools import Knowledge
from test_server import chat, events

CAFFEINE = '{"query": "caffeine"}'


@pytest.fixture
def knowledge(cfg, built_store):
    cfg.reasoning_policy.enable_multi_hop_verification = False  # the loop alone; tests/test_verifier.py adds it
    return Knowledge(L1Store(built_store), cfg)


@pytest.fixture
def client(cfg, fake, knowledge):
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        yield c


@pytest.fixture
def annotated(cfg, fake, knowledge):
    """A client whose answers keep the [S#] ids and the source list (verifier.answer_style: annotated)."""
    cfg.verifier.answer_style = "annotated"
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        yield c


def deltas(r):
    return [e["choices"][0]["delta"] for e in events(r.text) if e != "[DONE]"]


def reasoning_text(r):
    return "".join(d.get("reasoning_content", "") for d in deltas(r))


def answer(r):
    return "".join(d.get("content", "") for d in deltas(r))


def lookup_round(arguments=CAFFEINE, name="lookup_compound", call_id="c1"):
    return [reasoning("need data"), tool_call(name, arguments, call_id=call_id), finish("tool_calls")]


def test_one_lookup_then_the_answer(client, fake, cfg):
    fake.scripts = [lookup_round(), [content("Caffeine is 194.19 g/mol [S1]."), finish("stop")]]
    r = chat(client, [{"role": "user", "content": "molar mass of caffeine?"}])
    assert len(fake.requests) == 2
    first, second = fake.bodies
    assert first["tools"] == second["tools"] and "tool_choice" not in first and "tool_choice" not in second
    call, result = second["messages"][-2:]
    assert call == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "lookup_compound", "arguments": CAFFEINE}}]}
    assert result["role"] == "tool" and result["tool_call_id"] == "c1"
    assert result["content"].startswith("[S1] Caffeine (CID 2519) (compound; chemistry)\nCID 2519")
    assert answer(r) == "Caffeine is 194.19 g/mol."  # plain: no ids, no source list
    assert "[S1] Caffeine" in reasoning_text(r)  # the lookup stays in the reasoning block
    assert events(r.text)[-2]["choices"][0]["finish_reason"] == "stop"


def test_depth_exhausted(client, fake, cfg):
    cfg.reasoning_policy.max_search_depth = 2
    cfg.reasoning_policy.max_calc_rounds = 0  # no calculator rounds on top
    cfg.reasoning_policy.empty_answer_retry = False  # the third reply has no content (tests below)
    fake.scripts = [lookup_round(call_id="c1"), lookup_round(call_id="c2"), lookup_round(call_id="c3")]
    fake.chunks = [content("never asked")]
    chat(client)
    assert len(fake.requests) == 3
    assert [b.get("tool_choice") for b in fake.bodies] == [None, None, "none"]
    assert all(b["tools"] for b in fake.bodies)


def test_fragmented_tool_call(client, fake):
    fake.scripts = [
        [tool_call("lookup_compound", '{"que', call_id="x1"), tool_call(arguments='ry": "caf'),
         tool_call(arguments='feine"}'), finish("tool_calls")],
        [content("ok [S1]")],
    ]
    chat(client)
    call, result = fake.bodies[1]["messages"][-2:]
    assert call["tool_calls"][0]["function"] == {"name": "lookup_compound", "arguments": CAFFEINE}
    assert "Caffeine" in result["content"]


def test_parallel_calls_in_one_round(client, fake):
    fake.scripts = [
        [tool_call("lookup_compound", CAFFEINE, index=0, call_id="a"),
         tool_call("lookup_constant", '{"query": "Planck constant"}', index=1, call_id="b"), finish("tool_calls")],
        [content("done")],
    ]
    chat(client)
    msgs = fake.bodies[1]["messages"]
    assert [m["role"] for m in msgs[-3:]] == ["assistant", "tool", "tool"]
    assert [m["tool_call_id"] for m in msgs[-2:]] == ["a", "b"]
    assert msgs[-1]["content"].startswith("[S2] Planck constant")


def test_tool_prompt_added_when_tools_offered(client, fake, cfg):
    chat(client)
    policy = cfg.reasoning_policy
    assert fake.last_body["messages"][0] == {
        "role": "system",
        "content": policy.system_prompt.rstrip() + "\n\n" + policy.tool_prompt.rstrip() + "\n" + policy.compute_prompt,
    }


def test_tool_call_visible_before_the_answer(client, fake):
    fake.scripts = [lookup_round('{"query": "ethanol"}', name="search_knowledge"), [content("Ethanol [S1].")]]
    r = chat(client)
    text = reasoning_text(r)
    assert 'search_knowledge(query="ethanol")' in text and "- [S1] Ethanol" in text
    assert text.index("need data") < text.index("search_knowledge") < text.index(DRAFT_MARK)
    kinds = [next(iter(d)) for d in deltas(r) if d]
    assert kinds.index("content") > max(i for i, k in enumerate(kinds) if k == "reasoning_content")


def test_cited_sources_listed_when_annotated(annotated, fake):
    fake.scripts = [lookup_round(), [content("Caffeine is 194.19 g/mol [S1]."), finish("stop")]]
    text = answer(chat(annotated))
    assert text.startswith("Caffeine is 194.19 g/mol [S1].\n\nSources:\n- [S1] Caffeine (CID 2519): ")
    assert text.endswith("https://pubchem.ncbi.nlm.nih.gov/compound/2519")


def test_invented_id_not_listed(annotated, fake):
    fake.scripts = [lookup_round(), [content("Caffeine [S1], but also [S7].")]]
    text = answer(chat(annotated))
    assert "- [S1] Caffeine" in text and "- [S7]" not in text


def test_plain_answer_drops_every_id(client, fake):
    fake.scripts = [lookup_round(), [content("Caffeine [S1], but also [S7] and [S1, S2].\n[S1]\nDone.")]]
    assert answer(chat(client)) == "Caffeine, but also and.\n\nDone."


def test_uncited_draft_has_no_source_list(annotated, fake):
    fake.scripts = [lookup_round(), [content("No sources used.")]]
    assert answer(chat(annotated)) == "No sources used."


def test_depth_zero(cfg, fake, built_store):
    cfg.reasoning_policy.max_search_depth = 0
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), Knowledge(L1Store(built_store), cfg))) as c:
        chat(c)
    assert len(fake.requests) == 1
    assert "tools" not in fake.last_body
    assert fake.last_body["messages"][0]["content"] == cfg.reasoning_policy.system_prompt


def test_backend_dies_in_round_two(client, fake, caplog):
    fake.scripts = [lookup_round(), CONNECT_ERROR]
    with caplog.at_level(logging.ERROR):
        r = chat(client)
    assert r.status_code == 200 and r.text.endswith("data: [DONE]\n\n")
    assert "could not be completed" in answer(r) and "unreachable" in answer(r)
    assert "unreachable" in caplog.text


# --- context budget ----------------------------------------------------------------------------------


def within_context(cfg, body) -> bool:
    prompt = estimate_tokens(body["messages"], cfg.model_backend.chars_per_token, body.get("tools"))
    return prompt + body.get("max_tokens", cfg.model_backend.max_tokens) <= cfg.context_tokens


def limit_output(cfg, tokens=1000):
    """Let every model call write at most `tokens`: thinking budget + answer room, and max_tokens for the rest."""
    tb = cfg.reasoning_policy.thinking_budget
    cfg.model_backend.max_tokens = tokens
    tb.min_tokens = tb.max_tokens = tokens // 2
    tb.answer_tokens = tokens - tokens // 2


def base_tokens(cfg, knowledge) -> int:
    system = f"{cfg.reasoning_policy.system_prompt.rstrip()}\n\n{cfg.reasoning_policy.tool_prompt}"
    return estimate_tokens([{"role": "system", "content": system}], cfg.model_backend.chars_per_token, knowledge.tools)


def test_long_history_trimmed(cfg, fake, knowledge):
    limit_output(cfg)
    cfg.llama_server.ctx_size = 1000 + 2 * base_tokens(cfg, knowledge) + 3000
    turns = [{"role": r, "content": f"{r} turn {i} " + "x" * 600} for i in range(10) for r in ("user", "assistant")]
    fake.scripts = [[content("ok")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        chat(c, [*turns, {"role": "user", "content": "the question"}])
    sent = fake.bodies[0]["messages"]
    assert 2 < len(sent) < len(turns) + 2 and sent[1]["role"] == "user"
    assert sent[-1] == {"role": "user", "content": "the question"} and sent[-2]["content"].startswith("assistant turn 9")
    assert within_context(cfg, fake.bodies[0])


def test_worst_case_tool_rounds_stay_within_context(cfg, fake, knowledge, monkeypatch):
    limit_output(cfg)
    cfg.llama_server.ctx_size = 1000 + 2 * base_tokens(cfg, knowledge) + 100
    big = "x" * 4 * base_tokens(cfg, knowledge)  # one result is larger than all the room left
    monkeypatch.setattr(knowledge, "run", lambda name, args, sources, k=None: (big, ["[S1] X"], ["S1"]))
    two_calls = [tool_call("lookup_compound", CAFFEINE, index=0, call_id="c1"),
                 tool_call("lookup_compound", CAFFEINE, index=1, call_id="c2"), finish("tool_calls")]
    fake.scripts = [two_calls, [content("answer")]]  # (a real backend honours tool_choice: "none")
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r) == "answer" and len(fake.requests) == 2  # the first round filled the context
    assert all(within_context(cfg, b) for b in fake.bodies)
    tool_results = [m["content"] for m in fake.bodies[1]["messages"] if m["role"] == "tool"]
    assert all(t.endswith(CUT_NOTE) for t in tool_results) and len(tool_results) == 2
    assert fake.bodies[1]["tool_choice"] == "none" and "shortened to fit" in reasoning_text(r)


def test_question_too_long(cfg, fake, knowledge):
    limit_output(cfg)
    cfg.llama_server.ctx_size = 1000 + base_tokens(cfg, knowledge) + 100
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c, [{"role": "user", "content": "x" * 5000}])
    assert "too long for the model's context" in answer(r) and not fake.requests
    assert r.text.endswith("data: [DONE]\n\n")


def test_client_tools_ignored(client, fake, knowledge):
    chat(client, tools=[{"type": "function", "function": {"name": "evil"}}], tool_choice="required")
    assert fake.last_body["tools"] == knowledge.tools and "tool_choice" not in fake.last_body


@pytest.mark.anyio
async def test_stop_closes_upstream_and_makes_no_more_calls(cfg, fake, knowledge):
    fake.scripts = [lookup_round()]
    agent = Agent(cfg, fake.client(cfg.model_backend), knowledge)
    run = agent.run([{"role": "user", "content": "hi"}])
    assert await anext(run) == {"reasoning_content": "need data"}
    await run.aclose()
    assert fake.streams[0].closed and len(fake.requests) == 1


@pytest.mark.anyio
async def test_draft_for_in_process_callers_only(cfg, fake, knowledge):
    fake.scripts = [[content("Caffeine [S1].")], [content("Caffeine [S1].")], [content("Caffeine [S1].")]]
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run([{"role": "user", "content": "hi"}])]
    assert {"draft": "Caffeine [S1]."} in items and next(i for i in items if "content" in i) == {"content": "Caffeine."}
    assert items.index({"draft": "Caffeine [S1]."}) < next(n for n, i in enumerate(items) if "content" in i)
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        assert all("draft" not in d for d in deltas(chat(c)))
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert set(r.json()["choices"][0]["message"]) == {"role", "content", "reasoning_content"}
        fake.status = 400  # an upstream 4xx still reaches the non-streaming client before any item
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 400


# --- answer robustness: calculator rounds, tool calls written as text, empty answers -----------------

XML_CALL = "<tool_call>\n<function=calculate>\n<parameter=expressions>\n0.48 * 1000\n</parameter>\n</function>\n</tool_call>"
LOOKUP_CALL = "<tool_call>\n<function=lookup_compound>\n<parameter=query>\ncaffeine\n</parameter>\n</function>\n</tool_call>"


def calc_round(expression="2 * 3", call_id="k1"):
    return [tool_call("calculate", json.dumps({"expressions": [expression]}), call_id=call_id), finish("tool_calls")]


def offered(body):
    return [t["function"]["name"] for t in body["tools"]]


def test_calculator_rounds_use_no_lookup_rounds(client, fake, cfg):
    cfg.reasoning_policy.max_search_depth, cfg.reasoning_policy.max_calc_rounds = 2, 1
    fake.scripts = [calc_round(), lookup_round(call_id="c1"), lookup_round(call_id="c2"), [content("done")]]
    assert answer(chat(client)) == "done"
    assert [b.get("tool_choice") for b in fake.bodies] == [None, None, None, "none"]
    assert sum(m["role"] == "tool" for m in fake.bodies[-1]["messages"]) == 3  # both lookups ran after the calculation


def test_cut_off_tool_arguments_do_not_break_the_next_call(client, fake):
    """A call cut off at the token limit (recorded: c03-s3-08, c03-s3-01) has arguments that are not JSON; llama-server
    rejects any later request that carries them ("Failed to parse tool call arguments as JSON"), so the history
    keeps the call with empty arguments and the tool's error, and the answer goes on."""
    cut = '{"expressions": ["0.1000 * 0.01640 / 0.02000 * 10 /'
    fake.scripts = [[tool_call("calculate", cut, call_id="k1"), finish("length")], [content("done")]]
    assert answer(chat(client)) == "done"
    call, result = fake.bodies[1]["messages"][-2:]
    assert json.loads(call["tool_calls"][0]["function"]["arguments"]) == {}
    assert result["role"] == "tool" and "not valid JSON" in result["content"]


def test_lookups_used_up_leave_the_calculator(client, fake, cfg):
    cfg.reasoning_policy.max_search_depth, cfg.reasoning_policy.max_calc_rounds = 1, 2
    fake.scripts = [lookup_round(), calc_round(call_id="k1"), calc_round(call_id="k2"), [content("done")]]
    assert answer(chat(client)) == "done"
    assert "lookup_compound" in offered(fake.bodies[0])
    assert [offered(b) for b in fake.bodies[1:]] == [["calculate", "compute"]] * 3  # the same up to the last call
    assert [b.get("tool_choice") for b in fake.bodies] == [None, None, None, "none"]


def test_tool_call_written_as_text_after_the_last_round(client, fake, cfg):
    policy = cfg.reasoning_policy
    policy.max_search_depth, policy.max_calc_rounds = 1, 0
    fake.scripts = [lookup_round(), [content(LOOKUP_CALL)], [content("The mass is 480 g.")]]
    r = chat(client)
    assert answer(r) == "The mass is 480 g." and len(fake.requests) == 3
    retry = fake.bodies[2]
    assert retry["messages"] == [*fake.bodies[1]["messages"], {"role": "user", "content": policy.answer_retry_prompt}]
    assert retry["tool_choice"] == "none" and retry["chat_template_kwargs"] == {"enable_thinking": False}
    assert "tool call written as text: removed, final answer asked again" in reasoning_text(r)
    assert "answer kept" not in reasoning_text(r)  # the retry is complete: used as it is


CALC_MSG = {"role": "assistant", "content": None, "tool_calls": [{
    "id": "call_0", "type": "function", "function": {"name": "calculate", "arguments": '{"expressions": "0.48 * 1000"}'}}]}
CALC_RESULT = {"role": "tool", "tool_call_id": "call_0", "content": "0.48 * 1000 = 480"}


def test_calculation_written_after_the_last_round_is_run(client, fake, cfg):
    policy = cfg.reasoning_policy
    policy.max_search_depth, policy.max_calc_rounds = 1, 0
    fake.scripts = [lookup_round(), [content(XML_CALL)], [content("The mass is 480 g.")]]
    r = chat(client)
    assert answer(r) == "The mass is 480 g." and len(fake.requests) == 3  # no extra call: the retry has the result
    retry = fake.bodies[2]
    ask = {"role": "user", "content": policy.answer_retry_prompt}
    assert retry["messages"] == [*fake.bodies[1]["messages"], CALC_MSG, CALC_RESULT, ask]
    assert retry["tool_choice"] == "none" and retry["chat_template_kwargs"] == {"enable_thinking": False}
    assert "tool call written as text: calculation run, final answer asked again" in reasoning_text(r)


QUESTION = [{"role": "user", "content": "Give A1: the mass in g and A2: the energy in J."}]


def test_calculation_written_in_the_retry_is_run_and_asked_once_more(client, fake, cfg):
    policy = cfg.reasoning_policy
    policy.max_search_depth, policy.max_calc_rounds = 1, 0
    fake.scripts = [lookup_round(), [reasoning("all in the thinking")],
                    [content("A1: 480 g\nLet me verify the energy:\n" + XML_CALL)], [content("A1: 480 g\nA2: 12 J")]]
    r = chat(client, QUESTION)
    assert answer(r) == "A1: 480 g\nA2: 12 J" and len(fake.requests) == 4
    last = fake.bodies[3]
    ask = {"role": "user", "content": policy.answer_retry_prompt}
    assert last["messages"] == [*fake.bodies[2]["messages"], {**CALC_MSG, "content": "A1: 480 g\nLet me verify the energy:"},
                                CALC_RESULT, ask]
    assert last["tool_choice"] == "none" and last["chat_template_kwargs"] == {"enable_thinking": False}
    assert "tool call written as text in the retry: calculation run, final answer asked once more" in reasoning_text(r)
    assert "answer kept" not in reasoning_text(r)


def test_one_more_call_at_most_and_the_most_complete_answer_kept(client, fake, cfg):
    policy = cfg.reasoning_policy
    policy.max_search_depth, policy.max_calc_rounds = 1, 0
    fake.scripts = [lookup_round(), [content("C1 holds: 480 g.\nLet me check:\n" + XML_CALL)],
                    [content("C1 holds: 480 g. C2 holds too: 12 J.\nLet me verify the energy:\n" + XML_CALL)],
                    [content("Let me recompute everything once more, step by step, with every unit written out, "
                             "to be sure.\n" + XML_CALL)]]
    fake.chunks = [content("never asked")]
    r = chat(client, [{"role": "user", "content": "Check each:\nC1. The mass is 480 g.\nC2. The energy is 12 J."}])
    assert len(fake.requests) == 4  # the lookup, the draft, the retry and one more call
    assert answer(r) == "C1 holds: 480 g. C2 holds too: 12 J.\nLet me verify the energy:"  # both items, not the longest
    text = reasoning_text(r)
    assert text.count("calculation run") == 2 and "tool call written as text in the retry: removed\n" in text
    assert "answer kept: the retry (2 of 2 listed items, ends at a removed tool call, " in text


def test_lookup_written_in_the_retry_removed_and_the_best_answer_kept(client, fake, cfg):
    cfg.reasoning_policy.max_search_depth, cfg.reasoning_policy.max_calc_rounds = 1, 0
    fake.scripts = [lookup_round(), [content("Q1 is 194.19 g/mol; for Q2, C8H10N4O2.\n" + LOOKUP_CALL)],
                    [content("I should look the formula up again to be sure of every atom.\n" + LOOKUP_CALL)]]
    r = chat(client, [{"role": "user", "content": "About caffeine:\nQ1. its molar mass\nQ2. its formula"}])
    assert answer(r) == "Q1 is 194.19 g/mol; for Q2, C8H10N4O2." and len(fake.requests) == 3
    assert "tool call written as text in the retry: removed\n" in reasoning_text(r)
    assert "answer kept: the draft (2 of 2 listed items, ends at a removed tool call, " in reasoning_text(r)


@pytest.mark.parametrize("text, named", [
    ("C1 holds; С2 (Cyrillic С) too, C10 is not listed.", 2),  # look-alike letters, whole words
    ("**C3:** fine. C1x, xC2", 1),
    ("Nothing named.", 0),
])
def test_items_named(text, named):
    assert _items_named(text, listed_items("C1. a\nC2. b\nC3. c", 3)) == named


def test_complete_answer_kept_over_a_longer_fragment(client, fake):
    unknown = "<function=browse>\n<parameter=url>\nx\n</parameter>\n</function>"
    fake.scripts = [[content(unknown + "\nCaffeine is 194.19 g/mol.")],
                    [content("I should look this up once more before I answer, to be precise.\n" + LOOKUP_CALL)]]
    r = chat(client)
    assert answer(r) == "Caffeine is 194.19 g/mol." and len(fake.requests) == 2
    assert "answer kept: the draft (complete, 25 characters)" in reasoning_text(r)  # no listed items: as before


def test_a_retry_cut_at_its_token_limit_never_replaces_an_earlier_answer(client, fake):
    """A retry that ended at its max_tokens (finish_reason length) is part of an answer: a reply that ended and names
    as many listed items (here none) is kept over it, however much more the retry wrote."""
    unknown = "<function=browse>\n<parameter=url>\nx\n</parameter>\n</function>"
    fake.scripts = [[content(unknown + "\nCaffeine is 194.19 g/mol.")],
                    [content("Caffeine is 194.19 g/mol, and its formula is C8H10N4"), finish("length")]]
    r = chat(client)
    assert answer(r) == "Caffeine is 194.19 g/mol." and len(fake.requests) == 2
    assert "answer kept: the draft (complete, 25 characters)" in reasoning_text(r)


def test_a_retry_cut_at_its_token_limit_is_kept_when_nothing_else_was_written(client, fake):
    fake.scripts = [[reasoning("the whole answer, A1: 42"), finish("stop")], [content("A1: 4"), finish("length")]]
    r = chat(client)
    assert answer(r) == "A1: 4" and len(fake.requests) == 2  # as a draft cut at its limit is the answer
    assert "answer kept: the retry (reply cut at its token limit, 5 characters)" in reasoning_text(r)


def test_a_cut_retry_that_names_more_listed_items_is_kept(client, fake, cfg):
    """The listed items named come first: a draft that ends at a removed call and names Q1 gives way to a retry cut at
    its token limit that names Q1 and Q2."""
    cfg.reasoning_policy.max_search_depth, cfg.reasoning_policy.max_calc_rounds = 1, 0
    retry = "Q1 is 194.19 g/mol. Q2 is C8H10N4O2, and caffeine melts at 2"
    fake.scripts = [lookup_round(), [content("Q1 is 194.19 g/mol.\n" + LOOKUP_CALL)],
                    [content(retry), finish("length")]]
    r = chat(client, [{"role": "user", "content": "About caffeine:\nQ1. its molar mass\nQ2. its formula"}])
    assert answer(r) == retry and len(fake.requests) == 3
    assert ("answer kept: the retry (2 of 2 listed items, reply cut at its token limit, "
            f"{len(retry)} characters)") in reasoning_text(r)


def test_tool_call_written_as_text_is_run_when_rounds_are_left(client, fake):
    fake.scripts = [[content("I compute it.\n" + XML_CALL)], [content("It is 480.")]]
    r = chat(client)
    assert answer(r) == "It is 480." and len(fake.requests) == 2
    call, result = fake.bodies[1]["messages"][-2:]
    assert call == {"role": "assistant", "content": "I compute it.", "tool_calls": [{
        "id": "call_0", "type": "function", "function": {"name": "calculate", "arguments": '{"expressions": "0.48 * 1000"}'}}]}
    assert result["tool_call_id"] == "call_0" and result["content"].startswith("0.48 * 1000 = 480")
    assert "tool call written as text: run" in reasoning_text(r)


def test_json_tool_call_written_as_text(client, fake):
    fake.scripts = [[content('<tool_call>\n{"name": "lookup_compound", "arguments": {"query": "caffeine"}}\n</tool_call>')],
                    [content("Caffeine [S1].")]]
    assert answer(chat(client)) == "Caffeine."
    assert fake.bodies[1]["messages"][-1]["content"].startswith("[S1] Caffeine")


def test_unknown_tool_written_as_text_removed_and_no_answer_dropped(client, fake):
    unknown = "<function=browse>\n<parameter=url>\nx\n</parameter>\n</function>"
    fake.scripts = [[content("Caffeine is 194.19 g/mol.\n" + unknown)], [content(LOOKUP_CALL)]]
    r = chat(client)
    assert answer(r) == "Caffeine is 194.19 g/mol." and len(fake.requests) == 2  # the retry wrote only a call
    assert "removed, final answer asked again" in reasoning_text(r) and "no answer on the retry" in reasoning_text(r)


def test_empty_answer_asked_again_once(client, fake, cfg):
    fake.scripts = [[reasoning("the whole answer, A1: 42"), finish("stop")], [content("A1: 42")]]
    r = chat(client)
    assert answer(r) == "A1: 42" and len(fake.requests) == 2
    retry = fake.bodies[1]
    assert retry["messages"][-1] == {"role": "user", "content": cfg.reasoning_policy.answer_retry_prompt}
    assert retry["tool_choice"] == "none" and retry["chat_template_kwargs"] == {"enable_thinking": False}
    assert "empty answer: final answer asked again" in reasoning_text(r)


def test_no_answer_said_plainly(cfg, fake, built_store):
    cfg.reasoning_policy.max_search_depth = 0
    fake.scripts = [[reasoning("a"), finish("stop")], [reasoning("b"), finish("stop")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), Knowledge(L1Store(built_store), cfg))) as c:
        r = chat(c)
    assert answer(r) == NO_ANSWER and len(fake.requests) == 2 and r.text.endswith("data: [DONE]\n\n")
    assert "tools" not in fake.bodies[1] and "tool_choice" not in fake.bodies[1]


def test_safety_nets_switched_off(cfg, fake, knowledge):
    cfg.reasoning_policy.text_tool_calls = cfg.reasoning_policy.empty_answer_retry = False
    fake.scripts = [[content(XML_CALL)], [reasoning("only thinking")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        assert "<function=calculate>" in answer(chat(c)) and len(fake.requests) == 1
        assert answer(chat(c)) == NO_ANSWER and len(fake.requests) == 2


def test_written_calculations_switched_off(client, fake, cfg):
    policy = cfg.reasoning_policy
    policy.max_search_depth, policy.max_calc_rounds, policy.run_written_calculations = 1, 0, False
    fake.scripts = [lookup_round(), [content(XML_CALL)], [content("It is 480 g.\n" + XML_CALL)]]
    fake.chunks = [content("never asked")]
    r = chat(client)
    assert answer(r) == "It is 480 g." and len(fake.requests) == 3
    assert fake.bodies[2]["messages"] == [*fake.bodies[1]["messages"], {"role": "user", "content": policy.answer_retry_prompt}]
    text = reasoning_text(r)
    assert "tool call written as text: removed, final answer asked again" in text and "calculation run" not in text
    assert "tool call written as text in the retry: removed\n" in text


def test_markup_read_also_when_cut_off(cfg):
    markup = _Markup(cfg.reasoning_policy.tool_call_markup)
    calls, rest = markup.split("Plan.\n<tool_call>\n<function=calculate>\n<parameter=expressions>\n2 * 3")
    assert rest == "Plan." and [c["function"] for c in calls] == [{"name": "calculate", "arguments": '{"expressions": "2 * 3"}'}]
    calls, rest = markup.split("<function=search_knowledge><parameter=query>a b</parameter>"
                               "<parameter=domain>physics</parameter></function>\n</tool_call> x")
    assert rest == "x" and json.loads(calls[0]["function"]["arguments"]) == {"query": "a b", "domain": "physics"}
    assert [c["function"]["name"] for c in markup.split("<tool_call>not json</tool_call>")[0]] == [""]
    assert markup.split("no markup") == ([], "no markup")
    assert markup.cut("Plan.\n" + XML_CALL + "\n ") and markup.cut("Plan.\n<function=calculate><parameter=expressions>2")
    assert not markup.cut(XML_CALL + "\nIt is 480.") and not markup.cut("no markup")


# --- thinking budget ---------------------------------------------------------------------------------

FIELD = "thinking_budget_tokens"
LONG_TASK = "A calorimetry lab report lists six runs. Check each run and give one answer line per run.\n" + "\n".join(
    f"{i}. A {i * 2.5} g sample of metal at {95 + i} °C is dropped into {50 + 10 * i} g of water at {20 + i} °C; the "
    f"final temperature is {24.5 + i} °C and the balance reads to ±{i / 100} g. Compute the heat taken up by the "
    f"water, the specific heat of the metal and its relative uncertainty. Answer line A{i}: <value> J/(g·K)."
    for i in range(1, 7))


def test_thinking_budget_follows_the_question(cfg):
    tb = cfg.reasoning_policy.thinking_budget
    assert thinking_budget("What is the molar mass of water?", tb) == tb.min_tokens == 1024
    two_parts = "Water (18.02 g/mol) and ethanol (46.07 g/mol) are mixed 1:1 by mass. Find (a) the mole fraction and (b) the molality."
    assert tb.min_tokens < thinking_budget(two_parts, tb) < (tb.min_tokens + tb.max_tokens) / 2
    assert 0.9 * tb.max_tokens <= thinking_budget(LONG_TASK, tb) <= tb.max_tokens == 4096


def test_thinking_budget_on_every_reasoner_round(client, fake):
    fake.scripts = [lookup_round(), [content("Caffeine is 194.19 g/mol [S1].")]]
    r = chat(client, [{"role": "user", "content": LONG_TASK}])
    sent = [(b.get(FIELD), b["max_tokens"]) for b in fake.bodies]
    budget = sent[0][0]
    assert sent == [(budget, budget + 3072)] * 2 and budget >= 0.9 * 4096  # every round: the budget + the answer room
    steps = reasoning_text(r)
    assert steps.count("> thinking budget:") == 1 and f"\n\n> thinking budget: {budget} tokens\n" in steps


def test_short_question_keeps_the_old_request_size(client, fake, cfg):
    chat(client, [{"role": "user", "content": "What is the molar mass of water?"}])
    assert (fake.last_body[FIELD], fake.last_body["max_tokens"]) == (1024, 4096) == (1024, cfg.model_backend.max_tokens)


def test_no_thinking_budget_on_the_retry(client, fake):
    fake.scripts = [[reasoning("the whole answer, A1: 42"), finish("stop")], [content("A1: 42")]]
    chat(client, [{"role": "user", "content": LONG_TASK}])
    first, retry = fake.bodies
    assert first[FIELD] > 1024 and FIELD not in retry  # the retry does not think
    assert retry["max_tokens"] == 4096  # model_backend.max_tokens, not the answer's


def test_cut_logic_uses_the_answers_max_tokens(cfg, fake, knowledge, monkeypatch):
    cfg.model_backend.max_tokens = 1000  # calls without a budget
    tb = cfg.reasoning_policy.thinking_budget
    tb.min_tokens = tb.max_tokens = 1500
    tb.answer_tokens = 500  # this answer's calls: 2000
    cfg.llama_server.ctx_size = 2000 + 2 * base_tokens(cfg, knowledge) + 100
    big = "x" * 4 * base_tokens(cfg, knowledge)
    monkeypatch.setattr(knowledge, "run", lambda name, args, sources, k=None: (big, ["[S1] X"], ["S1"]))
    fake.scripts = [lookup_round(), [content("answer")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    first, second = (b["max_tokens"] for b in fake.bodies)
    assert answer(r) == "answer" and first == 2000 and second > 1900  # cut for 2000, not for 1000 (then second ~1000)
    assert all(within_context(cfg, b) for b in fake.bodies) and "shortened to fit" in reasoning_text(r)


def test_fixed_budget_a_arm(cfg, client, fake):
    """min = max = 1024 on the B arm's server: every question gets today's 1024 thinking and 4096 max_tokens."""
    cfg.reasoning_policy.thinking_budget.max_tokens = 1024
    chat(client, [{"role": "user", "content": LONG_TASK}])
    assert (fake.last_body[FIELD], fake.last_body["max_tokens"]) == (1024, 4096)


def test_long_question_thinks_less_rather_than_refused(cfg, fake, knowledge):
    question = {"role": "user", "content": LONG_TASK}  # its own budget: over 3900 + 3072
    text = f"{cfg.reasoning_policy.system_prompt.rstrip()}\n\n{cfg.reasoning_policy.tool_prompt}"
    if knowledge.computer:  # the compute tool's prompt is part of the system message too (#55)
        text = f"{text.rstrip()}\n{cfg.reasoning_policy.compute_prompt}"
    system = {"role": "system", "content": text}
    need = estimate_tokens([system, question], cfg.model_backend.chars_per_token, knowledge.tools)

    def ask(ctx_size):
        cfg.llama_server.ctx_size = ctx_size
        fake.requests.clear()
        with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
            return chat(c, [question])

    for spare, sent in ((500, 1524), (0, 1024)):  # today's max_tokens (4096) fits with `spare` tokens to spare
        r = ask(need + 4096 + spare)
        assert (fake.last_body[FIELD], fake.last_body["max_tokens"]) == (sent, sent + 3072)  # floored at min_tokens
        assert f"> thinking budget: {sent} tokens (shrunk to fit the prompt)\n" in reasoning_text(r)
        assert within_context(cfg, fake.last_body)
    r = ask(need + 4095)  # even min_tokens does not fit: refused, as today
    assert "too long for the model's context" in answer(r) and not fake.requests


def test_thinking_budget_off_sends_the_old_requests(cfg, fake, knowledge):
    question = [{"role": "user", "content": LONG_TASK}]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        fake.scripts = [lookup_round(), [content("Caffeine is 194.19 g/mol [S1].")]]
        chat(c, question)
        with_budget = fake.bodies
        cfg.reasoning_policy.thinking_budget.field = ""
        fake.requests.clear()
        fake.scripts = [lookup_round(), [content("Caffeine is 194.19 g/mol [S1].")]]
        r = chat(c, question)
    assert all(FIELD in b for b in with_budget) and not any(FIELD in b for b in fake.bodies)
    old = [{**{k: v for k, v in b.items() if k != FIELD}, "max_tokens": cfg.model_backend.max_tokens} for b in with_budget]
    assert fake.bodies == old  # nothing else differs
    assert "thinking budget" not in reasoning_text(r)


# --- the compute tool ----------------------------------------------------------------------------------------

def compute_round(*operations, call_id="m1"):
    return [tool_call("compute", json.dumps({"operations": list(operations)}), call_id=call_id), finish("tool_calls")]


def test_compute_result_reaches_the_model_and_the_trace(client, fake):
    fake.scripts = [compute_round("weekday(2026-10-29)", "add_days(2026-10-29, 3)"), [content("Thursday.")]]
    r = chat(client)
    assert answer(r) == "Thursday." and "compute" in offered(fake.bodies[0])
    call, result = fake.bodies[1]["messages"][-2:]
    assert call["tool_calls"][0]["function"]["name"] == "compute"
    assert result == {"role": "tool", "tool_call_id": "m1",
                      "content": "weekday(2026-10-29) = Thursday\nadd_days(2026-10-29, 3) = 2026-11-01 (Sunday)"}
    text = reasoning_text(r)
    assert '> compute(operations=["weekday(2026-10-29)", "add_days(2026-10-29, 3)"])' in text
    assert "- weekday(2026-10-29) = Thursday\n- add_days(2026-10-29, 3) = 2026-11-01 (Sunday)\n" in text


def test_compute_rounds_are_calculator_rounds(client, fake, cfg):
    cfg.reasoning_policy.max_search_depth, cfg.reasoning_policy.max_calc_rounds = 1, 1
    both = [tool_call("compute", json.dumps({"operations": ["count(a)"]}), call_id="m1"),
            tool_call("calculate", json.dumps({"expressions": ["2 * 3"]}), index=1, call_id="k1"), finish("tool_calls")]
    fake.scripts = [both, lookup_round(), [content("done")]]
    assert answer(chat(client)) == "done"
    assert [b.get("tool_choice") for b in fake.bodies] == [None, None, "none"]  # the lookup still had its round
    assert sum(m["role"] == "tool" for m in fake.bodies[-1]["messages"]) == 3


def test_compute_switched_off_in_the_loop(cfg, fake, built_store):
    cfg.reasoning_policy.enable_multi_hop_verification = False
    cfg.reasoning_policy.compute_tool = False
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), Knowledge(L1Store(built_store), cfg))) as c:
        chat(c)
    policy = cfg.reasoning_policy
    assert "compute" not in offered(fake.last_body)
    system = fake.last_body["messages"][0]["content"]
    assert system == policy.system_prompt.rstrip() + "\n\n" + policy.tool_prompt
    assert policy.compute_prompt.strip() not in system
