"""Checks by need (request-routing "Checks by need", claim-verifier "The verifier follows the route", agent-loop
"Evidence ledger for listed items"): what a route checks, the verifier and the ledger's trigger given a route, and
the checks of the loop when a route applies."""

import pytest

from conftest import content
from haisenberg.agent import Agent
from haisenberg.evidence import Evidence, listed_items
from haisenberg.l1.store import L1Store
from haisenberg.router import REQUEST_TYPES, Route
from haisenberg.stages import CHECK, TOOL, recording
from haisenberg.tools import Knowledge, Sources
from haisenberg.verifier import Verifier, strip_cites
from test_evidence import AGREE, SETTLED, V2
from test_evidence import DRAFT as LEDGER_DRAFT
from test_evidence import TASK as LEDGER_TASK
from test_route_apply import reply

QUESTION = "How many eggs does the box hold, and when does benzene boil?"
DRAFT = "Benzene boils at 80.1 °C. The box holds 12 × 12 = 154 eggs."
FIXED = "Benzene boils at 80.1 °C. The box holds 12 × 12 = 144 eggs."
CLAIM_STAGES = {"claims", "judge", "research", "research_judge"}  # the claim stage's records in a stage log
BULLETS = "Write a short note to the team and mention:\n- the new opening hours\n- the parking rules\n- the summer party"
CLAIMS = "Judge each claim:\nC1. Toluene is a liquid at room temperature.\nC2. Ethanol is blue.\nC3. Copper conducts heat."
TWO = "Judge each claim:\nC1. Toluene is a liquid at room temperature.\nC2. Ethanol is blue."  # DRAFT quotes neither


def stage_names(log):
    return [s["stage"] for s in log]


def model_stages(log):
    return [s["stage"] for s in log if s["kind"] == "model"]


def prompts(bodies):
    """The system message of every request."""
    return [b["messages"][0]["content"] for b in bodies]


def answer(items):
    return "".join(i.get("content", "") for i in items)


def report(items):
    return next(i["verification"] for i in items if "verification" in i)


# --- what a route checks -----------------------------------------------------------------------------


@pytest.mark.parametrize("request_type", REQUEST_TYPES)
@pytest.mark.parametrize("sources", [True, False])
@pytest.mark.parametrize("calculation", [True, False])
def test_what_a_route_checks(request_type, sources, calculation):
    route = Route(request_type, True, sources, calculation)
    assert route.checks_claims() == sources
    assert route.may_start_ledger() == (request_type == "audit")


# --- the verifier ------------------------------------------------------------------------------------


@pytest.fixture
def knowledge(cfg, built_store):
    return Knowledge(L1Store(built_store), cfg)


async def verify(cfg, fake, knowledge, route=None, question=QUESTION, draft=DRAFT):
    """(the Verification, the reasoning lines, the request bodies, the stage names) of one check of `draft`."""
    fake.requests.clear()
    with recording() as log:
        items = [i async for i in Verifier(cfg, fake.client(cfg.model_backend), knowledge).verify(
            question, draft, Sources(), route=route)]
    return items[-1], items[:-1], fake.bodies, stage_names(log)


@pytest.mark.anyio
async def test_no_sources_arithmetic_still_checked(cfg, fake, knowledge):
    cfg.verifier.checkers = ["element_balance"]  # off in the shipped config (D-051)
    fake.chunks = [content("C1: supports S1")]  # a judge's reply, were it asked
    result, lines, bodies, stages = await verify(cfg, fake, knowledge, Route("analytic", False, False, True))
    assert result.answer == FIXED
    r = result.report()
    assert r["arithmetic"] == [{"expression": "12 * 12", "stated": "154", "fixed": "144"}]
    assert r["claims"] == [] and r["judge_calls"] == [] and r["checks"] == [] and r["sources"] == {}
    assert not bodies and stages == ["arithmetic"]  # no domain checker, no claim stage, no model call
    assert "Arithmetic: 1 calculation recomputed, 1 fixed" in "".join(i["reasoning_content"] for i in lines)


@pytest.mark.anyio
async def test_no_sources_the_fix_is_carried_forward(cfg, fake, knowledge):
    cfg.verifier.carry_fixes_forward = True  # off in the test config
    question = "A bar has three portions of 150 kcal each, and a walk burns 200 kcal. How much energy is left?"
    draft = ("Energy: 3 × 150 = 350 kcal.\nThe bar gives 350 kcal, so after the walk 350 − 200 = 150 kcal are left."
             " So 150 kcal remain.")
    result, _, bodies, stages = await verify(cfg, fake, knowledge, Route("analytic", False, False, True), question, draft)
    assert result.answer == ("Energy: 3 × 150 = 450 kcal.\nThe bar gives 450 kcal, so after the walk"
                             " 450 − 200 = 250 kcal are left. So 150 kcal remain.")
    assert stages == ["arithmetic", "carry_forward"] and not bodies and result.claims == []


@pytest.mark.anyio
async def test_no_sources_the_fix_reaches_the_answer_line(cfg, fake, knowledge):
    assert cfg.verifier.arithmetic_answer_lines  # on in the test config
    draft = "The mass of CaO is 0.0500 × 56.08 = 3.80 g.\n\nA1: 3.80 g"
    result, _, bodies, _ = await verify(cfg, fake, knowledge, Route("factual", True, False, True), "What mass forms?",
                                        draft)
    assert result.answer == "The mass of CaO is 0.0500 × 56.08 = 2.80 g.\n\nA1: 2.80 g"
    assert [a.get("on") for a in result.arithmetic] == [None, "answer line"] and not bodies


@pytest.mark.anyio
@pytest.mark.parametrize("request_type", ["factual", "analytic", "audit"])
async def test_a_route_with_sources_checks_as_no_route(cfg, fake, knowledge, request_type):
    cfg.verifier.checkers = ["element_balance"]
    cfg.verifier.consistency_check = True
    fake.chunks = [content("C1: supports S1")]  # the re-search judge's reply; the review reads no fix in it
    plain = await verify(cfg, fake, knowledge)
    routed = await verify(cfg, fake, knowledge, Route(request_type, True, True, False))
    assert routed == plain  # the same answer, report, lines, requests and stages
    result, _, bodies, stages = plain
    assert stages == ["arithmetic", "checkers", "claims", "research", "research_judge", "review"]
    assert prompts(bodies) == [cfg.verifier.judge_prompt, cfg.verifier.consistency_prompt]
    assert [c.outcome for c in result.claims][:1] == ["supported"]


@pytest.mark.anyio
async def test_the_review_reads_the_draft_as_the_arithmetic_left_it(cfg, fake, knowledge):
    cfg.verifier.consistency_check = True
    fake.chunks = [content("OK")]
    result, _, [review], stages = await verify(cfg, fake, knowledge, Route("factual", True, False, True))
    assert review["messages"] == [{"role": "system", "content": cfg.verifier.consistency_prompt},
                                  {"role": "user", "content": f"Task:\n{QUESTION}\n\nAnswer:\n{FIXED}"}]
    assert stages == ["arithmetic", "review"] and result.answer == FIXED and result.claims == []


# --- the ledger's trigger ----------------------------------------------------------------------------


@pytest.mark.parametrize("text, route, n", [
    (BULLETS, None, 3),  # as without routing: the list alone
    (BULLETS, Route("analytic", False, False, False), 0),
    (BULLETS, Route("audit", False, False, False), 3),
    (CLAIMS, None, 3),
    (CLAIMS, Route("audit", True, True, True), 3),
    (CLAIMS, Route("factual", True, True, False), 0),
    (CLAIMS, Route("chat", False, False, False), 0),
    (TWO, Route("audit", True, True, True), 0),  # too few items for an audit too
    (TWO, None, 0),
], ids=["bullets-no-route", "bullets-analytic", "bullets-audit", "claims-no-route", "claims-audit", "claims-factual",
        "claims-chat", "two-audit", "two-no-route"])
def test_the_ledgers_trigger(cfg, fake, text, route, n):
    ev = Evidence(cfg, fake.client(cfg.model_backend), checks=False)
    assert len(ev.triggered(text, route)) == n
    assert ev.triggered(text, route) == (listed_items(text, cfg.evidence.min_items) if n else [])


WRITTEN = "C2 is false. Water forms as H2 + O2 → H2O, and 12 × 12 = 154."


@pytest.mark.anyio
@pytest.mark.parametrize("route, balanced", [
    (None, True),  # no route: as before
    (Route("audit", True, True, True), True),
    (Route("audit", False, False, True), False),
], ids=["no-route", "audit-sources", "audit-no-sources"])
async def test_the_writers_domain_checkers_follow_sources(cfg, fake, route, balanced):
    cfg.verifier.checkers = ["element_balance"]  # off in the shipped config (D-051)
    fake.scripts = [[content(V2)], [content(WRITTEN)]]  # a ledger the rules change, so the writer writes
    ev = Evidence(cfg, fake.client(cfg.model_backend), checks=True)
    with recording() as log:
        items = [i async for i in ev.run([{"role": "user", "content": LEDGER_TASK}], listed_items(LEDGER_TASK, 3),
                                         LEDGER_DRAFT, "", **({"route": route} if route else {}))]
    equation = "2H2 + O2 → 2H2O" if balanced else "H2 + O2 → H2O"
    assert items[-1].answer == f"C2 is false. Water forms as {equation}, and 12 × 12 = 144."  # arithmetic: every route
    assert ("checkers" in stage_names(log)) == balanced and "arithmetic" in stage_names(log)


# --- the loop ----------------------------------------------------------------------------------------


@pytest.fixture
def loop(cfg, built_store):
    """The suite with every kind of check after the reasoner (the claim checks, the review, the ledger) and both
    routing switches on."""
    cfg.verifier.consistency_check = cfg.evidence.enabled = True
    cfg.routing.enabled = cfg.routing.apply = True
    return Knowledge(L1Store(built_store), cfg)


async def run(cfg, fake, knowledge, text, draft=DRAFT, route=None):
    """(the items, the request bodies, the stage log) of one answer to `text`: the router replies `route` (None: no
    router call is expected), the reasoner `draft`, every later call OK."""
    fake.requests.clear()
    fake.scripts, fake.chunks = [*([[content(route)]] if route else []), [content(draft)]], [content("OK")]
    with recording() as log:
        items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run(
            [{"role": "user", "content": text}])]
    return items, fake.bodies, log


def unrouted(items):
    """The items without the route's item and line."""
    return [i for i in items if "route" not in i and not i.get("reasoning_content", "").startswith("\n\n> route:")]


@pytest.mark.anyio
async def test_outside_the_stores_subjects(cfg, fake, loop):
    items, bodies, log = await run(cfg, fake, loop, QUESTION, route=reply("analytic", False, True, facts=False))
    stages = stage_names(log)
    assert "arithmetic" in stages and not CLAIM_STAGES & set(stages)
    assert model_stages(log) == ["router", "reasoner", "review"]  # the review runs as configured
    assert cfg.verifier.judge_prompt not in prompts(bodies)
    assert answer(items) == FIXED and report(items)["claims"] == []


@pytest.mark.anyio
async def test_inside_the_stores_subjects(cfg, fake, loop):
    items, bodies, log = await run(cfg, fake, loop, QUESTION, route=reply("factual", True, False))
    cfg.routing.enabled = False
    plain_items, plain_bodies, plain_log = await run(cfg, fake, loop, QUESTION)
    assert bodies[2:] == plain_bodies[1:]  # after the router's and the reasoner's: every check's request
    assert [s for s in stage_names(log) if s != "router"] == stage_names(plain_log)
    assert {"claims", "research", "research_judge", "review"} <= set(stage_names(plain_log))
    assert report(items) == report(plain_items) and answer(items) == answer(plain_items)


@pytest.mark.anyio
async def test_a_list_that_is_not_an_audit(cfg, fake, loop):
    note = "Dear team, the hours change, parking is in the back, and the party is on Friday."
    items, bodies, log = await run(cfg, fake, loop, BULLETS, note, reply("analytic", False, False, facts=False))
    assert cfg.evidence.ledger_prompt not in prompts(bodies) and "ledger" not in report(items)
    assert "ledger" not in model_stages(log)
    cfg.routing.enabled = False  # without routing the list alone starts the ledger
    plain_items, plain_bodies, _ = await run(cfg, fake, loop, BULLETS, note)
    assert cfg.evidence.ledger_prompt in prompts(plain_bodies) and "ledger" in report(plain_items)


@pytest.mark.anyio
@pytest.mark.parametrize("sources", [True, False])
async def test_an_audit(cfg, fake, loop, sources):
    items, bodies, _ = await run(cfg, fake, loop, CLAIMS, route=reply("audit", sources, True))
    [ledger] = [b for b in bodies if b["messages"][0]["content"] == cfg.evidence.ledger_prompt]
    assert "ledger" in report(items)
    cfg.routing.enabled = False
    _, plain_bodies, _ = await run(cfg, fake, loop, CLAIMS)
    assert [b for b in plain_bodies if b["messages"][0]["content"] == cfg.evidence.ledger_prompt] == [ledger]


@pytest.mark.anyio
async def test_an_audit_with_too_few_items(cfg, fake, loop):
    items, bodies, log = await run(cfg, fake, loop, TWO, route=reply("audit", True, True))
    assert cfg.evidence.ledger_prompt not in prompts(bodies) and "ledger" not in model_stages(log)
    assert "ledger" not in report(items) and cfg.verifier.judge_prompt in prompts(bodies)  # the other checks ran


@pytest.mark.anyio
@pytest.mark.parametrize("request_type, judged", [("audit", 3), ("analytic", 0)])
async def test_the_independent_judgments_follow_the_audit(cfg, fake, request_type, judged):
    cfg.evidence.enabled = cfg.evidence.independent = True
    cfg.routing.enabled = cfg.routing.apply = True
    fake.scripts = [[content(reply(request_type, False, True))], [content(LEDGER_DRAFT)], [content(SETTLED)], *AGREE]
    with recording() as log:  # no store: no verifier, the ledger alone after the reasoner
        items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), Knowledge.open(cfg)).run(
            [{"role": "user", "content": LEDGER_TASK}])]
    assert model_stages(log).count("independent") == judged
    assert model_stages(log) == ["router", "reasoner", *(["ledger"] if judged else []), *["independent"] * judged]
    assert ("ledger" in report(items)) == bool(judged)


@pytest.mark.anyio
@pytest.mark.parametrize("sources, calculation", [(False, False), (True, True)])
async def test_a_greeting(cfg, fake, loop, sources, calculation):
    cfg.verifier.checkers = ["element_balance"]
    draft = "Hello! By the way, 12 × 12 = 154 and benzene boils at 80.1 °C [S1]."  # what every check would take up
    items, bodies, log = await run(cfg, fake, loop, CLAIMS, draft, reply("chat", sources, calculation, facts=False))
    assert model_stages(log) == ["router", "reasoner"] and len(bodies) == 2
    assert not [s for s in log if s["kind"] in (CHECK, TOOL)]  # no check, no re-search
    assert answer(items) == strip_cites(draft) and report(items) == {}


@pytest.mark.anyio
async def test_the_shipped_fallback_is_the_unrouted_behaviour(cfg, fake, loop):
    assert cfg.routing.fallback.model_dump() == {"request_type": "audit", "facts": True, "sources": True,
                                                 "calculation": True}
    items, bodies, log = await run(cfg, fake, loop, BULLETS, route="Audit, I think.")  # not a route: the fallback
    assert next(i["route"] for i in items if "route" in i)["fallback"] == "no JSON object"
    cfg.routing.enabled = False
    plain_items, plain_bodies, plain_log = await run(cfg, fake, loop, BULLETS)
    assert bodies[2:] == plain_bodies[1:]  # every check's request and the ledger's
    assert [s for s in stage_names(log) if s != "router"] == stage_names(plain_log)
    assert {"claims", "research_judge", "review", "ledger"} <= set(stage_names(plain_log))
    assert report(items) == report(plain_items) and "ledger" in report(items)


# --- no applying route -------------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize("request_type", REQUEST_TYPES)
async def test_a_route_that_does_not_apply_checks_as_no_routing(cfg, fake, loop, request_type):
    cfg.routing.apply = False
    route = reply(request_type, False, False, facts=False)  # if it applied: no claim checks, no ledger, or none
    items, bodies, log = await run(cfg, fake, loop, CLAIMS, route=route)
    cfg.routing.enabled = False
    plain_items, plain_bodies, plain_log = await run(cfg, fake, loop, CLAIMS)
    assert bodies[1:] == plain_bodies and stage_names(log) == ["router", *stage_names(plain_log)]
    assert {"claims", "research_judge", "review", "ledger"} <= set(stage_names(plain_log))
    assert unrouted(items) == plain_items
