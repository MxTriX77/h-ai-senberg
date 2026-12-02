"""Checks by need (request-routing "Checks by need", claim-verifier "The verifier follows the route", agent-loop
"Evidence ledger for listed items"): what a route checks, the verifier and the ledger's trigger given a route, and
the checks of the loop when a route applies."""

import pytest

from conftest import content
from haisenberg.evidence import Evidence, listed_items
from haisenberg.l1.store import L1Store
from haisenberg.router import REQUEST_TYPES, Route
from haisenberg.stages import recording
from haisenberg.tools import Knowledge, Sources
from haisenberg.verifier import Verifier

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


async def verify(cfg, fake, knowledge, route=None):
    """(the Verification, the reasoning lines, the request bodies, the stage names) of one check of DRAFT."""
    fake.requests.clear()
    with recording() as log:
        items = [i async for i in Verifier(cfg, fake.client(cfg.model_backend), knowledge).verify(
            QUESTION, DRAFT, Sources(), route=route)]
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
