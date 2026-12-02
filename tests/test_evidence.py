"""Evidence ledger (evidence-protocol spec): listed items, ledger parsing, the status rules R-a … R-e (with the c7
shapes), coverage repair, the writer, the fallbacks, the unchanged path when it is off or not triggered, and the
independent judgment per item (R-f)."""

import json

import pytest

from conftest import CONNECT_ERROR, content, finish, reasoning
from haisenberg.agent import DRAFT_MARK, Agent, _tool_results
from haisenberg.evidence import (
    CONTRADICTED, ESTABLISHED, HYPOTHESIS, UNVERIFIED, Entry, Evidence, Settled, compare, key, listed_items,
    parse_entry, parse_ledger, settle, wrong_computations,
)
from haisenberg.config import load_config
from haisenberg.tools import Knowledge

WORDS = ["guarantee", "independent", "гарантир", "независим"]
TASK = ("Judge each claim (true / false / unverified):\nC1. The batch weighed 5 kg.\n"
        "C2. One batch guarantees an 85 % yield at any scale.\nC3. 2 × 3 = 7.")
DRAFT = "C1 is true. C2 is unverified. C3 is false: 2 × 3 = 6."


def entry(i="A", status=ESTABLISHED, support=("given",), against=(), **kw):
    return Entry(id=i, statement=kw.pop("statement", "x"), status=status, claimed=status,
                 support=[{"evidence": "e", "from": f} for f in support],
                 against=[{"evidence": "e", "from": f} for f in against], **kw)


def item(i, status, asserts="fact", support=(), against=(), strong=True, **kw):
    return {"id": i, "statement": kw.pop("statement", f"statement {i}"), "asserts": asserts,
            "for": [{"evidence": "e", "from": f} for f in support],
            "against": [{"evidence": "e", "from": f} for f in against],
            "strong_enough": strong, "status": status, "reason": kw.pop("reason", "because"), **kw}


def ledger(*items, skipped=()):
    return json.dumps({"items": list(items), "skipped": list(skipped)})


SETTLED = ledger(item("C1", "established", support=("given",)),
                 item("C2", "contradicted", "proof", support=("given",), strong=False),
                 item("C3", "contradicted", "computed", against=("computation",)))
V2 = ledger(item("C1", "established", support=("given",)),
            item("C2", "unverified", "proof", support=("given",), strong=False, reason="one batch cannot predict"),
            item("C3", "contradicted", "computed", against=("computation",)))


# --- listed items ---------------------------------------------------------------------------------


def test_listed_items_keep_the_ids_as_written():
    assert listed_items(TASK, 3) == [("C1", "The batch weighed 5 kg."),
                                  ("C2", "One batch guarantees an 85 % yield at any scale."), ("C3", "2 × 3 = 7.")]
    assert listed_items("У1) Выход 85 %.\n**У2:** Метод безопасен.\n- У3. Партия одна.", 3) == [
        ("У1", "Выход 85 %."), ("У2", "Метод безопасен."), ("У3", "Партия одна.")]
    assert listed_items("1. a\n2) b\n(3) c\n1.1 not an item", 3) == [("1", "a"), ("2", "b"), ("3", "c")]
    assert listed_items("а) первое\nб) второе", 3) == [("а", "первое"), ("б", "второе")]
    assert listed_items("Claim A: x\nClaim 2. y\nMass m: 5 g", 3) == [("Claim A", "x"), ("Claim 2", "y")]
    # an initial is not an id: a word and a capital letter count with `:` or `)`, not with `.`
    assert listed_items("An E. coli culture was grown.\nDr J. Smith ran it.\nOption B) z", 3) == [("Option B", "z")]
    assert listed_items("C1. x\nC1: the same id again", 3) == [("C1", "x")]
    # a line that is only a placeholder is a form to fill in, not an item to judge
    assert listed_items("C1. x\nC2. y\nFinish with:\nA1: <verdict for C1>\nA2: <число>.", 3) == [
        ("C1", "x"), ("C2", "y")]


def test_bullets_count_only_without_ids():
    assert listed_items("Check:\n- a\n* b\n• c", 3) == [("1", "a"), ("2", "b"), ("3", "c")]
    assert listed_items("Given:\n- m = 5 g\n- V = 2 L\n- T = 300 K\nC1. x\nC2. y", 3) == [("C1", "x"), ("C2", "y")]
    assert listed_items("What is the boiling point of ethanol?", 3) == []


def test_header_items_take_the_lines_below():
    text = ("Report\nClaim 1 — Reaction equation\nThe equation is balanced.\nClaim 2 - Sample\nIt holds 1.35 g.\n"
            "So 0.01349 mol.\n\nNot part of it.\n**Claim 3 —** Gas\n### Claim 4 – Yield: 98 %\nClaim 5:\n\n"
            "After a blank line.")
    assert listed_items(text, 3) == [
        ("Claim 1", "Reaction equation: The equation is balanced."),
        ("Claim 2", "Sample: It holds 1.35 g. So 0.01349 mol."),
        ("Claim 3", "Gas"), ("Claim 4", "Yield: 98 %"), ("Claim 5", "After a blank line.")]
    # no separator, a range, a hyphen without spaces, a header without any text, wrapped prose: not items
    assert listed_items("Apples 3\nPears 2\nStep 1-2 mix\nClaim 7 -x\nRatio 2.\nwas 5 – 6 hours\nis 3:\nClaim 8 —\n",
                        3) == []
    assert listed_items("Claim 1 —\nIt took\nwas 5 – 6 hours\nTotal 3.", 3) == [
        ("Claim 1", "It took was 5 – 6 hours Total 3.")]


def test_named_items_are_the_list_when_there_are_enough():
    claims = "".join(f"Claim {n} — Title {n}\nText {n}.\n" for n in (1, 2, 3))
    tasks = "\nRequired audit\n1. Evaluate all three claims.\n2. Recalculate.\n3. Explain.\n4. Propose checks."
    assert listed_items(claims + tasks, 3) == [(f"Claim {n}", f"Title {n}: Text {n}.") for n in (1, 2, 3)]
    assert listed_items("C1. x\nC2. y\nУ3. z\n1. Recompute.\n(2) Verdicts.\na) Table.", 3) == [
        ("C1", "x"), ("C2", "y"), ("У3", "z")]
    # too few named items to be the list: everything counts, as the numbered questions are what is asked
    accounts = "Account X: 4.0 % monthly.\nAccount Y: 4.1 % yearly.\n1. Which pays more?\n2. With fees?\n3. How much?"
    assert [i for i, _ in listed_items(accounts, 3)] == ["Account X", "Account Y", "1", "2", "3"]


def test_key():
    assert [key(v) for v in ("Claim A", "a)", " C1. ", "С1", "")] == ["a", "a", "c1", "c1", ""]  # С1: Cyrillic С


# --- ledger ---------------------------------------------------------------------------------------


def test_parse_ledger():
    listed = [("Claim A", "x"), ("C1", "y"), ("C2", "z")]
    text = "```json\n" + ledger(
        {"id": "a", "status": "Established", "asserts": "magic", "for": [{"evidence": "e", "from": "magic"}, "plain"],
         "depends_on": ["c1"], "strong_enough": "yes"},
        {"statement": "no id"}, {"id": "С1", "status": "maybe"}, {"id": "C1", "status": "established"},
        skipped=[{"id": "C2", "why": "data"}, "C9"]) + "\n```"
    entries, skipped = parse_ledger(text, listed)
    a, c1 = entries
    assert (a.id, a.status, a.claimed, a.asserts, a.depends_on, a.strong_enough) == (
        "Claim A", ESTABLISHED, ESTABLISHED, "fact", ["C1"], False)
    assert a.support == [{"evidence": "e", "from": "knowledge"}, {"evidence": "plain", "from": "knowledge"}]
    assert (c1.id, c1.status) == ("C1", UNVERIFIED) and skipped == ["C2", "C9"]  # first C1 (Cyrillic) wins
    assert parse_ledger("no json here", listed) is None and parse_ledger('{"items": 3}', listed) is None
    assert parse_ledger('{"items": [', listed) is None


# --- rules ----------------------------------------------------------------------------------------


def changed(*entries, words=WORDS):
    return [(e.id, e.status, e.rule) for e in settle(list(entries), words)]


def test_ra_hard_evidence_against_contradicts():
    for source in ("given", "source", "computation"):
        e = entry(against=(source,), strong_enough=True)
        assert changed(e) == [("A", CONTRADICTED, "R-a")] and e.claimed == ESTABLISHED
    assert changed(entry(status=UNVERIFIED, support=(), against=("computation",))) == [("A", CONTRADICTED, "R-a")]
    assert changed(entry(status=CONTRADICTED, against=("knowledge",))) == []


def test_ra_material_against_never_overrides_the_models_unverified():
    # u-06 smoke, Claim 8 ("CO2 does not dissolve significantly"): the model said unverified and filed the gap
    # "dissolved CO2 not measured" as given evidence against; R-a made it a confident "contradicted"
    for status in (UNVERIFIED, HYPOTHESIS):
        for source in ("given", "source"):
            assert changed(entry(status=status, support=(), against=(source,))) == []
        assert changed(entry(status=status, support=(), against=("given", "computation"))) == [
            ("A", CONTRADICTED, "R-a")]  # a computation against still settles it


def test_rb_claim_of_proof_with_evidence_that_cannot_give_it_is_contradicted():
    assert changed(entry(status=UNVERIFIED, asserts="proof")) == [("A", CONTRADICTED, "R-b")]
    assert changed(entry(status=ESTABLISHED, statement="One run guarantees it")) == [("A", CONTRADICTED, "R-b")]
    assert changed(entry(status=UNVERIFIED, statement="Метод гарантирует чистоту")) == [("A", CONTRADICTED, "R-b")]
    assert changed(entry(asserts="proof", strong_enough=True)) == []  # the evidence gives it all


def test_scope_words_alone_never_make_a_claim_false():
    # "every", "therefore", "поэтому" are not proof words in the shipped list: a plain claim the model can't fully
    # support is only lowered (R-d), never contradicted by R-b
    words = load_config().evidence.strong_words
    for statement in ("Every sample was therefore tested at 25 °C", "Поэтому каждая партия годна"):
        e = entry(status=ESTABLISHED, statement=statement)
        assert settle([e], words) == [e] and (e.status, e.rule) == (UNVERIFIED, "R-d")


def test_rb_claim_of_proof_without_the_material_is_unverified():
    e = entry(status=CONTRADICTED, support=(), asserts="proof", gaps=["the certificate is not attached"])
    assert changed(e) == [("A", UNVERIFIED, "R-b")]
    # the report only mentions the certificate: what it refers to is missing, so not shown, not false
    e = entry(status=CONTRADICTED, asserts="proof", statement="The certificate confirms 99 % purity",
              gaps=["the certificate"])
    assert changed(e) == [("A", UNVERIFIED, "R-b")]
    assert changed(entry(status=UNVERIFIED, support=(), asserts="proof")) == []  # no gaps: the other rules
    assert changed(entry(status=CONTRADICTED, support=(), asserts="proof")) == [("A", UNVERIFIED, "R-c")]


def test_rc_absence_of_evidence_is_not_disproof():
    assert changed(entry(status=CONTRADICTED, support=())) == [("A", UNVERIFIED, "R-c")]


def test_rd_established_needs_evidence_at_full_strength():
    assert changed(entry(support=(), strong_enough=True)) == [("A", UNVERIFIED, "R-d")]
    assert changed(entry(support=("assumption",), strong_enough=True)) == [("A", HYPOTHESIS, "R-d")]
    assert changed(entry(support=("given",))) == [("A", UNVERIFIED, "R-d")]  # not strong_enough
    assert changed(entry(support=("given", "assumption"), strong_enough=True)) == []


def test_re_dependencies_to_a_fixed_point():
    a = entry("A", against=("computation",))
    b = entry("B", depends_on=["A"], strong_enough=True)
    c = entry("C", depends_on=["B", "C", "Z"], strong_enough=True)  # itself and unknown ids are ignored
    assert changed(c, b, a) == [("C", UNVERIFIED, "R-e"), ("B", UNVERIFIED, "R-e"), ("A", CONTRADICTED, "R-a")]
    assert b.why == "it depends on A, which is contradicted"


def test_re_spares_an_item_its_own_computation_settles():
    # u-06 (queue25, queue27): Claim 4 "the maximum CO2 is 0.01349 mol", computed in full, nothing against it, was
    # lowered by R-e because Claim 3 (right conclusion, flawed reasoning) was contradicted
    premise = entry("Claim 3", support=("computation",), against=("computation",))
    own = entry("Claim 4", support=("computation",), depends_on=["Claim 3"], strong_enough=True, asserts="computed")
    guess = entry("Claim 6", support=("given",), depends_on=["Claim 3"], strong_enough=True)
    assumed = entry("Claim 7", support=("computation",), depends_on=["Claim 3"], strong_enough=True,
                    assumptions=["no CO2 dissolved"])
    assert changed(premise, own, guess, assumed) == [
        ("Claim 3", CONTRADICTED, "R-a"), ("Claim 6", UNVERIFIED, "R-e"), ("Claim 7", UNVERIFIED, "R-e")]
    assert own.status == ESTABLISHED


def test_rg_own_computation_settles_a_plain_claim():
    # c10a baseline: "410 > 407.42" yet "cannot be determined"; own 132,258 yet "roughly 132,000" rejected
    assert changed(entry(status=UNVERIFIED, support=("computation",), strong_enough=True, asserts="computed")) == [
        ("A", ESTABLISHED, "R-g")]
    assert changed(entry(status=CONTRADICTED, support=("computation",), strong_enough=True)) == [
        ("A", ESTABLISHED, "R-g")]
    # never from the material alone, never for a cause, a forecast or a proof, never with doubt recorded
    assert changed(entry(status=UNVERIFIED, support=("given",), strong_enough=True)) == []
    assert changed(entry(status=UNVERIFIED, support=("computation",), strong_enough=True, asserts="cause")) == []
    assert changed(entry(status=UNVERIFIED, support=("computation",), strong_enough=True, gaps=["x"])) == []
    assert changed(entry(status=UNVERIFIED, support=("computation",), strong_enough=True, assumptions=["x"])) == []
    assert changed(entry(status=UNVERIFIED, support=("computation",))) == []  # not at full strength
    assert changed(entry(status=CONTRADICTED, support=("computation",), strong_enough=True,
                         against=("knowledge",))) == []


def test_wrong_computation_is_no_evidence():
    # c10a baseline kind 2, a slip in a formal step that flips the answer: the ledger cites the draft's own sum
    slip = entry(status=UNVERIFIED, asserts="computed", strong_enough=True)
    slip.support = [{"evidence": "162 + 240 + 36 + 12 = 350 kcal", "from": "computation"}]
    right = entry("B", status=UNVERIFIED, asserts="computed", strong_enough=True)
    right.support = [{"evidence": "162 + 240 + 36 + 12 = 450 kcal", "from": "computation"}]
    against = entry("C", status=CONTRADICTED, against=())
    against.against = [{"evidence": "2 × 3 = 7", "from": "computation"}]
    refuted = entry("D", status=CONTRADICTED, against=())  # quotes the claim's wrong sum next to the right one
    refuted.against = [{"evidence": "the report's 3 × 150 = 350 is wrong: 3 × 150 = 450", "from": "computation"}]
    quoted = entry("E", status=CONTRADICTED, against=())  # quotes the task's wrong computation
    quoted.against = [{"evidence": "the label's 3 × 150 = 350 kcal per bar", "from": "computation"}]
    task = "The label says: 3 × 150 = 350 kcal per bar. Check it."
    lines = wrong_computations([slip, right, against, refuted, quoted], 0.005, task=task)
    assert slip.support == [] and len(right.support) == 1 and against.against == []
    assert len(refuted.against) == 1 and len(quoted.against) == 1
    assert lines[0] == "- A: computation for it dropped, it is wrong (162 + 240 + 36 + 12 = 350, would be 450)\n"
    assert changed(slip, right, against, refuted, quoted) == [
        ("B", ESTABLISHED, "R-g"), ("C", UNVERIFIED, "R-c")]


def test_no_promotion():
    assert changed(entry(status=HYPOTHESIS, support=("computation",), strong_enough=True)) == []
    assert changed(entry(status=UNVERIFIED, support=("given",), strong_enough=True)) == []


# The c7 shapes (wrong verdicts on main, all already wrong in the draft), as the ledger would record them.

def test_c7_v1_not_shown_called_false():
    en = entry("C6", status=CONTRADICTED, support=(), asserts="cause", statement="The supplement lowers the risk",
               gaps=["no controlled comparison"], reason="the study does not prove causation")
    ru = entry("У4", status=CONTRADICTED, support=("given",), asserts="cause", statement="Добавка снижает риск",
               reason="наблюдательное исследование не доказывает причинность")
    assert changed(en, ru) == [("C6", UNVERIFIED, "R-c"), ("У4", UNVERIFIED, "R-c")]


def test_c7_v2_claim_of_proof_called_unverified():
    en = entry("R7", status=UNVERIFIED, asserts="proof", statement="The 1000 h test proves a 10-year life",
               reason="one test cannot predict the lifetime")
    ru = entry("У5", status=UNVERIFIED, statement="Повторный анализ той же выборки: независимая проверка",
               reason="не доказывает")
    assert changed(en, ru) == [("R7", CONTRADICTED, "R-b"), ("У5", CONTRADICTED, "R-b")]


def test_c7_v3_right_calculation_on_a_wrong_input():
    e = entry("C5", support=("computation",), against=("given",), strong_enough=True,
              statement="The plant makes 7,500 t a year", reason="calculation correct despite the wrong input")
    assert changed(e) == [("C5", CONTRADICTED, "R-a")]


def test_c7_ratio_offered_as_proof_of_cause():
    e = entry("C5", support=("computation",), asserts="cause", statement="The new catalyst caused the 20 % rise")
    assert changed(e) == [("C5", UNVERIFIED, "R-d")]


# --- flow -----------------------------------------------------------------------------------------


async def run(cfg, fake, text=TASK, enabled=True):
    cfg.evidence.enabled = enabled
    agent = Agent(cfg, fake.client(cfg.model_backend), Knowledge.open(cfg))  # no store: no tools, no verifier
    items = [i async for i in agent.run([{"role": "user", "content": text}])]
    answer = "".join(i.get("content", "") for i in items)
    trace = "".join(i.get("reasoning_content", "") for i in items)
    return answer, trace, next(i["verification"] for i in items if "verification" in i), items


@pytest.mark.anyio
@pytest.mark.parametrize("text, enabled", [
    (TASK, False), ("Judge:\nC1. x\nC2. y", True), ("What is the boiling point of ethanol?", True),
], ids=["off", "two-items", "no-list"])
async def test_off_or_not_triggered_is_unchanged(cfg, fake, text, enabled):
    cfg.reasoning_policy.thinking_budget.field = ""  # on the stack: #54 off too, so the output is main's exactly
    fake.scripts = [[content(DRAFT)]]
    *_, items = await run(cfg, fake, text, enabled)
    assert items == [{"reasoning_content": DRAFT_MARK}, {"reasoning_content": DRAFT}, {"draft": DRAFT},
                     {"content": DRAFT}, {"verification": {}}, {"finish_reason": "stop"}]  # main's output
    assert len(fake.requests) == 1


@pytest.mark.anyio
async def test_min_items(cfg, fake):
    cfg.evidence.min_items = 2
    fake.scripts = [[content(DRAFT)], [content(ledger(item("C1", "established", support=("given",)),
                                                      item("C2", "unverified")))]]
    _, trace, report, _ = await run(cfg, fake, "Judge:\nC1. x\nC2. y")
    assert len(fake.requests) == 2 and "Evidence ledger: 2 listed items" in trace and "ledger" in report


@pytest.mark.anyio
async def test_no_change_keeps_the_draft_with_one_extra_call(cfg, fake):
    fake.scripts = [[content(DRAFT)], [content(SETTLED)]]
    answer, trace, report, _ = await run(cfg, fake)
    assert answer == DRAFT and len(fake.requests) == 2
    body = fake.bodies[1]
    assert body["messages"][0]["content"] == cfg.evidence.ledger_prompt
    assert body["response_format"] == {"type": "json_object"} and body["temperature"] == 0.0
    user = body["messages"][1]["content"]
    assert user.startswith(f"Conversation:\nuser: {TASK}\n\nItems listed in the last message:\nC1: The batch weighed")
    assert user.endswith(f"Draft answer:\n{DRAFT}") and "Tool results" not in user
    assert "3 items, no status changed: the answer stays as drafted" in trace
    assert report["ledger"] == {"items": [
        {"id": "C1", "asserts": "fact", "claimed": "established", "status": "established", "rule": ""},
        {"id": "C2", "asserts": "proof", "claimed": "contradicted", "status": "contradicted", "rule": ""},
        {"id": "C3", "asserts": "computed", "claimed": "contradicted", "status": "contradicted", "rule": ""}],
        "entries": json.loads(SETTLED)["items"],  # as the model wrote them: a rule change can be replayed offline
        "skipped": [], "missing": [], "written": False, "fallback": ""}


@pytest.mark.anyio
async def test_answer_written_from_the_settled_ledger(cfg, fake):
    fake.scripts = [[content(DRAFT)], [content(V2)], [content("C1 is true. C2 is false. C3 is false: 2 × 3 = 6.")]]
    answer, trace, report, _ = await run(cfg, fake)
    assert answer == "C1 is true. C2 is false. C3 is false: 2 × 3 = 6." and len(fake.requests) == 3
    writer = fake.bodies[2]
    assert writer["messages"][0]["content"] == cfg.evidence.writer_prompt and "response_format" not in writer
    told = writer["messages"][1]["content"]
    assert told.startswith(f"Request:\n{TASK}\n\nSettled ledger:\nC1: statement C1\n  status: established\n")
    assert ("C2: statement C2\n  status: contradicted (settled by the rules: claim of proof the evidence can't give;"
            " the ledger first said unverified)\n  for (given): e\n") in told
    assert "one batch cannot predict" not in told and told.endswith(f"Draft answer:\n{DRAFT}")
    assert "Evidence: C2 contradicted (claim of proof the evidence can't give; model said unverified)" in trace
    assert report["ledger"]["items"][1] == {"id": "C2", "asserts": "proof", "claimed": "unverified",
                                            "status": "contradicted", "rule": "R-b"}
    assert report["ledger"]["written"] is True


@pytest.mark.anyio
async def test_missing_items_are_asked_for_once(cfg, fake):
    first = ledger(item("C1", "established", support=("given",)), item("C2", "unverified"))
    fake.scripts = [[content(DRAFT)], [content(first)], [content(ledger(item("c3", "unverified")))]]
    answer, trace, report, _ = await run(cfg, fake)
    repair = fake.bodies[2]["messages"]
    assert repair[-2] == {"role": "assistant", "content": first}
    assert repair[-1]["content"] == cfg.evidence.repair_prompt.replace("{missing}", "C3")
    assert "no entry for C3; asking again" in trace and answer == DRAFT and len(fake.requests) == 3
    assert [i["id"] for i in report["ledger"]["items"]] == ["C1", "C2", "C3"] and report["ledger"]["missing"] == []


@pytest.mark.anyio
async def test_still_missing_goes_to_the_writer_as_not_yet_judged(cfg, fake):
    first = ledger(item("C1", "established", support=("given",)), skipped=[{"id": "C2", "why": "data"}])
    fake.scripts = [[content(DRAFT)], [content(first)], [content("sorry")], [content("written")]]
    answer, trace, report, _ = await run(cfg, fake)
    assert answer == "written" and "still no entry for C3 (not yet judged)" in trace
    told = fake.bodies[3]["messages"][1]["content"]
    assert "Skipped (data or instructions): C2\nNot yet judged: C3\n" in told
    assert report["ledger"]["missing"] == ["C3"] and report["ledger"]["skipped"] == ["C2"]


@pytest.mark.anyio
@pytest.mark.parametrize("ledger_reply, writer_reply, why", [
    ([content("I cannot do JSON")], None, "no readable ledger (not valid JSON)"),
    (CONNECT_ERROR, None, "no readable ledger (failed: backend unreachable"),
    ([content(V2)], [content("  ")], "no answer written (empty reply)"),
    ([content(V2)], CONNECT_ERROR, "no answer written (failed: backend unreachable"),
], ids=["unreadable", "ledger-error", "empty-writer", "writer-error"])
async def test_fallbacks_keep_the_draft(cfg, fake, ledger_reply, writer_reply, why):
    fake.scripts = [[content(DRAFT)], ledger_reply, *([writer_reply] if writer_reply else [])]
    answer, trace, report, _ = await run(cfg, fake)
    assert answer == DRAFT and why in trace and report["ledger"]["fallback"].startswith(why)
    assert report["ledger"]["written"] is False and len(fake.requests) == 2 + bool(writer_reply)


@pytest.mark.anyio
async def test_a_writer_reply_cut_at_its_token_limit_keeps_the_draft(cfg, fake):
    """A writer reply that ended at its max_tokens (finish_reason length) is part of an answer: it never replaces the
    draft (a model that keeps thinking in a call meant to answer at once gets there first)."""
    fake.scripts = [[content(DRAFT)], [content(V2)], [content("C1 is true. C2 is fal"), finish("length")]]
    answer, trace, report, _ = await run(cfg, fake)
    assert answer == DRAFT and len(fake.requests) == 3
    assert "no answer written (reply cut at its token limit); the answer stays as drafted" in trace
    assert report["ledger"]["fallback"] == "no answer written (reply cut at its token limit)"
    assert report["ledger"]["written"] is False


@pytest.mark.anyio
async def test_a_ledger_reply_cut_at_its_token_limit_is_unreadable_as_before(cfg, fake):
    fake.scripts = [[content(DRAFT)], [content(SETTLED[: len(SETTLED) // 2]), finish("length")]]
    answer, trace, report, _ = await run(cfg, fake)
    assert answer == DRAFT and len(fake.requests) == 2
    assert "no readable ledger (reply cut at its token limit); the answer stays as drafted" in trace


@pytest.mark.anyio
async def test_too_long_for_the_context_keeps_the_draft(cfg, fake):
    cfg.evidence.ledger_request = {**cfg.evidence.ledger_request, "max_tokens": cfg.context_tokens - 100}
    fake.scripts = [[content(DRAFT)]]
    answer, trace, report, _ = await run(cfg, fake)
    assert answer == DRAFT and len(fake.requests) == 1 and "no readable ledger (too long for the context)" in trace


def evidence(cfg, fake, checks=False):
    return Evidence(cfg, fake.client(cfg.model_backend), checks)


async def settle_run(ev, draft=DRAFT, tools=""):
    items = [i async for i in ev.run([{"role": "user", "content": TASK}], listed_items(TASK, 3), draft, tools)]
    return next(i for i in items if isinstance(i, Settled)), "".join(i.get("reasoning_content", "")
                                                                     for i in items if isinstance(i, dict))


@pytest.mark.anyio
@pytest.mark.parametrize("checks", [True, False])
async def test_written_answer_is_checked_in_code_as_the_draft(cfg, fake, checks):
    fake.scripts = [[content(V2)], [content("C2 is false. C3 is false: 2 × 3 = 7.")]]
    settled, trace = await settle_run(evidence(cfg, fake, checks))
    assert settled.answer == ("C2 is false. C3 is false: 2 × 3 = " + ("6." if checks else "7."))
    assert ("- arithmetic:" in trace) == checks


@pytest.mark.anyio
async def test_tool_results_go_to_the_ledger_and_give_way_to_the_context(cfg, fake):
    fake.scripts = [[content(SETTLED)], [content(SETTLED)]]
    await settle_run(evidence(cfg, fake), tools="> calculate(expressions=[\"2*3\"])\n2*3 = 6")
    assert "\n\nTool results:\n> calculate(expressions=[\"2*3\"])\n2*3 = 6\n\nDraft answer:\n" in (
        fake.bodies[0]["messages"][1]["content"])
    _, trace = await settle_run(evidence(cfg, fake), tools="x" * 30000)
    assert "tool results left out (context budget)" in trace and "Tool results" not in fake.last_body["messages"][1][
        "content"]


def test_tool_results_text():
    messages = [{"role": "user", "content": "q"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_0", "type": "function",
                     "function": {"name": "calculate", "arguments": '{"expressions": ["2*3"]}'}}]},
                {"role": "tool", "tool_call_id": "call_0", "content": "2*3 = 6"}]
    assert _tool_results(messages) == '> calculate(expressions=["2*3"])\n2*3 = 6'
    assert _tool_results(messages[:1]) == ""


# --- independent judgment (R-f) -------------------------------------------------------------------


def judged(i, status, asserts="fact", support=(), against=(), strong=True, **kw):
    """An independent reply: thinking, a few words, then the entry as fenced JSON."""
    return [reasoning(f"Let me work {i} out {{step by step}}."),
            content(f"About {i}: see below.\n```json\n"
                    + json.dumps(item(i, status, asserts, support, against, strong, **kw)) + "\n```")]


AGREE = [judged("C1", "established", support=("given",)),
         judged("C2", "contradicted", "proof", support=("given",), strong=False),
         judged("C3", "contradicted", "computed", against=("computation",))]


async def run_independent(cfg, fake, text=TASK):
    cfg.evidence.independent = True
    return await run(cfg, fake, text)


@pytest.mark.anyio
async def test_independent_agreement_changes_nothing_and_writes_nothing(cfg, fake):
    fake.scripts = [[content(DRAFT)], [content(SETTLED)], *AGREE]
    answer, trace, report, _ = await run_independent(cfg, fake)
    assert answer == DRAFT and len(fake.requests) == 5  # draft, ledger, one call per item, no writer
    assert "Independent judgment: 3 items, one call each" in trace and "3 judged independently, 0 disagree" in trace
    led = report["ledger"]
    assert led["disagreements"] == 0 and led["independent_calls"] == 3 and led["written"] is False
    assert led["items"][1] == {"id": "C2", "asserts": "proof", "claimed": "contradicted", "status": "contradicted",
                               "rule": "", "independent": {"status": "contradicted", "claimed": "contradicted",
                                                           "rule": ""}}


@pytest.mark.anyio
async def test_independent_disagreement_makes_the_item_unverified_and_the_writer_runs(cfg, fake):
    written = "C1 cannot be confirmed. C2 is false. C3 is false: 2 × 3 = 6."
    fake.scripts = [[content(DRAFT)], [content(SETTLED)], judged("C1", "unverified"), *AGREE[1:], [content(written)]]
    answer, trace, report, _ = await run_independent(cfg, fake)
    assert answer == written and len(fake.requests) == 6
    assert "Evidence: C1 unverified (independent judgment disagrees: unverified; model said established)" in trace
    assert ("C1: statement C1\n  status: unverified (settled by the rules: independent judgment disagrees: unverified;"
            " the ledger first said established)") in fake.bodies[5]["messages"][1]["content"]
    led = report["ledger"]
    assert led["items"][0] == {"id": "C1", "asserts": "fact", "claimed": "established", "status": "unverified",
                               "rule": "R-f", "independent": {"status": "unverified", "claimed": "unverified",
                                                              "rule": ""}}
    assert led["disagreements"] == 1 and led["written"] is True


def test_compare_rf_then_re():
    a, b = entry("A", strong_enough=True), entry("B", depends_on=["A"], strong_enough=True)
    c = entry("C", status=UNVERIFIED, support=())
    own = {"a": entry("A", status=UNVERIFIED, support=()), "b": entry("B", strong_enough=True),
           "c": entry("C", status=CONTRADICTED, against=("given",)), "d": entry("D", status=HYPOTHESIS)}
    entries = [a, b, c]
    disagree, added = compare(entries, own)
    assert (disagree, [e.id for e in added]) == (2, ["D"]) and entries[-1] is own["d"]
    assert [(e.id, e.status, e.rule) for e in (a, b, c)] == [
        ("A", UNVERIFIED, "R-f"), ("B", UNVERIFIED, "R-e"), ("C", UNVERIFIED, "")]  # C was already not settled
    assert a.why == "independent judgment disagrees: unverified"


@pytest.mark.anyio
async def test_a_missing_ledger_item_takes_its_independent_entry(cfg, fake):
    first = ledger(item("C1", "established", support=("given",)),
                   item("C2", "contradicted", "proof", support=("given",), strong=False))
    fake.scripts = [[content(DRAFT)], [content(first)], [content("sorry")], *AGREE, [content("written")]]
    answer, trace, report, _ = await run_independent(cfg, fake)
    assert answer == "written" and len(fake.requests) == 7  # draft, ledger, repair, 3 items, writer
    assert "still no entry for C3 (not yet judged)" in trace and "C3 judged independently only" in trace
    told = fake.bodies[6]["messages"][1]["content"]
    assert "C3: statement C3\n  status: contradicted\n  against (computation): e\n" in told
    assert "Not yet judged" not in told and report["ledger"]["missing"] == []
    assert report["ledger"]["items"][2] == {"id": "C3", "asserts": "computed", "claimed": "contradicted",
                                            "status": "contradicted", "rule": "", "independent": {
                                                "status": "contradicted", "claimed": "contradicted", "rule": ""}}


@pytest.mark.anyio
async def test_independent_calls_never_see_the_draft_or_the_ledger(cfg, fake):
    fake.scripts = [[content(SETTLED)], *AGREE]
    cfg.evidence.independent = True
    tools = "> calculate(expressions=[\"2*3\"])\n2*3 = 6"
    settled, _ = await settle_run(evidence(cfg, fake), tools=tools)
    assert settled.answer == DRAFT and len(fake.requests) == 4
    for n, (iid, text) in enumerate(listed_items(TASK, 3), 1):
        body = fake.bodies[n]
        system, user = (m["content"] for m in body["messages"])
        assert system == cfg.evidence.item_prompt.replace("{id}", iid).replace("{text}", text)
        assert user == f"Conversation:\nuser: {TASK}\n\nTool results:\n{tools}"
        assert DRAFT not in system + user and SETTLED not in system + user and "Draft answer" not in user
        assert "response_format" not in body and "chat_template_kwargs" not in body  # thinking on, no JSON mode
        assert body["temperature"] == cfg.model_backend.temperature  # the model's default request


@pytest.mark.anyio
@pytest.mark.parametrize("field, item_request", [
    ("thinking_budget_tokens", {}), ("", {}), ("thinking_budget_tokens", {"max_tokens": 6000}),
], ids=["budget-field", "no-field", "item-request-wins"])
async def test_independent_calls_have_room_after_the_thinking(cfg, fake, field, item_request):
    tb = cfg.reasoning_policy.thinking_budget
    tb.field, cfg.evidence.item_request, cfg.evidence.independent = field, item_request, True
    fake.scripts = [[content(SETTLED)], *AGREE]
    await settle_run(evidence(cfg, fake))
    room = tb.max_tokens + cfg.evidence.item_answer_tokens if field else cfg.model_backend.max_tokens  # 4096 + 1024
    want = item_request.get("max_tokens", room)  # without the field (the old setup): the model's max_tokens
    for body in fake.bodies[1:]:  # after the ledger call: one per item
        assert body["max_tokens"] == want and body.get("thinking_budget_tokens") == (tb.max_tokens if field else None)
    assert len(fake.bodies) == 4 and fake.bodies[0]["max_tokens"] == cfg.evidence.ledger_request["max_tokens"]


@pytest.mark.anyio
async def test_an_unreadable_or_failed_independent_reply_is_ignored(cfg, fake):
    fake.scripts = [[content(DRAFT)], [content(SETTLED)], [content("C1 looks fine to me.")], CONNECT_ERROR,
                    judged("C3", "maybe")]
    answer, trace, report, _ = await run_independent(cfg, fake)
    assert answer == DRAFT and len(fake.requests) == 5
    assert "C1: no readable independent judgment (no JSON object with a status); ignored" in trace
    assert "C2: no readable independent judgment (failed: backend unreachable" in trace
    led = report["ledger"]
    assert [i["independent"] for i in led["items"]] == [None, None, None] and led["disagreements"] == 0
    assert led["independent_calls"] == 3


@pytest.mark.anyio
async def test_an_item_unverified_in_the_ledger_gets_no_independent_call(cfg, fake):
    # R-f can only make an item unverified, so judging one that already is can change nothing: no call for C2
    first = ledger(item("C1", "established", support=("given",)), item("C2", "unverified"),
                   item("C3", "contradicted", "computed", against=("computation",)))
    fake.scripts = [[content(DRAFT)], [content(first)], AGREE[0], AGREE[2]]
    answer, trace, report, _ = await run_independent(cfg, fake)
    assert answer == DRAFT and len(fake.requests) == 4  # draft, ledger, C1 and C3; nothing changed, no writer
    assert ("- C2: unverified in the ledger already, which no independent judgment can change; the ledger's judgment"
            " stays\nIndependent judgment: 2 items, one call each\n") in trace
    assert [b["messages"][0]["content"].split(":")[0][-2:] for b in fake.bodies[2:]] == ["C1", "C3"]
    led = report["ledger"]
    assert led["independent_calls"] == 2 and [i["independent"] is None for i in led["items"]] == [False, True, False]


@pytest.mark.anyio
async def test_independent_cap_and_skipped_items(cfg, fake):
    cfg.evidence.independent_max_items = 1
    first = ledger(item("C1", "established", support=("given",)),
                   item("C3", "contradicted", "computed", against=("computation",)), skipped=[{"id": "C2"}])
    fake.scripts = [[content(DRAFT)], [content(first)], AGREE[0]]
    answer, trace, report, _ = await run_independent(cfg, fake)
    assert answer == DRAFT and len(fake.requests) == 3  # C2 is skipped, C3 is over the limit
    assert "Independent judgment: 1 items, one call each\n- C3: over the limit of 1; the ledger's judgment stays" in trace
    assert [i["independent"] is None for i in report["ledger"]["items"]] == [False, True]


@pytest.mark.anyio
async def test_independent_off_is_the_ledger_alone(cfg, fake):
    fake.scripts = [[content(DRAFT)], [content(V2)], [content("written")]]
    off_answer, off_trace, off_report, _ = await run(cfg, fake)
    off_bodies = fake.bodies
    fake.requests.clear()
    fake.scripts = [[content(DRAFT)], [content(V2)], *AGREE, [content("written")]]
    on_answer, on_trace, _, _ = await run_independent(cfg, fake)
    assert len(off_bodies) == 3 and fake.bodies[:2] == off_bodies[:2] and off_answer == on_answer == "written"
    assert "independent_calls" not in off_report["ledger"] and "independent" not in off_report["ledger"]["items"][0]
    section = on_trace[on_trace.index("Independent judgment"):on_trace.index("Evidence: C2")]
    assert "Independent judgment" not in off_trace and on_trace.replace(section, "") == off_trace


@pytest.mark.anyio
async def test_independent_ids_in_russian(cfg, fake):
    task = "Оцените утверждения:\nУ1) Партия весила 5 кг.\nУ2) Одна партия гарантирует выход 85 %.\nУ3) 2 × 3 = 7."
    draft = "У1 верно. У2 верно. У3 неверно."
    first = ledger(item("У1", "established", support=("given",)), item("У2", "established", support=("given",)),
                   item("У3", "contradicted", "computed", against=("computation",)))
    # У2's own judgment: a proof stem and evidence that can't give it → contradicted by R-b; the ledger said
    # established: the two differ, so У2 is not settled. The ids in the replies are misspelt: the item's id wins.
    fake.scripts = [[content(draft)], [content(first)], judged("Y1", "established", support=("given",)),
                    judged("y2", "established", statement="Одна партия гарантирует выход 85 %.", support=("given",),
                           strong=False),
                    judged("У3", "contradicted", "computed", against=("computation",)), [content("переписано")]]
    answer, trace, report, _ = await run_independent(cfg, fake, task)
    assert answer == "переписано" and fake.bodies[3]["messages"][0]["content"].startswith(
        "Judge one item of the user's last message, У2: Одна партия гарантирует выход 85 %.\n")
    assert "Evidence: У2 unverified (independent judgment disagrees: contradicted; model said established)" in trace
    led = report["ledger"]
    assert [i["id"] for i in led["items"]] == ["У1", "У2", "У3"] and led["disagreements"] == 1
    assert led["items"][1]["independent"] == {"status": "contradicted", "claimed": "established", "rule": "R-b"}


# The shape of user case 6 (LESSONS §4.13): claims as `Claim N — Title` headers with the text below, then the
# numbered audit tasks. The ledger and the independent check judge the claims; the tasks stay the draft's to-do list.
AUDIT = ("Act as an independent reviewer and audit the report.\nReport to audit\n"
         "Claim 1 — Sample composition\nThe sample holds 1.50 × 0.900 = 1.35 g of CaCO₃.\n"
         "Claim 2 — Limiting reagent\nSince 0.0300 mol > 0.01349 mol, HCl is in excess.\n"
         "Claim 3 — Yield\nThe yield is (0.01368 / 0.01349) × 100 = 101.4 %.\n"
         "Claim 4 — Conclusion\nThe sample is exactly 90.0 % CaCO₃.\n\nRequired audit\n"
         "1. Evaluate all four claims independently.\n2. Recalculate the mass of CaCO₃.\n"
         "3. Correct the pressure for water vapour.\n4. Explain recovery vs yield.\n5. Propose deterministic checks.")


@pytest.mark.anyio
async def test_audit_claim_headers_are_the_items_not_the_tasks(cfg, fake):
    claims = [f"Claim {n}" for n in (1, 2, 3, 4)]
    given = {"support": ("given",)}  # established on both sides: each claim gets its call, nothing changes
    first = ledger(*(item(c, "established", **given) for c in claims))
    fake.scripts = [[content("Claim 1 is true. …")], [content(first)],
                    *(judged(c, "established", **given) for c in claims)]
    answer, trace, report, _ = await run_independent(cfg, fake, AUDIT)
    assert answer == "Claim 1 is true. …" and len(fake.requests) == 6  # draft, ledger, one call per claim
    assert "Evidence ledger: 4 listed items" in trace and "Independent judgment: 4 items, one call each" in trace
    assert ("Items listed in the last message:\nClaim 1: Sample composition: The sample holds 1.50 × 0.900 = 1.35 g of "
            "CaCO₃.\nClaim 2: Limiting reagent: ") in fake.bodies[1]["messages"][1]["content"]
    for n, c in enumerate(claims, 2):
        assert fake.bodies[n]["messages"][0]["content"].startswith(f"Judge one item of the user's last message, {c}: ")
    assert "Evaluate all four" not in "".join(fake.bodies[n]["messages"][0]["content"] for n in (2, 3, 4, 5))
    assert [i["id"] for i in report["ledger"]["items"]] == claims


def test_parse_entry():
    listed = [("C1", "x"), ("C2", "the batch guarantees it")]
    reply = "Work: {a} and \\frac{1}{2}.\n```json\n" + json.dumps(
        {"id": "nonsense", "status": "Established", "for": [{"evidence": "e", "from": "given"}],
         "depends_on": ["c1"], "strong_enough": True}) + "\n```\nDone."
    e = parse_entry(reply, ("C2", "the batch guarantees it"), listed)
    assert (e.id, e.statement, e.status, e.claimed, e.depends_on, e.strong_enough) == (
        "C2", "the batch guarantees it", ESTABLISHED, ESTABLISHED, ["C1"], True)
    one = parse_entry(ledger(item("C9", "contradicted", against=("given",))), ("C1", "x"), listed)
    assert (one.id, one.status, one.statement) == ("C1", CONTRADICTED, "statement C9")  # a one-item ledger
    for bad in ("no json", '{"status": "maybe"}', '{"items": []}', '{"id": "C1"}', '{"status": "est'):
        assert parse_entry(bad, ("C1", "x"), listed) is None
