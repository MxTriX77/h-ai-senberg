"""The router in the eval tools (eval-runner "Route in the item log", "Router scoring"; app-config "Routing
section"): its two layers, the route in the item log, and `evals.route`, which scores the router alone."""

import json
import shutil

import httpx
import pytest
import yaml

import evals.route as route
import evals.run as run
from conftest import REPO, UNAVAILABLE, content
from evals import layers
from evals.bare import Bare
from evals.run import load_modes, prepare, read_logs, run_eval, run_one
from general_items import item, ready, write_items
from haisenberg.agent import Agent
from haisenberg.config import load_config
from haisenberg.tools import Knowledge
from test_eval_layers import ENV, TURNS, bare_body, no_backend

FACTUAL = '{"request_type": "factual", "facts": true, "sources": false, "calculation": false}'
ROUTE = {"request_type": "factual", "facts": True, "sources": False, "calculation": False, "fallback": None}


@pytest.fixture
def shipped(tmp_path, built_store, monkeypatch):
    """The shipped config as an eval run loads it, with the fixture store as its knowledge store."""
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    dest = tmp_path / "config" / "config.yaml"
    dest.parent.mkdir(parents=True)
    shutil.copy(REPO / "config" / "config.yaml", dest)
    cfg = load_config(dest)
    cfg.model_backend.wait_s = 0
    cfg.retrieval.stores["encyclopedia"].path = built_store
    cfg.verifier.checkers = []
    return cfg


# --- the layers --------------------------------------------------------------------------------------


def test_the_router_layers_come_first_and_ship_off(shipped):
    reg = layers.registry(shipped)
    assert [layer.name for layer in reg[:2]] == ["router", "route_apply"]
    assert (reg[0].switch, reg[1].switch, reg[1].needs) == ("routing.enabled", "routing.apply", (("router",),))
    state = layers.switches(shipped)
    assert state["router"] is False and state["route_apply"] is False
    row = {line.split()[0]: line.split() for line in layers.table(shipped).splitlines()[1:]}
    assert row["router"][1] == "off" and row["route_apply"][1:4] == ["off", "routing.apply", "router"]


def test_route_apply_needs_the_router(shipped):
    for base in (layers.CONFIG, layers.BARE):
        with pytest.raises(ValueError, match="route_apply needs router"):
            layers.apply_arm(shipped, base, plus=["route_apply"])
    assert shipped.routing.enabled is False and shipped.routing.apply is False  # a refused arm changes nothing
    name, _ = layers.apply_arm(shipped, layers.CONFIG, plus=["router", "route_apply"])
    assert name == "config-plus-router+route_apply" and shipped.routing.enabled and shipped.routing.apply
    assert layers.effective(shipped, Knowledge.open(shipped))["route_apply"]


@pytest.mark.anyio
async def test_bare_plus_router_is_the_router_call_and_the_bare_request(shipped, fake):
    prepare(shipped, load_modes(), "bare")
    q = ready(item("facts-dev-001", turns=TURNS, prompt="And Kilimanjaro?"))
    bare, bare_log = await bare_body(shipped, fake, q, [content("5,895 m.")])
    mode, _ = prepare(shipped, load_modes(), "bare", plus=["router"])
    k = Knowledge.open(shipped)
    assert mode == "bare-plus-router" and layers.runtime_problems(shipped, k) == []
    fake.scripts = [[content(FACTUAL)], [content("5,895 m.")]]
    log = await run_one(Agent(shipped, fake.client(shipped.model_backend), k), q, mode, shipped.evals)
    router_call, reasoner = fake.bodies[1:]
    assert reasoner == bare and len(fake.requests) == 3  # the router call, then exactly the bare request
    assert router_call["messages"][1]["content"].endswith("Last message:\nAnd Kilimanjaro?\n")
    assert "tools" not in router_call and router_call["max_tokens"] == shipped.routing.request["max_tokens"]
    assert log["answer"] == bare_log["answer"] and log["route"] == ROUTE
    assert [s["stage"] for s in log["stages"]] == ["router", "reasoner"]


# --- the item log ------------------------------------------------------------------------------------


@pytest.mark.anyio
async def test_the_item_log_holds_the_route(shipped, fake, tmp_path):
    q = ready(item("facts-dev-001", prompt="When was the Eiffel Tower built?"))
    k = Knowledge.open(shipped)
    shipped.routing.enabled = True
    fake.scripts, fake.chunks = [[content(FACTUAL)]], [content("In 1889.")]
    await run_eval(Agent(shipped, fake.client(shipped.model_backend), k), [q], tmp_path / "on", settings=shipped.evals)
    log = read_logs(tmp_path / "on")[0]
    assert log["route"] == ROUTE
    assert [(s["stage"], s["kind"]) for s in log["stages"]][:2] == [("router", "model"), ("reasoner", "model")]
    shipped.routing.enabled = False
    await run_eval(Agent(shipped, fake.client(shipped.model_backend), k), [q], tmp_path / "off", settings=shipped.evals)
    off = read_logs(tmp_path / "off")[0]
    assert off["route"] is None and "router" not in [s["stage"] for s in off["stages"]]
    await run_eval(Bare(shipped, fake.client(shipped.model_backend)), [q], tmp_path / "bare", "bare")
    assert read_logs(tmp_path / "bare")[0]["route"] is None


# --- router scoring: the report ----------------------------------------------------------------------


def record(iid, request_type, facts, sources, calculation, fallback=None, seconds=0.5):
    return {"id": iid, "route": {"request_type": request_type, "facts": facts, "sources": sources,
                                 "calculation": calculation, "fallback": fallback},
            "seconds": seconds, "prompt_tokens": 600, "completion_tokens": 30}


def test_the_report_scores_against_the_labels():
    items = [ready(item("science-dev-001", request_type="factual", offline_base="yes",
                        prompt="What is the boiling point of ethanol at sea level?")),
             ready(item("conversation-dev-001", request_type="chat", offline_base="n/a", prompt="Hi there!")),
             ready(item("reasoning-dev-001")), ready(item("reasoning-dev-002"))]  # analytic, offline_base n/a
    records = [record("science-dev-001", "factual", True, False, False),
               record("conversation-dev-001", "chat", False, False, False, seconds=0.3),
               record("reasoning-dev-001", "analytic", False, False, True, seconds=1.0),
               record("reasoning-dev-002", "audit", True, True, True, "no JSON object", seconds=9.0)]  # a failure
    text = route.report(records, items, ["science", "procedure"])
    lines = text.splitlines()
    assert lines[:6] == ["router: 4 items, 3 scored", "fallbacks: 1", "  no JSON object: 1",
                         "seconds per call: median 0.50, p90 1.00", "median prompt tokens: 600",
                         "median completion tokens: 30"]  # the fallback's 9 s are not the router's seconds
    assert "request_type: 3/3 (100.0 %) agree" in lines
    table = lines[lines.index("request_type: 3/3 (100.0 %) agree") + 1:][:5]
    assert table[0].split() == ["label", "\\", "route", "chat", "factual", "analytic", "audit"]
    assert [row.split() for row in table[1:]] == [["chat", "1", "0", "0", "0"], ["factual", "0", "1", "0", "0"],
                                                  ["analytic", "0", "0", "1", "0"], ["audit", "0", "0", "0", "0"]]
    assert "sources (category): 2/3 (66.7 %) agree" in lines and "sources (offline_base): 2/3 (66.7 %) agree" in lines
    assert "facts (offline_base): 3/3 (100.0 %) agree" in lines
    assert "science items routed to sources: false: 1/1 (100.0 %)" in lines
    assert "calculation: true, per category: conversation 0/1 (0.0 %), reasoning 1/1 (100.0 %), science 0/1 (0.0 %)" \
        in lines
    assert "disagreements: 1 items" in lines
    wrong = lines[lines.index("disagreements: 1 items") + 1:]
    assert wrong[0].startswith("  science-dev-001  label: science, factual, offline_base yes  route: factual, facts yes,"
                               " sources no, calculation no  differs: sources (category); sources (offline_base)")
    assert wrong[0].endswith('"What is the boiling point of ethanol at sea level?"') and len(wrong) == 1
    # general items alone report as before the older sets could be scored: no line more, none changed, the store's
    # domains read for none of them
    assert len(lines) == 19 and not any("labelled" in line or "(domain)" in line or "per set" in line for line in lines)
    assert route.report(records, items, ["science", "procedure"], ["chemistry", "physics"]) == text


def test_a_report_of_fallbacks_only():
    records = [record("reasoning-dev-001", "audit", True, True, True, "failed: x")]
    assert route.report(records, [ready(item("reasoning-dev-001"))], ["science"]).splitlines() == [
        "router: 1 items, 0 scored", "fallbacks: 1", "  failed: x: 1"]


def test_half_is_fixed_by_the_id():
    ids = [f"x-dev-{n:03}" for n in range(40)]
    assert [route.half(i) for i in ids] == [route.half(i) for i in ids] and set(map(route.half, ids)) == {"a", "b"}


# --- router scoring: the older sets (S1, S2, authored) -----------------------------------------------


TARGET = "Finish with exactly this line:\nA1: <answer>"
S1 = {"sources": {"codata": "CODATA 2022"}, "answer_target": TARGET,
      "questions": [{"id": "codata-01", "domain": "physics", "source": "codata",
                     "question": "What is the speed of light in vacuum in m/s?",
                     "answer": {"number": 299792458, "rel_tol": 0.0001}},
                    {"id": "codata-04", "domain": "chemistry", "source": "codata",
                     "question": "What is the value of the Avogadro constant?",
                     "answer": {"number": 6.02214076e23, "rel_tol": 0.001}}]}


def authored(iid, **over):
    """One authored item (testing/item-format.md) of an S5 batch; keywords replace fields."""
    return {"id": iid, "set": "S5", "split": "dev", "domain": "physics", "lang": "en", "format": "descriptive",
            "defect_tags": [], "turns": [], "prompt": "Explain why the sky is blue.", "key": {}} | over


def problem(pid, **over):
    """One S2 reasoning problem (evals/reasoning.yaml); keywords replace fields."""
    return {"id": pid, "domain": "chemistry", "topic": "stoichiometry", "lang": "en",
            "question": "10.0 g of hydrogen burns in excess oxygen. What mass of water forms?\nA1: <mass in g>",
            "parts": [{"label": "A1", "number": 89.4, "rel_tol": 0.01}]} | over


def test_an_s1_question_is_factual_and_expects_the_sources_of_its_domain(tmp_path):
    path = tmp_path / "questions.yaml"
    path.write_text(yaml.safe_dump(S1), encoding="utf-8")
    light, avogadro = route.load([path])
    assert light["question"] == f"What is the speed of light in vacuum in m/s?\n\n{TARGET}"  # as an eval run sends it
    assert (light["set"], light["request_type"], light["offline_base"], light["lang"]) == ("S1", "factual", "yes", "en")
    records = [record("codata-01", "factual", True, True, False), record("codata-04", "factual", True, False, False)]
    lines = route.report(records, [light, avogadro], ["science"], ["physics"]).splitlines()  # a store of physics
    assert "request_type: 2/2 (100.0 %) agree" in lines
    # chemistry is not the store's here: a domain grounds only the true side, so that question has no label
    assert "sources (domain): 1/1 (100.0 %) agree (1 of 2 items labelled)" in lines
    assert "sources (offline_base): 1/2 (50.0 %) agree" in lines
    assert "facts (offline_base): 2/2 (100.0 %) agree" in lines
    assert "science items routed to sources: false (S1): 0/1 (0.0 %)" in lines
    assert "calculation: true, per set: S1 0/2 (0.0 %)" in lines
    assert not any(line.startswith(("sources (category)", "science items routed to sources: false:",
                                    "calculation: true, per category")) for line in lines)  # no general item
    wrong = lines[lines.index("disagreements: 1 items") + 1:]
    assert len(wrong) == 1 and wrong[0].startswith(
        "  codata-04  label: S1 chemistry, factual, offline_base yes  route: factual, facts yes, sources no,"
        " calculation no  differs: sources (offline_base)  \"What is the value of the Avogadro constant?")
    lines = route.report(records, [light, avogadro], ["science"], ["chemistry", "physics"]).splitlines()
    assert "sources (domain): 1/2 (50.0 %) agree" in lines
    assert "science items routed to sources: false (S1): 1/2 (50.0 %)" in lines


def test_an_ambiguous_format_has_no_request_type_label(tmp_path):
    batch = write_items(tmp_path / "c99" / "s5.yaml", authored("c99-s5-01"),
                        authored("c99-s3-01", set="S3", format="audit", domain="finance", prompt="Check this budget."))
    described, audit = route.load([batch.parent])
    assert (described["request_type"], audit["request_type"]) == (None, "audit")
    assert described["offline_base"] is None and audit["offline_base"] is None  # grounded for S1 only
    records = [record("c99-s5-01", "analytic", True, True, False), record("c99-s3-01", "audit", False, False, True)]
    lines = route.report(records, [described, audit], ["science"], ["chemistry", "physics"]).splitlines()
    assert "request_type: 1/1 (100.0 %) agree (1 of 2 items labelled)" in lines
    table = lines[lines.index("request_type: 1/1 (100.0 %) agree (1 of 2 items labelled)") + 1:][:5]
    assert [row.split()[1:] for row in table[1:]] == [["0", "0", "0", "0"]] * 3 + [["0", "0", "0", "1"]]
    # physics expects the sources; finance, not a store domain, grounds no label (a domain is a topic tag)
    assert "sources (domain): 1/1 (100.0 %) agree (1 of 2 items labelled)" in lines
    assert not any("offline_base" in line for line in lines)  # no item carries the label: no reading, no line
    assert "science items routed to sources: false (S3): 0/0" in lines
    assert "science items routed to sources: false (S5): 0/1 (0.0 %)" in lines
    assert "calculation: true, per set: S3 1/1 (100.0 %), S5 0/1 (0.0 %)" in lines
    assert "disagreements: 0 items" in lines


def test_load_refuses_a_file_without_eval_items(tmp_path):
    for name, text in (("list.yaml", "- a\n- b\n"), ("blank.yaml", ""), ("none.yaml", "items: []\n"),
                       ("other.yaml", "notes: nothing to score\n")):
        (tmp_path / name).write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="no eval items"):
            route.load([tmp_path / name])


# --- router scoring: the command ---------------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, built_store, fake, monkeypatch):
    """`evals.route.main` against the fake upstream: a temp config and data folder with the fixture store."""
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "no-models"))  # never hash a real model file for a manifest
    config = tmp_path / "project" / "config" / "config.yaml"
    config.parent.mkdir(parents=True)
    shutil.copy(REPO / "config" / "config.yaml", config)
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(built_store, data / "encyclopedia_fts.db")
    monkeypatch.setenv("HAISENBERG_CONFIG", str(config))
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setattr(run, "NVIDIA_SMI", ["no-such-nvidia-smi-here"])
    monkeypatch.setattr(httpx, "get", no_backend)

    def client(backend):
        backend.wait_s = 0
        return fake.client(backend)

    monkeypatch.setattr(route, "LLMClient", client)
    items = write_items(tmp_path / "items" / "general.yaml",
                        item("science-dev-001", request_type="factual", offline_base="yes", prompt="Ethanol bp?"),
                        item("conversation-dev-001", request_type="chat", turns=TURNS, prompt="Thanks!"),
                        *(item(f"reasoning-dev-{n:03}") for n in range(2, 9)))
    return data / "evals", items, config


USAGE = {"choices": [], "usage": {"prompt_tokens": 640, "completion_tokens": 28}}


def report_of(out):
    return out[out.index("router: "):]


def test_scoring_run_records_and_resumes(cli, fake, capsys):
    runs, items, config = cli
    fake.chunks = [content(FACTUAL), USAGE]
    assert route.main(["--run-id", "r1", "--items", str(items), "--ids", "science-dev-001,conversation-dev-001"]) == 0
    first = report_of(capsys.readouterr().out)
    assert len(fake.requests) == 2 and all("tools" not in b for b in fake.bodies)
    assert all(b["stream_options"] == {"include_usage": True} for b in fake.bodies)  # evals.request: token counts
    assert "Subject areas: chemistry, physics." in fake.bodies[0]["messages"][0]["content"]  # {sources} from the store
    assert fake.bodies[1]["messages"][1]["content"].startswith("Earlier turns:\nuser: Aconcagua?\n\nassistant: About")
    man = json.loads((runs / "r1" / "manifest.json").read_text(encoding="utf-8"))
    assert man["mode"] == "route" and man["layers"]["router"] is True and man["layers"]["route_apply"] is False
    rec = json.loads((runs / "r1" / "items" / "science-dev-001.json").read_text(encoding="utf-8"))
    assert rec["id"] == "science-dev-001" and rec["route"] == ROUTE and rec["seconds"] >= 0
    assert (rec["prompt_tokens"], rec["completion_tokens"]) == (640, 28)
    assert "science items routed to sources: false: 1/1 (100.0 %)" in first
    assert route.main(["--run-id", "r1", "--items", str(items), "--ids", "science-dev-001,conversation-dev-001"]) == 0
    out = capsys.readouterr().out
    assert len(fake.requests) == 2 and "2 items already done" in out and report_of(out) == first  # no call made
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["routing"]["prompt"] = "Sort the message. Sources:\n{sources}\nReply with JSON."
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert route.main(["--run-id", "r1", "--items", str(items), "--ids", "science-dev-001"]) == 1
    assert "differs from its manifest in config_sha256" in capsys.readouterr().err and len(fake.requests) == 2


def test_scoring_halves_are_fixed_and_disjoint(cli, fake):
    runs, items, _ = cli
    fake.chunks = [content(FACTUAL)]
    picked = {}
    for run_id, which in (("a1", "a"), ("a2", "a"), ("b1", "b")):
        assert route.main(["--run-id", run_id, "--items", str(items), "--half", which]) == 0
        picked[run_id] = {p.stem for p in (runs / run_id / "items").glob("*.json")}
    every = {it["id"] for it in yaml.safe_load(items.read_text(encoding="utf-8"))["items"]}
    assert picked["a1"] == picked["a2"] and picked["a1"] and picked["b1"]
    assert not picked["a1"] & picked["b1"] and picked["a1"] | picked["b1"] == every
    assert all(route.half(i) == "a" for i in picked["a1"])


def test_a_limit_samples_inside_the_half(cli, fake):
    runs, items, _ = cli
    fake.chunks = [content(FACTUAL)]
    every = {it["id"] for it in yaml.safe_load(items.read_text(encoding="utf-8"))["items"]}
    half_a = {i for i in every if route.half(i) == "a"}
    assert 1 < len(half_a) < len(every)
    assert route.main(["--run-id", "l1", "--items", str(items), "--half", "a", "--limit", str(len(half_a))]) == 0
    assert {p.stem for p in (runs / "l1" / "items").glob("*.json")} == half_a  # the whole half, not a share of it
    assert route.main(["--run-id", "l2", "--items", str(items), "--half", "a", "--limit", "1"]) == 0
    assert {p.stem for p in (runs / "l2" / "items").glob("*.json")} <= half_a


def test_a_failed_call_leaves_no_record_and_runs_again(cli, fake, capsys):
    runs, items, _ = cli
    two = ["--run-id", "f1", "--items", str(items), "--ids", "science-dev-001,conversation-dev-001"]
    fake.scripts = [[content(FACTUAL)], UNAVAILABLE]  # the second call fails upstream (503, no waiting)
    assert route.main(two) == 1
    out = capsys.readouterr().out
    assert "conversation-dev-001     call failed: Loading model (no record)" in out
    assert report_of(out).startswith("router: 1 items, 1 scored\n")  # the report of the items that have a record
    assert out.rstrip().endswith("1 router calls failed upstream and have no record: run again with the same --run-id")
    assert sorted(p.stem for p in (runs / "f1" / "items").glob("*.json")) == ["science-dev-001"]
    fake.chunks = [content("Chat, I think.")]  # an unreadable reply is the router's result: a record
    assert route.main(two) == 0
    out = capsys.readouterr().out
    assert "1 items already done" in out and len(fake.requests) == 3 and "router: 2 items, 1 scored" in out
    rec = json.loads((runs / "f1" / "items" / "conversation-dev-001.json").read_text(encoding="utf-8"))
    assert rec["route"]["fallback"] == "no JSON object" and rec["route"]["request_type"] == "audit"


def test_the_routing_switches_are_not_the_runs_identity(cli, fake, monkeypatch):
    runs, items, _ = cli
    fake.chunks = [content(FACTUAL)]
    one = ["--run-id", "s1", "--items", str(items), "--ids", "science-dev-001"]
    assert route.main(one) == 0
    monkeypatch.setenv("ROUTING", "true")
    monkeypatch.setenv("ROUTE_APPLY", "true")
    assert route.main(one) == 0 and len(fake.requests) == 1  # resumed: nothing to call again


def test_ids_and_half_do_not_combine(cli, fake, capsys):
    _, items, _ = cli
    with pytest.raises(SystemExit):
        route.main(["--run-id", "h1", "--items", str(items), "--ids", "science-dev-001", "--half", "a"])
    assert "--ids and --half do not combine" in capsys.readouterr().err and not fake.requests


def test_scoring_refuses_a_file_of_no_eval_schema(cli, fake, tmp_path, capsys):
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump({"items": [{"id": "x-01", "prompt": "x"}]}), encoding="utf-8")
    assert route.main(["--run-id", "x1", "--items", str(other)]) == 1
    assert "item x-01: needs set S3|S4|S5|S6|U" in capsys.readouterr().err and not fake.requests


def test_older_sets_are_scored_and_holdout_and_monitor_items_left_out(cli, fake, tmp_path, capsys):
    runs, _, _ = cli
    batch = write_items(tmp_path / "b01" / "s3.yaml", authored("b01-s3-01", set="S3", format="audit"),
                        authored("b01-s3-02", set="S3", format="audit", split="holdout"),
                        authored("b01-u-01", set="U", format="audit", split="monitor"))
    problems = tmp_path / "reasoning.yaml"
    problems.write_text(yaml.safe_dump({"problems": [problem("r-1"), problem("r-2", holdout=True)]}), encoding="utf-8")
    fake.chunks = [content(FACTUAL)]
    assert route.main(["--run-id", "o1", "--items", str(batch.parent), "--items", str(problems)]) == 0
    out = capsys.readouterr().out
    assert "3 held-out or monitor items left out (never router tuning material)" in out
    assert sorted(p.stem for p in (runs / "o1" / "items").glob("*.json")) == ["b01-s3-01", "r-1"]
    assert len(fake.requests) == 2  # no call for an item left out
    assert fake.bodies[1]["messages"][1]["content"].endswith(f"Last message:\n{problem('r-1')['question']}\n")
    assert "science items routed to sources: false (S2): 1/1 (100.0 %)" in out  # the store holds chemistry
    assert "science items routed to sources: false (S3): 1/1 (100.0 %)" in out  # and physics
    # the S2 problem's rate is shown, but it carries no sources label: the reading holds the S3 item alone
    assert "sources (domain): 0/1 (0.0 %) agree (1 of 2 items labelled)" in out
    assert route.main(["--run-id", "o2", "--items", str(batch.parent), "--items", str(problems),
                       "--category", "chemistry"]) == 0  # an older item's category is its domain
    assert [p.stem for p in (runs / "o2" / "items").glob("*.json")] == ["r-1"]
