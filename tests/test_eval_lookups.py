"""The lookup audit of recorded runs (eval-runner "Lookup audit"): when the model looks up against the items' labels,
where (the store or the web) and how (empty results, repeated queries, results that back a supported claim), read
from hand-made item logs, without a model or a store."""

import json

from evals.lookups import audit, calls, figures, issued, main, own_lookups, report
from general_items import general_log, item
from test_eval_runs import item_log

TOOLS = ["search_knowledge", "lookup_compound", "lookup_constant", "calculate", "compute"]
SCIENCE = {"science", "procedure"}
ROUTE = {"request_type": "factual", "facts": True, "sources": True, "calculation": False, "fallback": None}
REASONER = {"stage": "reasoner", "kind": "model", "start_s": 0.0, "seconds": 1.0}
CLAIMS = {"stage": "claims", "kind": "check", "start_s": 2.0, "seconds": 0.01}


def call(tool, query, results, stage="tool"):
    return {"stage": stage, "kind": "tool", "start_s": 1.0, "seconds": 0.01, "tool": tool,
            "arguments": json.dumps({"query": query}), "results": results}


def web(query, results):
    """A web search the answer was offered: its record has the cache misses (tools.Knowledge.run_web)."""
    return call("search_web", query, results) | {"misses": 0}


def log(iid, *records, **over):
    """The log of a general item whose answer made one reasoner call and then these stage records; `offline_base`
    and `prompt` go to the item, every other keyword to the log."""
    it = item(iid, **{k: over.pop(k) for k in ("offline_base", "prompt") if k in over})
    return general_log(it, stages=[REASONER, *records], **over)


def write(folder, logs, tools=TOOLS, science=SCIENCE, layers=None):
    """A run folder with these logs and a manifest naming the tools offered, the science categories (none: no
    `evals`) and the layers."""
    (folder / "items").mkdir(parents=True)
    for r in logs:
        (folder / "items" / f"{r['id']}.json").write_text(json.dumps(r), encoding="utf-8")
    man = {"run_id": folder.name, "mode": "config", "tools": tools, **({"layers": layers} if layers else {}),
           **({"evals": {"science_categories": sorted(science)}} if science is not None else {})}
    (folder / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return folder


# --- when ----------------------------------------------------------------------------------------------


def test_missed_needless_and_empty_lookups(tmp_path):
    logs = [
        log("science-dev-001", offline_base="yes"),  # the store holds the facts and nothing was looked up
        log("science-dev-002", call("search_knowledge", "boiling point of ethanol", 2), offline_base="partial"),
        log("science-dev-003", call("lookup_constant", "tea brewing time", 0), offline_base="no"),  # not in the store
        log("science-dev-004", offline_base="n/a"),  # needs no outside facts: nothing expected, nothing looked up
        log("coding-dev-001", call("search_knowledge", "python sort", 0), call("search_knowledge", "Python  SORT", 0),
            drift_auto=True),
        log("math-dev-001", call("calculate", "2 * 3", 0)),  # the calculator is no lookup
        log("chat-dev-001", call("search_knowledge", "hello", 1), error="upstream down"),  # failed: left out
    ]
    rows = {r["id"]: audit(r, SCIENCE, False) for r in logs[:6]}
    assert rows["science-dev-001"]["missed"] and not rows["science-dev-001"]["needless"]
    assert rows["science-dev-002"]["expected"] == {"store"} and not rows["science-dev-002"]["missed"]
    lacking = rows["science-dev-003"]  # a science item: trying the store is allowed, never needless
    assert lacking["expected"] == set() and not (lacking["missed"] or lacking["needless"])
    assert lacking["lacks"] and lacking["lacks_looked"]
    assert rows["science-dev-004"]["lacks"] and not rows["science-dev-004"]["lacks_looked"]
    coding, math = rows["coding-dev-001"], rows["math-dev-001"]
    assert coding["needless"] and coding["drift"] and coding["repeats"] == 1  # the drift is needless
    assert not coding["lacks"] and math["own"] == [] and not (math["missed"] or math["needless"])
    f = figures(list(rows.values()))
    assert {k: f[k] for k in ("items", "expected", "not_expected", "lacks", "lacks_looked", "with_lookup", "missed",
                              "needless", "drift", "lookups", "empty", "repeats")} == {
        "items": 6, "expected": 2, "not_expected": 4, "lacks": 2, "lacks_looked": 1, "with_lookup": 3, "missed": 1,
        "needless": 1, "drift": 1, "lookups": 4, "empty": 3, "repeats": 1}
    text = report([write(tmp_path / "run-s", logs)])
    assert "- run-s: 6 answers; left out: 1 failed upstream; tools offered: search_knowledge," in text
    assert "| run-s | all | 6 | 2 | 4 | 1 of 2 | 3 of 6 | 1 | 1 | 1 | 0.67 |" in text
    assert "| run-s | science | 4 | 2 | 2 | 1 of 2 | 2 of 4 | 1 | 0 | 0 | 0.5 |" in text
    assert "| run-s | coding | 1 | 0 | 1 | – | 1 of 1 | 0 | 1 | 1 | 2 |" in text
    assert "| run-s | all | 4 | 4 | 0 | search_knowledge 3, lookup_constant 1 |" in text  # where
    assert "| run-s | all | 4 | 3 of 4 | 1 | – | – | 0 | 0 | – |" in text  # how: no claim stage, no re-search
    assert "| run-s | chat |" not in text


def test_the_web_is_expected_where_the_store_lacks_the_facts(tmp_path):
    logs = [log("facts-dev-001", web("longest river in Europe", 3), offline_base="no"),
            log("facts-dev-002", call("search_knowledge", "longest river", 0), offline_base="no", drift_auto=True),
            log("science-dev-001", web("ethanol", 2), offline_base="yes"),
            log("science-dev-002", call("search_knowledge", "tea brewing time", 0), offline_base="no")]
    rows = {r["id"]: audit(r, SCIENCE, True) for r in logs}
    assert rows["facts-dev-001"]["expected"] == {"web"}
    assert not (rows["facts-dev-001"]["missed"] or rows["facts-dev-001"]["needless"])
    assert rows["facts-dev-002"]["missed"] and rows["facts-dev-002"]["needless"]  # the store instead of the web
    assert rows["science-dev-001"]["missed"] and rows["science-dev-001"]["needless"]  # the web instead of the store
    assert rows["science-dev-002"]["missed"] and not rows["science-dev-002"]["needless"]  # trying the store is allowed
    assert audit(logs[0], SCIENCE, False)["expected"] == set()  # a run that does not offer the web expects none
    text = report([write(tmp_path / "run-w", logs, [*TOOLS[:3], "search_web", *TOOLS[3:]])])
    assert "| run-w | all | 4 | 4 | 0 | 1 of 1 | 4 of 4 | 3 | 2 | 1 | 1 |" in text
    assert "| run-w | all | 4 | 2 | 2 | search_web 2, search_knowledge 2 |" in text


def test_a_refused_web_search_is_no_lookup():
    refused = call("search_web", "longest river", 0)  # not offered: the store's tools refused it, no `misses`
    searched = web("longest river", 3)
    assert own_lookups(log("facts-dev-001", refused, searched, offline_base="no")) == [searched]
    alone = audit(log("facts-dev-002", refused, offline_base="no"), SCIENCE, False)
    assert alone["own"] == [] and not (alone["missed"] or alone["needless"])


def test_runs_and_logs_that_cannot_be_read(tmp_path, capsys):
    old = write(tmp_path / "run-old", [item_log("i1", {"A1": True})])
    replay = write(tmp_path / "run-replay", [log("science-dev-002", offline_base="yes")  # its own reason comes first
                                             | {"stages": [call("search_knowledge", "x", 0, "research")]}],
                   science=None)
    unset = write(tmp_path / "run-unset", [log("science-dev-001", offline_base="yes")], science=None)
    new = write(tmp_path / "run-new", [log("science-dev-001", offline_base="yes")])
    text = report([old, replay, unset, new])
    assert "- run-old: no stage log, skipped" in text and "| run-old |" not in text
    assert "- run-replay: its stage log holds no answer of the model (the checks replayed), skipped" in text
    assert "- run-unset: no evals.science_categories in its manifest, skipped" in text
    assert "| run-replay |" not in text and "| run-unset |" not in text
    assert "| run-new | all | 1 | 1 | 0 | – | 0 of 1 | 1 | 0 | 0 | 0 |" in text
    assert main([str(old)]) == 0
    out = capsys.readouterr().out
    assert "no stage log, skipped" in out and "| run |" not in out  # nothing to tabulate
    assert main([str(tmp_path / "no-such-run")]) == 1
    broken = log("science-dev-002", offline_base="yes")
    del broken["messages"]
    mixed = write(tmp_path / "run-b", [log("science-dev-001", offline_base="yes"), broken,
                                       item_log("i1", {"A1": True})], tools=[])
    (mixed / "items" / "zz-cut.json").write_text('{"id": "zz', encoding="utf-8")  # not JSON
    (mixed / "items" / "zz-list.json").write_text("[1, 2]", encoding="utf-8")  # JSON, but not an object
    text = report([mixed])
    assert ("- run-b: 1 answers; left out: 0 failed upstream, 1 without a stage log, 3 malformed; no tools offered:"
            " every expected lookup is missed; science categories: procedure, science") in text
    assert "| run-b | all | 1 | 1 | 0 | – | 0 of 1 | 1 | 0 | 0 | 0 |" in text


def test_a_routed_run_is_split_by_route(tmp_path):
    logs = [log("science-dev-001", call("search_knowledge", "ethanol", 1), offline_base="yes", route=ROUTE),
            log("science-dev-002", offline_base="yes", route=ROUTE | {"sources": False, "facts": False}),
            log("facts-dev-001", offline_base="no", route=ROUTE | {"sources": False}),
            log("chat-dev-001", route=ROUTE | {"request_type": "chat", "sources": False, "facts": False}),
            log("math-dev-001", route=ROUTE | {"fallback": "failed: 500"})]
    text = report([write(tmp_path / "run-r", logs)])
    assert "| run-r | route: sources | 1 | 1 | 0 | – | 1 of 1 | 0 | 0 | 0 | 1 |" in text
    assert "| run-r | route: no facts | 1 | 1 | 0 | – | 0 of 1 | 1 | 0 | 0 | 0 |" in text  # the router sent it away
    assert "| run-r | route: facts, not sources | 1 | 0 | 1 | – | 0 of 1 | 0 | 0 | 0 | 0 |" in text
    assert "| run-r | route: chat | 1 |" in text and "| run-r | route: fallback | 1 |" in text
    assert "| run-r | all | 5 | 2 | 3 | – | 1 of 5 | 1 | 0 | 0 | 0.2 |" in text
    recorded = report([write(tmp_path / "run-o", logs[:1], layers={"router": True, "route_apply": False})])
    assert "| run-o | route: sources (route recorded, not applied) | 1 |" in recorded
    unrouted = report([write(tmp_path / "run-u", [log("science-dev-001", offline_base="yes")])])
    assert "| run-u | all |" in unrouted and "route:" not in unrouted


# --- how ------------------------------------------------------------------------------------------------

TRACE = ("Let me look.\n\n\n> search_knowledge(query=\"ethanol\")\n- [S1] Ethanol\n- weak match, not used: Ether\n\n"
         "Again.\n\n\n> search_knowledge(query=\"ethanol boiling point\")\n- [S1] Ethanol (shown above)\n"
         "- [S2] Boiling point\n\n\nDraft answer:\nEthanol boils at 78 °C [S2].\n\nVerification: 2 claims\n\n"
         "> search_knowledge(query=\"Ethanol is a liquid.\")  [re-search C2]\n- [S3] Liquid\n- C2 judge: supports S3\n")
AGAIN = TRACE.replace("[re-search C2]\n- [S3] Liquid", "[re-search C1]\n- [S1] Ethanol (shown above)")  # found again


def mapped(claims, results=(1, 2), checked=True, trace=TRACE):
    """An answer with two own lookups (the second shows S1 again and issues S2) and a re-search (in TRACE: of C2, and
    it issues S3)."""
    return log("science-dev-001", call("search_knowledge", "ethanol", results[0]),
               call("search_knowledge", "ethanol boiling point", results[1]), *([CLAIMS] if checked else []),
               call("search_knowledge", "Ethanol is a liquid.", 1, "research"),
               offline_base="yes", reasoning=trace, verification={"claims": claims})


def test_an_id_belongs_to_the_lookup_that_issued_it(tmp_path):
    assert calls(TRACE) == [("search_knowledge", None, [("S1", True)]),
                            ("search_knowledge", None, [("S1", False), ("S2", True)]),
                            ("search_knowledge", 2, [("S3", True)])]  # the re-search of C2
    second = mapped([{"outcome": "supported", "ids": ["S2"]}, {"outcome": "supported", "ids": ["S3"]}])
    assert issued(second, own_lookups(second)) == [{"S1"}, {"S2"}]
    a = audit(second, SCIENCE, False)
    assert (a["used"], a["via_research"], a["supported"], a["unmapped"]) == (1, 1, 2, False)  # S3: C2's re-search
    first = audit(mapped([{"outcome": "supported", "ids": ["S1"]}, {"outcome": "unverified", "ids": []}]), SCIENCE,
                  False)
    assert first["used"] == 1  # S1, shown again by the second lookup, was issued by the first
    corrected = audit(mapped([{"outcome": "corrected", "ids": ["S2"]}, {"outcome": "unverified", "ids": []}]),
                      SCIENCE, False)
    assert corrected["used"] == 0  # only a supported claim counts
    wrong = mapped([{"outcome": "supported", "ids": ["S2"]}], results=(1, 3))
    assert issued(wrong, own_lookups(wrong)) is None  # the trace does not match the stage log: not mapped
    assert (audit(wrong, SCIENCE, False)["used"], audit(wrong, SCIENCE, False)["unmapped"]) == (None, True)
    unchecked = audit(mapped([], checked=False), SCIENCE, False)
    assert (unchecked["used"], unchecked["unmapped"]) == (None, False)  # no claim stage: nothing to back
    text = report([write(tmp_path / "run-m", [second])])
    assert "| run-m | all | 2 | 0 of 2 | 0 | 1 of 2 | 1 of 2 | 0 | 1 | 0 of 1 |" in text
    text = report([write(tmp_path / "run-x", [wrong])])
    assert "| run-x | all | 2 | 0 of 2 | 0 | – | – | 1 | 1 | 0 of 1 |" in text


def test_an_id_a_claims_own_re_search_found_again_is_the_verifiers(tmp_path):
    claims = [{"outcome": "supported", "ids": ["S1"]}, {"outcome": "unverified", "ids": []}]
    found = mapped(claims, trace=AGAIN)  # C1 was supported only after its re-search showed S1 again
    a = audit(found, SCIENCE, False)
    assert (a["used"], a["via_research"], a["supported"], a["unmapped"]) == (0, 1, 1, False)
    numbered = audit(mapped([{"n": 1, **claims[0]}, {"n": 2, **claims[1]}], trace=AGAIN), SCIENCE, False)
    assert (numbered["used"], numbered["via_research"]) == (0, 1)  # the same with the claims' own numbers
    other = audit(mapped([{"outcome": "unverified", "ids": []}, {"outcome": "supported", "ids": ["S1"]}], trace=AGAIN),
                  SCIENCE, False)
    assert (other["used"], other["via_research"]) == (1, 0)  # C2 cites it: C1's re-search does not take it away
    lost = audit(mapped(claims[:1], trace=AGAIN), SCIENCE, False)  # 1 claim in the report, 2 in the trace, no `n`
    assert (lost["used"], lost["unmapped"]) == (None, True)
    text = report([write(tmp_path / "run-v", [found])])
    assert "| run-v | all | 2 | 0 of 2 | 0 | 0 of 2 | 1 of 1 | 0 | 1 | 0 of 1 |" in text


def test_claims_judged_no_claim_keep_the_numbers_of_the_others():
    # The trace counts 3 claims before the judge; C1 was judged no claim, so the report holds C2 and C3, without `n`.
    trace = (TRACE.replace("Verification: 2 claims\n", "Verification: 3 claims\n- C1 judge: no_claim\n")
             .replace("[re-search C2]", "[re-search C3]"))
    claims = [{"outcome": "supported", "ids": ["S2"]}, {"outcome": "supported", "ids": ["S3"]}]
    a = audit(mapped(claims, trace=trace), SCIENCE, False)
    assert (a["used"], a["via_research"], a["supported"], a["unmapped"]) == (1, 1, 2, False)  # S3: C3's re-search
    unexplained = audit(mapped(claims, trace=trace.replace("- C1 judge: no_claim\n", "")), SCIENCE, False)
    assert (unexplained["used"], unexplained["unmapped"]) == (None, True)  # 3 claims, 2 in the report, none dropped


def test_ids_out_of_order_are_not_mapped():
    shuffled = mapped([{"outcome": "supported", "ids": ["S2"]}])
    shuffled["reasoning"] = TRACE.replace("- [S1] Ethanol\n", "- [S2] Ethanol\n", 1)  # S2 before S1
    assert issued(shuffled, own_lookups(shuffled)) is None
    repeat = mapped([{"outcome": "supported", "ids": ["S2"]}])
    repeat["reasoning"] = TRACE.replace("- [S1] Ethanol (shown above)", "- [S4] Ethanol (shown above)")
    assert issued(repeat, own_lookups(repeat)) is None  # a repeat of an id never issued


# --- the cases to read ------------------------------------------------------------------------------------


def test_list_prints_the_cases_to_read(tmp_path, capsys):
    logs = [log("science-dev-001", offline_base="yes", prompt="What is the boiling   point of ethanol?"),
            log("coding-dev-001", call("search_knowledge", "python sort", 0), drift_auto=True,
                prompt="Write a function that sorts a list."),
            log("science-dev-002", call("search_knowledge", "ethanol", 2), offline_base="yes", route=ROUTE)]
    folder = write(tmp_path / "run-l", logs)
    assert main([str(folder), "--list", "missed"]) == 0
    out = capsys.readouterr().out
    assert "missed (run-l): 1 of 3 answers" in out
    assert ('  science-dev-001  science, offline_base yes  "What is the boiling point of ethanol?"  queries: none'
            in out)
    empty = report([folder], "empty").split("empty (run-l): 1 of 3 answers\n")[1]
    assert empty.startswith('  coding-dev-001  coding, offline_base n/a  "Write a function that sorts a list."'
                            '  queries: search_knowledge "python sort" (0)')
    assert "science-dev-002" not in empty
    assert "needless (run-l): 1 of 3 answers\n  coding-dev-001" in report([folder], "needless")
