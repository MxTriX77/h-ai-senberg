"""When, where and how the model looks things up, read from recorded runs (eval-runner "Lookup audit").

    uv run python -m evals.lookups RUN [RUN ...] [--list missed|needless|empty]

A run id names a folder under ${DATA_DIR:-data}/evals (or give the folder's path), as for evals.report. Everything is
read from the item logs and the run's manifest: no model and no store. A lookup is a call the model made itself (stage
`tool`) of any tool but the calculator's (`calculate`, `compute`): `search_web` looks on the web, every other one in
the store. The verifier's re-searches (stage `research`) check claims; they are counted on their own. Three markdown
tables, one row per run and set (an item's category, or the set of an older item), then one per route group when the
logs carry the router's route:

- when: the answers, those whose labels expect a lookup and those they expect none (see `expected`), the science
  items whose facts the store lacks and how many of them searched it anyway (allowed, never needless), the answers
  with an own lookup, missed (a lookup was expected and none of its kind was made), needless (a lookup of a kind the
  item neither expects nor allows: a store lookup outside the science categories, the drift of `drift_auto`, counted
  next to it, or a web lookup where the web is not expected), own lookups per answer;
- where: own lookups in the store and on the web, and by tool;
- how: own lookups that returned nothing, those that repeat a query of the same answer, those whose results back a
  supported claim (see `issued`), the answers whose trace does not match their stage log, re-searches per answer and
  those that returned nothing.

A run without a stage log, or whose stage log holds no model call that wrote an answer (the checks replayed on
recorded answers), is named and skipped; answers that failed upstream are left out, as in the drift block. `--list`
prints the answers of one kind (missed, needless, or with an own lookup that returned nothing), one line each: its id,
its labels and route, the start of its question and its own queries with their numbers of results.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from evals.report import _f, _per_answer
from evals.route import SOURCES_EXPECTED, START_CHARS
from evals.run import read_logs, run_dir
from haisenberg.tools import CALC_TOOLS, SEARCH_WEB

STORE, WEB = "store", "web"  # where a lookup looks
STORE_SETS = ("S1", "S2")  # older sets whose loaders admit chemistry and physics items only: the store's subjects
ANSWERS = ("reasoner", "bare")  # the model calls that write an answer
LISTS = ("missed", "needless", "empty")
_CALL = re.compile(r"^> ([^\s(]+)\(.*\)(  \[re-search C\d+\])?$")  # a call's line in the trace (agent.py, verifier.py)
_RESULT = re.compile(r"^- \[(S\d+)\] ")  # a result line of a record, with its source id
SHOWN = " (shown above)"  # ends the line of a record an earlier result issued (tools.Knowledge)


def own_lookups(log: dict[str, Any]) -> list[dict[str, Any]]:
    """The lookups the model made itself: its stage records `tool` of any tool but the calculator's."""
    return [s for s in log["stages"] if s["stage"] == "tool" and s.get("tool") not in CALC_TOOLS]


def kind(record: dict[str, Any]) -> str:
    return WEB if record["tool"] == SEARCH_WEB else STORE


def expected(log: dict[str, Any], science: set[str], web: bool) -> tuple[set[str], set[str]] | None:
    """(the kinds of lookup, STORE and WEB, the item's labels expect; the kinds that are never needless on it, those
    included), or None when the labels do not say (an authored item of the older schema). An item of the general
    schema allows the store when its category is a science category (`science`: the model cannot know the store lacks
    a fact, and trying is wanted; elsewhere a store lookup is drift) and expects it when its `offline_base` also says
    the store holds the facts (`yes`, `likely`, `partial`, as the router is scored); it expects the web when the run
    offers `search_web` (`web`) and the facts are needed but not in the store (`offline_base` `no`). An older item
    expects the store in STORE_SETS."""
    if "category" not in log:
        return ({STORE}, {STORE}) if log["set"] in STORE_SETS else None
    want: set[str] = set()
    allowed = {STORE} if log["category"] in science else set()
    if allowed and log["offline_base"] in SOURCES_EXPECTED:
        want.add(STORE)
    if web and log["offline_base"] == "no":
        want.add(WEB)
    return want, want | allowed


def calls(trace: str) -> list[tuple[str, list[tuple[str, bool]]]]:
    """The model's own tool calls as the loop writes them into the reasoning trace (agent.py: a line `> name(args)`,
    then a line `- …` per result line): per call its tool and the source ids of its result lines, each with whether
    the call issued it (a record an earlier result issued keeps its id and its line ends in SHOWN). The verifier's
    re-searches (their line ends in `[re-search C<n>]`) are left out."""
    found: list[tuple[str, list[tuple[str, bool]]]] = []
    ids: list[tuple[str, bool]] | None = None
    for line in trace.splitlines():
        if m := _CALL.match(line):
            ids = None if m[2] else []
            if ids is not None:
                found.append((m[1], ids))
        elif ids is not None and line.startswith("- "):
            if m := _RESULT.match(line):
                ids.append((m[1], not line.endswith(SHOWN)))
        else:
            ids = None
    return found


def issued(log: dict[str, Any], own: list[dict[str, Any]]) -> list[set[str]] | None:
    """Per own lookup (`own`, in stage order) the source ids its result issued. tools.Sources numbers the records of
    an answer S1, S2, … in the order they are first returned, the model's lookups before the verifier's re-searches,
    and a record returned again keeps its id. A stage record holds only the number of results (repeats included), so
    the ids are read from the trace, where the loop writes them under the call, and the trace is checked against the
    stage log: its calls with results must be the stage log's calls with results, the same tools with the same
    numbers in the same order, and the ids they issue must be S1, S2, … in order, each repeat one issued before. None
    when any of that fails: the answer is not mapped, never guessed."""
    traced = [(name, ids) for name, ids in calls(log["reasoning"]) if ids]
    if [(name, len(ids)) for name, ids in traced] != [(r["tool"], r["results"]) for r in own if r.get("results")]:
        return None
    seen: list[str] = []
    for _, ids in traced:
        for sid, new in ids:
            if new and sid != f"S{len(seen) + 1}" or not new and sid not in seen:
                return None
            if new:
                seen.append(sid)
    results = iter(traced)
    return [{sid for sid, new in next(results)[1] if new} if r.get("results") else set() for r in own]


def _key(record: dict[str, Any]) -> tuple[str, str]:
    """A lookup's tool and arguments, ignoring case, spacing and the order of JSON keys: the same query twice."""
    text = record.get("arguments") or ""
    try:
        text = json.dumps(json.loads(text), ensure_ascii=False, sort_keys=True)
    except json.JSONDecodeError:
        pass  # cut at 300 characters, or not JSON: compared as written
    return record["tool"], " ".join(text.lower().split())


def _query(record: dict[str, Any]) -> str:
    """A lookup's query as the model wrote it (its arguments when they hold none)."""
    text = record.get("arguments") or ""
    try:
        args = json.loads(text)
    except json.JSONDecodeError:
        return text
    return args["query"] if isinstance(args, dict) and isinstance(args.get("query"), str) else text


def audit(log: dict[str, Any], science: set[str], web: bool) -> dict[str, Any]:
    """What one answer did: its own lookups and re-searches; whether it missed a lookup (one was expected and none of
    an expected kind was made) or made a needless one (of a kind its item neither expects nor allows; see
    `expected`); whether its item is of a science category whose facts the store lacks (`lacks`: a store lookup is
    allowed there, not expected) and whether it searched the store anyway; its lookups that repeat an earlier query
    of the answer; and `used`, how many of its own lookups issued an id that backs a supported claim: None when no
    claim stage ran, or when the answer is not mapped (`unmapped`, see `issued`)."""
    own = own_lookups(log)
    judged, made = expected(log, science, web), {kind(r) for r in own}
    want = judged[0] if judged else None
    lacks = "category" in log and log["category"] in science and log["offline_base"] not in SOURCES_EXPECTED
    keys = [_key(r) for r in own]
    checked = any(s["stage"] == "claims" for s in log["stages"])
    claims = (log.get("verification") or {}).get("claims") or []
    ids = issued(log, own) if checked else None
    backing = {i for c in claims if c["outcome"] == "supported" for i in c["ids"]}
    return {"expected": want, "own": own, "research": [s for s in log["stages"] if s["stage"] == "research"],
            "missed": bool(want) and not want & made, "needless": judged is not None and bool(made - judged[1]),
            "lacks": lacks, "lacks_looked": lacks and STORE in made,
            "drift": bool(log.get("drift_auto")), "repeats": len(keys) - len(set(keys)),
            "used": None if ids is None else sum(bool(i & backing) for i in ids), "unmapped": checked and ids is None}


def figures(audits: list[dict[str, Any]]) -> dict[str, Any]:
    """The tables' figures over the audits of a group of answers."""
    own = [r for a in audits for r in a["own"]]
    research = [r for a in audits for r in a["research"]]
    mapped = [a for a in audits if a["used"] is not None]
    return {"items": len(audits), "expected": sum(bool(a["expected"]) for a in audits),
            "not_expected": sum(a["expected"] == set() for a in audits),
            "with_lookup": sum(bool(a["own"]) for a in audits),
            **{k: sum(a[k] for a in audits)
               for k in ("lacks", "lacks_looked", "missed", "needless", "drift", "repeats", "unmapped")},
            "lookups": len(own), "web": sum(kind(r) == WEB for r in own), "tools": Counter(r["tool"] for r in own),
            "empty": sum(not r.get("results") for r in own),
            "used": sum(a["used"] for a in mapped), "used_of": sum(len(a["own"]) for a in mapped),
            "research": len(research), "research_empty": sum(not r.get("results") for r in research)}


def route_group(route: dict[str, Any] | None) -> str | None:
    """An answer's route group: None without a route; a fallback (the configured route, not the router's judgment);
    chat (no tool is offered); else by `sources` and `facts`."""
    if route is None:
        return None
    if route["fallback"] is not None:
        return "route: fallback"
    if route["request_type"] == "chat":
        return "route: chat"
    if route["sources"]:
        return "route: sources"
    return "route: facts, not sources" if route["facts"] else "route: no facts"


def read_run(folder: Path) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], str]:
    """(log, audit) of every answer of a run with a stage log, and the run's line; no answers when the run is skipped
    (its line says why). The science categories and the tools offered are the run's own (its manifest)."""
    if not (folder / "items").is_dir():
        raise ValueError(f"{folder}: not a run folder (no items/)")
    logs = [r for r in read_logs(folder) if "stages" in r]
    if not logs:
        return [], f"- {folder.name}: no stage log, skipped"
    if not any(s["stage"] in ANSWERS for r in logs for s in r["stages"]):
        return [], f"- {folder.name}: its stage log holds no answer of the model (the checks replayed), skipped"
    path = folder / "manifest.json"
    man = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    science = set((man.get("evals") or {}).get("science_categories") or [])
    tools = man.get("tools") or []
    ok = [r for r in logs if r["error"] is None]
    rows = [(r, audit(r, science, SEARCH_WEB in tools)) for r in ok]
    return rows, (f"- {folder.name}: {len(ok)} answers ({len(logs) - len(ok)} failed upstream, left out); tools"
                  f" offered: {', '.join(tools) or 'none'}; science categories: {', '.join(sorted(science)) or 'none'}")


def groups(rows: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[tuple[str, list[dict[str, Any]]]]:
    """(name, audits) per set, of all answers, then per route group the logs carry."""
    sets = sorted({r["set"] for r, _ in rows})
    routes = sorted({g for r, _ in rows if (g := route_group(r.get("route")))})
    return ([(s, [a for r, a in rows if r["set"] == s]) for s in sets] + [("all", [a for _, a in rows])]
            + [(g, [a for r, a in rows if route_group(r.get("route")) == g]) for g in routes])


def listing(run: str, rows: list[tuple[dict[str, Any], dict[str, Any]]], which: str) -> list[str]:
    """The answers of one kind (LISTS), one line each: id, labels and route group, the start of the question, and
    the own queries with their numbers of results."""
    pick = {"missed": lambda a: a["missed"], "needless": lambda a: a["needless"],
            "empty": lambda a: any(not r.get("results") for r in a["own"])}[which]
    chosen = [(r, a) for r, a in rows if pick(a)]
    lines = [f"{which} ({run}): {len(chosen)} of {len(rows)} answers"]
    for r, a in chosen:
        label = f"{r['category']}, offline_base {r['offline_base']}" if "category" in r else r["set"]
        route = f", {route_group(r['route'])}" if r.get("route") else ""
        start = " ".join(r["messages"][-1]["content"].split())[:START_CHARS]
        queries = "; ".join(f'{q["tool"]} "{_query(q)}" ({q.get("results", 0)})' for q in a["own"]) or "none"
        lines.append(f"  {r['id']}  {label}{route}  \"{start}\"  queries: {queries}")
    return lines


def report(runs: list[Path], listed: str | None = None) -> str:
    """One line per run, the three tables over the runs that are not skipped, and with `listed` the answers of that
    kind."""
    read = [(folder.name, *read_run(folder)) for folder in runs]
    when = ["When: the model's own lookups against the items' labels", "",
            "| run | set | answers | lookup expected | none expected | science, store lacks the facts: looked up"
            " | with an own lookup | missed | needless | of them drift | own lookups per answer |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    where = ["Where:", "", "| run | set | own lookups | in the store | on the web | by tool |",
             "|---|---|---|---|---|---|"]
    how = ["How:", "", "| run | set | own lookups | returned nothing | repeat a query of the answer"
           " | back a supported claim | answers not mapped | re-searches per answer"
           " | re-searches that returned nothing |", "|---|---|---|---|---|---|---|---|---|"]
    for run, rows, _ in read:
        for name, audits in groups(rows) if rows else []:
            f = figures(audits)
            n, k = f["items"], f["lookups"]
            when.append(f"| {run} | {name} | {n} | {f['expected']} | {f['not_expected']}"
                        f" | {_per_answer(f['lacks_looked'], f['lacks'])} | {_per_answer(f['with_lookup'], n)}"
                        f" | {f['missed']} | {f['needless']} | {f['drift']} | {_f(round(k / n, 2))} |")
            tools = ", ".join(f"{t} {c}" for t, c in f["tools"].most_common()) or "–"
            where.append(f"| {run} | {name} | {k} | {k - f['web']} | {f['web']} | {tools} |")
            how.append(f"| {run} | {name} | {k} | {_per_answer(f['empty'], k)} | {f['repeats']}"
                       f" | {_per_answer(f['used'], f['used_of'])} | {f['unmapped']}"
                       f" | {_f(round(f['research'] / n, 2))} | {_per_answer(f['research_empty'], f['research'])} |")
    blocks = [[line for *_, line in read]] + [t for t in (when, where, how) if len(t) > 4]
    if listed:
        blocks += [listing(run, rows, listed) for run, rows, _ in read if rows]
    return "\n\n".join("\n".join(b) for b in blocks) + "\n"


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="run ids (folders under ${DATA_DIR:-data}/evals) or run folders")
    parser.add_argument("--list", choices=LISTS, help="also print the answers of one kind: missed, needless, or with"
                                                      " an own lookup that returned nothing")
    args = parser.parse_args(argv)
    try:
        print(report([run_dir(r) for r in args.runs], args.list), end="")
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
