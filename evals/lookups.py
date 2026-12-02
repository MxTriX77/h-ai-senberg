"""When, where and how the model looks things up, read from recorded runs (eval-runner "Lookup audit").

    uv run python -m evals.lookups RUN [RUN ...] [--list missed|needless|empty]

A run id names a folder under ${DATA_DIR:-data}/evals (or give the folder's path), as for evals.report. Everything is
read from the item logs and the run's manifest: no model and no store. A lookup is a call the model made itself (stage
`tool`) of any tool but the calculator's (`calculate`, `compute`) and not a web search the answer was not offered:
`search_web` looks on the web, every other one in the store. The verifier's re-searches (stage `research`) check
claims; they are counted on their own. Three markdown tables, one row per run and set (an item's category, or the set
of an older item), then one per route group when the logs carry the router's route:

- when: the answers, those whose labels expect a lookup and those they expect none (see `expected`), the science
  items whose `offline_base` is `no` or `n/a` and how many of them searched the store anyway (allowed, never
  needless), the answers with an own lookup, missed (a lookup was expected and none of its kind was made), needless
  (a lookup of a kind the item neither expects nor allows: a store lookup outside the science categories, the drift
  of `drift_auto`, counted next to it, or a web lookup where the web is not expected), own lookups per answer;
- where: own lookups in the store and on the web, and by tool;
- how: own lookups that returned nothing, those that repeat a query of the same answer, those whose results back a
  supported claim (see `issued` and `backing`), the supported claims backed via their own re-search, the answers whose
  trace does not match their stage log, re-searches per answer and those that returned nothing.

A run without a stage log, whose manifest has no `evals.science_categories`, or whose stage log holds no model call
that wrote an answer (the checks replayed on recorded answers), is named and skipped. Answers that failed upstream,
logs without a stage log in a run that has one, and logs that cannot be read are left out and counted in the run's
line. `--list` prints the answers of one kind (missed, needless, or with an own lookup that returned nothing), one
line each: its id, its labels and route, the start of its question and its own queries with their numbers of results.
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
from evals.run import run_dir
from haisenberg.tools import CALC_TOOLS, SEARCH_WEB

STORE, WEB = "store", "web"  # where a lookup looks
STORE_SETS = ("S1", "S2")  # older sets whose loaders admit chemistry and physics items only: the store's subjects
ANSWERS = ("reasoner", "bare")  # the model calls that write an answer
LISTS = ("missed", "needless", "empty")
UNAPPLIED = " (route recorded, not applied)"  # a route group's suffix in a run with the layer route_apply off
# A call's line in the trace (agent.py), or a re-search's with the claim it checks (verifier.py).
_CALL = re.compile(r"^> ([^\s(]+)\(.*\)(?:  \[re-search C(\d+)\])?$")
_RESULT = re.compile(r"^- \[(S\d+)\] ")  # a result line of a record, with its source id
_CLAIMS = re.compile(r"^Verification: (\d+) claims$", re.M)  # the number of claims the draft was split into
_NO_CLAIM = re.compile(r"^- C(\d+) judge: no_claim\b", re.M)  # a claim the judge found no claim: not in the report
SHOWN = " (shown above)"  # ends the line of a record an earlier result issued (tools.Knowledge)


def own_lookups(log: dict[str, Any]) -> list[dict[str, Any]]:
    """The lookups the model made itself: its stage records `tool` of any tool but the calculator's, without the web
    searches the answer was not offered (the loop hands those to the store's tools, which refuse them as an unknown
    tool: their record, unlike a web search's, has no `misses`)."""
    return [s for s in log["stages"] if s["stage"] == "tool" and s.get("tool") not in CALC_TOOLS
            and not (s.get("tool") == SEARCH_WEB and "misses" not in s)]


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


def calls(trace: str) -> list[tuple[str, int | None, list[tuple[str, bool]]]]:
    """The tool calls as the loop and the verifier write them into the reasoning trace (agent.py: a line
    `> name(args)`, then a line `- …` per result line; a re-search's line ends in `[re-search C<n>]`): per call its
    tool, the number of the claim it re-searches (None for a call of the model), and the source ids of its result
    lines, each with whether the call issued it (a record an earlier result issued keeps its id and its line ends in
    SHOWN)."""
    found: list[tuple[str, int | None, list[tuple[str, bool]]]] = []
    ids: list[tuple[str, bool]] | None = None
    for line in trace.splitlines():
        if m := _CALL.match(line):
            ids = []
            found.append((m[1], int(m[2]) if m[2] else None, ids))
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
    stage log: its calls of the model with results must be the stage log's calls with results, the same tools with
    the same numbers in the same order, and the ids they issue must be S1, S2, … in order, each repeat one issued
    before. None when any of that fails: the answer is not mapped, never guessed."""
    traced = [(name, ids) for name, claim, ids in calls(log["reasoning"]) if claim is None and ids]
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


def numbers(log: dict[str, Any], claims: list[dict[str, Any]]) -> list[int] | None:
    """The number (C<n>) of each claim of the report: its `n`; in a log written before claims carried it, the numbers
    1 to N of the trace's count of claims (written before the judge) without those the trace shows judged no claim
    (the report leaves them out), when as many remain as the report has claims; else None."""
    if all("n" in c for c in claims):
        return [c["n"] for c in claims]
    split = _CLAIMS.findall(log["reasoning"])
    dropped = {int(n) for n in _NO_CLAIM.findall(log["reasoning"])}
    nums = [n for n in range(1, int(split[-1]) + 1) if n not in dropped] if split else []
    return nums if split and len(nums) == len(claims) else None


def backing(log: dict[str, Any]) -> tuple[set[str], int, int] | None:
    """What the supported claims of a checked answer credit the model's own lookups with: (the ids they list, less
    the ids each claim's own re-search listed, new or shown again: those are the verifier's finds; how many supported
    claims list such an id, backed via their own re-search; how many claims are supported). None when a re-search
    listed ids and the claims' numbers cannot be told (see `numbers`)."""
    claims = (log.get("verification") or {}).get("claims") or []
    found = {n: {sid for sid, _ in ids} for _, n, ids in calls(log["reasoning"]) if n is not None}
    nums = numbers(log, claims) if any(found.values()) else [0] * len(claims)  # no re-search found anything
    if nums is None:
        return None
    pairs = [(set(c["ids"]), found.get(n, set())) for c, n in zip(claims, nums) if c["outcome"] == "supported"]
    return {i for ids, seen in pairs for i in ids - seen}, sum(bool(ids & seen) for ids, seen in pairs), len(pairs)


def _key(record: dict[str, Any]) -> tuple[str, str]:
    """A lookup's tool and arguments, ignoring case, spacing and the order of JSON keys: the same query twice. The
    stage record keeps 300 characters of the arguments: two longer queries that differ only after them count as
    one, and a cut text is compared as written."""
    text = record.get("arguments") or ""
    try:
        text = json.dumps(json.loads(text), ensure_ascii=False, sort_keys=True)
    except json.JSONDecodeError:
        pass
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
    of the answer; `used`, how many of its own lookups issued an id that backs a supported claim, and of its
    `supported` claims those backed via their own re-search (`via_research`; see `backing`): None and 0 when no claim
    stage ran, or when the answer is not mapped (`unmapped`, see `issued` and `numbers`)."""
    own = own_lookups(log)
    judged, made = expected(log, science, web), {kind(r) for r in own}
    want = judged[0] if judged else None
    lacks = "category" in log and log["category"] in science and log["offline_base"] not in SOURCES_EXPECTED
    keys = [_key(r) for r in own]
    checked = any(s["stage"] == "claims" for s in log["stages"])
    ids = issued(log, own) if checked else None
    backed = backing(log) if ids is not None else None
    return {"expected": want, "own": own, "research": [s for s in log["stages"] if s["stage"] == "research"],
            "missed": bool(want) and not want & made, "needless": judged is not None and bool(made - judged[1]),
            "lacks": lacks, "lacks_looked": lacks and STORE in made,
            "drift": bool(log.get("drift_auto")), "repeats": len(keys) - len(set(keys)),
            "used": None if backed is None else sum(bool(i & backed[0]) for i in ids),
            "via_research": backed[1] if backed else 0, "supported": backed[2] if backed else 0,
            "unmapped": checked and backed is None}


def entry(log: dict[str, Any], science: set[str], web: bool, unapplied: str) -> dict[str, Any]:
    """An answer's audit with what the tables and lists read of its log: id, set, route group (with `unapplied`
    after it), labels and the start of its question."""
    group = route_group(log.get("route"))
    label = f"{log['category']}, offline_base {log['offline_base']}" if "category" in log else log["set"]
    return {**audit(log, science, web), "id": log["id"], "set": log["set"], "label": label,
            "group": group and group + unapplied,
            "start": " ".join(log["messages"][-1]["content"].split())[:START_CHARS]}


def figures(audits: list[dict[str, Any]]) -> dict[str, Any]:
    """The tables' figures over the audits of a group of answers."""
    own = [r for a in audits for r in a["own"]]
    research = [r for a in audits for r in a["research"]]
    mapped = [a for a in audits if a["used"] is not None]
    return {"items": len(audits), "expected": sum(bool(a["expected"]) for a in audits),
            "not_expected": sum(a["expected"] == set() for a in audits),
            "with_lookup": sum(bool(a["own"]) for a in audits),
            **{k: sum(a[k] for a in audits) for k in ("lacks", "lacks_looked", "missed", "needless", "drift",
                                                      "repeats", "unmapped", "via_research", "supported")},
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


def _answers(log: dict[str, Any]) -> bool:
    """Whether a log's stage log holds a model call that wrote an answer (False for one too malformed to tell)."""
    try:
        return any(s["stage"] in ANSWERS for s in log["stages"])
    except (KeyError, TypeError):
        return False


def read_run(folder: Path) -> tuple[list[dict[str, Any]], str]:
    """The entries (see `entry`) of every answer of a run, and the run's line; no entries when the run is skipped
    (its line says why). The science categories, the tools offered and whether the route was applied are the run's
    own (its manifest). A log that is not a JSON object, or lacks what the audit reads, is counted as malformed and
    skipped."""
    if not (folder / "items").is_dir():
        raise ValueError(f"{folder}: not a run folder (no items/)")
    logs: list[dict[str, Any]] = []
    bad = 0
    for path in sorted((folder / "items").glob("*.json")):
        try:
            log = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            log = None
        if isinstance(log, dict):
            logs.append(log)
        else:
            bad += 1
    staged = [r for r in logs if "stages" in r]
    if not staged:
        return [], f"- {folder.name}: no stage log, skipped"
    if not any(_answers(r) for r in staged):
        return [], f"- {folder.name}: its stage log holds no answer of the model (the checks replayed), skipped"
    path = folder / "manifest.json"
    man = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    science = (man.get("evals") or {}).get("science_categories")
    if science is None:
        return [], f"- {folder.name}: no evals.science_categories in its manifest, skipped"
    tools = man.get("tools") or []
    unapplied = UNAPPLIED if (man.get("layers") or {}).get("route_apply") is False else ""
    entries: list[dict[str, Any]] = []
    failed = 0
    for r in staged:
        try:
            if r["error"] is not None:
                failed += 1
            else:
                entries.append(entry(r, set(science), SEARCH_WEB in tools, unapplied))
        except (KeyError, TypeError, AttributeError, IndexError):
            bad += 1
    left = [f"{failed} failed upstream"]
    if len(logs) > len(staged):
        left.append(f"{len(logs) - len(staged)} without a stage log")
    if bad:
        left.append(f"{bad} malformed")
    offered = f"tools offered: {', '.join(tools)}" if tools else "no tools offered: every expected lookup is missed"
    return entries, (f"- {folder.name}: {len(entries)} answers; left out: {', '.join(left)}; {offered};"
                     f" science categories: {', '.join(sorted(science)) or 'none'}")


def groups(entries: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    """(name, entries) per set, of all answers, then per route group the logs carry."""
    sets = sorted({e["set"] for e in entries})
    routes = sorted({e["group"] for e in entries if e["group"]})
    return ([(s, [e for e in entries if e["set"] == s]) for s in sets] + [("all", entries)]
            + [(g, [e for e in entries if e["group"] == g]) for g in routes])


def listing(run: str, entries: list[dict[str, Any]], which: str) -> list[str]:
    """The answers of one kind (LISTS), one line each: id, labels and route group, the start of the question, and
    the own queries with their numbers of results."""
    pick = {"missed": lambda e: e["missed"], "needless": lambda e: e["needless"],
            "empty": lambda e: any(not r.get("results") for r in e["own"])}[which]
    chosen = [e for e in entries if pick(e)]
    lines = [f"{which} ({run}): {len(chosen)} of {len(entries)} answers"]
    for e in chosen:
        route = f", {e['group']}" if e["group"] else ""
        queries = "; ".join(f'{q["tool"]} "{_query(q)}" ({q.get("results", 0)})' for q in e["own"]) or "none"
        lines.append(f"  {e['id']}  {e['label']}{route}  \"{e['start']}\"  queries: {queries}")
    return lines


def report(runs: list[Path], listed: str | None = None) -> str:
    """One line per run, the three tables over the runs that are not skipped, and with `listed` the answers of that
    kind."""
    read = [(folder.name, *read_run(folder)) for folder in runs]
    when = ["When: the model's own lookups against the items' labels", "",
            "| run | set | answers | lookup expected | none expected | science, offline_base no or n/a: looked up"
            " | with an own lookup | missed | needless | of them drift | own lookups per answer |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    where = ["Where:", "", "| run | set | own lookups | in the store | on the web | by tool |",
             "|---|---|---|---|---|---|"]
    how = ["How:", "", "| run | set | own lookups | returned nothing | repeat a query of the answer"
           " | back a supported claim | supported claims backed via their own re-search | answers not mapped"
           " | re-searches per answer | re-searches that returned nothing |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for run, entries, _ in read:
        for name, audits in groups(entries) if entries else []:
            f = figures(audits)
            n, k = f["items"], f["lookups"]
            when.append(f"| {run} | {name} | {n} | {f['expected']} | {f['not_expected']}"
                        f" | {_per_answer(f['lacks_looked'], f['lacks'])} | {_per_answer(f['with_lookup'], n)}"
                        f" | {f['missed']} | {f['needless']} | {f['drift']} | {_f(round(k / n, 2))} |")
            tools = ", ".join(f"{t} {c}" for t, c in f["tools"].most_common()) or "–"
            where.append(f"| {run} | {name} | {k} | {k - f['web']} | {f['web']} | {tools} |")
            how.append(f"| {run} | {name} | {k} | {_per_answer(f['empty'], k)} | {f['repeats']}"
                       f" | {_per_answer(f['used'], f['used_of'])} | {_per_answer(f['via_research'], f['supported'])}"
                       f" | {f['unmapped']} | {_f(round(f['research'] / n, 2))}"
                       f" | {_per_answer(f['research_empty'], f['research'])} |")
    blocks = [[line for *_, line in read]] + [t for t in (when, where, how) if len(t) > 4]
    if listed:
        blocks += [listing(run, entries, listed) for run, entries, _ in read if entries]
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
