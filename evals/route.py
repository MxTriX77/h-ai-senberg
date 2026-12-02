"""Score the router alone: its route of each general item against the item's labels (eval-runner "Router scoring").

    uv run python -m evals.route --run-id ID --items PATH [--items PATH ...] [--category C,C] [--request-type T,T]
                                 [--lang L,L] [--ids ID,ID] [--limit N] [--half a|b]

Only the router call is made (haisenberg.router), one per item, on the item's earlier turns and prompt, with the
configured `routing` section whatever `routing.enabled` says. A run is a folder ${DATA_DIR:-data}/evals/<run-id>/
with the runner's manifest (evals.run) and one record per item in items/: the route with its fallback reason, the
seconds of the call and its prompt and completion tokens. A call that failed upstream leaves no record: the command
goes on, says how many failed and exits with status 1. It resumes item by item under the same run id (running the
failed ones again) and is refused when the config changed (one run id per prompt version). `--half a|b` keeps one
fixed half of the items, by a hash of the id alone, before `--limit` (not with `--ids`): tune the router prompt on
one half, check it on the other. `routing.enabled` and `routing.apply` are set to fixed values before the manifest
is made, so a run resumes whatever ROUTING and ROUTE_APPLY say. The report is printed from the records and the
items' labels, without a model, so a finished run prints it again at once; fallback records are counted with their
reasons and left out of every other figure.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from evals import run
from evals.items import is_general, keep, load_paths
from evals.measure import _p90
from haisenberg import stages
from haisenberg.config import ConfigError, load_config
from haisenberg.llm import LLMClient
from haisenberg.router import FAILED, FLAGS, REQUEST_TYPES, STAGE, Router
from haisenberg.tools import Knowledge

MODE = "route"  # the manifest's mode: router calls only
SOURCES_EXPECTED = ("yes", "likely", "partial")  # offline_base values under which the sources hold the facts
START_CHARS = 80  # characters of the last message shown with a disagreement


def half(item_id: str) -> str:
    """The half (`a` or `b`) an item belongs to, decided by a hash of its id alone."""
    return "ab"[hashlib.sha256(item_id.encode()).digest()[0] % 2]


def load(paths: list[Path]) -> list[dict[str, Any]]:
    """The items of the given files and folders (evals.items.load_paths); ValueError for a file of another schema."""
    for path in paths:
        for f in sorted(path.glob("*.yaml")) if path.is_dir() else [path]:
            if not is_general(yaml.safe_load(f.read_text(encoding="utf-8")) or {}):
                raise ValueError(f"{f}: not items of the general schema (the router is scored on those only)")
    return load_paths(paths)


async def route_one(router: Router, q: dict[str, Any]) -> dict[str, Any]:
    """The record of one item: its id, the route, the seconds of the call and its tokens (None without `usage`)."""
    t0 = time.monotonic()
    with stages.recording() as log:
        route = await router.route([*q["turns"], {"role": "user", "content": q["question"]}])
    call = next((s for s in log if s["stage"] == STAGE), {})  # none when the call did not fit the context
    return {"id": q["id"], "route": route.item(), "seconds": round(time.monotonic() - t0, 3),
            "prompt_tokens": call.get("prompt_tokens"), "completion_tokens": call.get("completion_tokens")}


async def score(router: Router, items: list[dict[str, Any]], folder: Path) -> int:
    """Route the items without a record in the folder, writing each record when its call is done; returns how many
    calls failed upstream. Such a call is the backend's failure, not the router's result: it leaves no record, so a
    resume runs it again (an unreadable reply or a call too long for the context is a record)."""
    (folder / "items").mkdir(parents=True, exist_ok=True)
    todo = [q for q in items if not (folder / "items" / f"{q['id']}.json").is_file()]
    if len(todo) < len(items):
        print(f"{len(items) - len(todo)} items already done", flush=True)
    failed = 0
    for i, q in enumerate(todo, 1):
        record = await route_one(router, q)
        if (record["route"]["fallback"] or "").startswith(FAILED):
            failed += 1
            print(f"[{i}/{len(todo)}] {q['id']:<24} call {record['route']['fallback']} (no record)", flush=True)
            continue
        (folder / "items" / f"{q['id']}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                                           encoding="utf-8")
        print(f"[{i}/{len(todo)}] {q['id']:<24} {shown(record['route'])}  {record['seconds']:.2f} s", flush=True)
    return failed


def shown(route: dict[str, Any]) -> str:
    """A route in a few words, for a progress line and a disagreement."""
    flags = ", ".join(f"{f} {'yes' if route[f] else 'no'}" for f in FLAGS)
    return f"{route['request_type']}, {flags}" + (f" (fallback: {route['fallback']})" if route["fallback"] else "")


def _share(n: int, total: int) -> str:
    return f"{n}/{total} ({100 * n / total:.1f} %)" if total else f"{n}/0"


def report(records: list[dict[str, Any]], items: list[dict[str, Any]], science: list[str]) -> str:
    """The router's agreement with the items' labels, from the records alone: counts and the fallbacks with their
    reasons; then, over the records that are not fallbacks (the router's failures are not its judgments), seconds and
    tokens; `request_type` with its confusion table; `sources` against the category (`science`: the science
    categories) and against `offline_base`, and the science items routed away from the sources; `facts` against
    `offline_base`; the share routed to `calculation` per category; every disagreement."""
    by_id = {q["id"]: q for q in items}
    falls = Counter(r["route"]["fallback"] for r in records if r["route"]["fallback"])
    scored = [r for r in records if not r["route"]["fallback"]]
    rows = [(by_id[r["id"]], r["route"]) for r in scored]
    n = len(rows)
    out = [f"router: {len(records)} items, {n} scored", f"fallbacks: {sum(falls.values())}",
           *(f"  {k}: {v}" for k, v in falls.most_common())]
    if not n:
        return "\n".join(out)
    seconds = [r["seconds"] for r in scored]
    out.append(f"seconds per call: median {statistics.median(seconds):.2f}, p90 {_p90(seconds):.2f}")
    for field in ("prompt_tokens", "completion_tokens"):
        values = [r[field] for r in scored if r[field] is not None]
        out.append(f"median {field.replace('_', ' ')}: {statistics.median(values) if values else 'n/a'}")
    readings = [  # (name, the route's field, what the item's labels expect of it)
        ("request_type", "request_type", lambda q: q["request_type"]),
        ("sources (category)", "sources", lambda q: q["category"] in science),
        ("sources (offline_base)", "sources", lambda q: q["offline_base"] in SOURCES_EXPECTED),
        ("facts (offline_base)", "facts", lambda q: q["offline_base"] != "n/a"),
    ]
    wrong: dict[str, list[str]] = {}
    for name, field, expect in readings:
        for q, route in rows:
            if route[field] != expect(q):
                wrong.setdefault(q["id"], []).append(name)
        out.append(f"{name}: {_share(sum(route[field] == expect(q) for q, route in rows), n)} agree")
        if name == "request_type":
            out += confusion(rows)
    sci = [route for q, route in rows if q["category"] in science]
    out.append(f"science items routed to sources: false: {_share(sum(not r['sources'] for r in sci), len(sci))}")
    calc, cats = Counter(q["category"] for q, r in rows if r["calculation"]), Counter(q["category"] for q, _ in rows)
    per = ", ".join(f"{c} {_share(calc[c], k)}" for c, k in sorted(cats.items()))
    out.append(f"calculation: true, per category: {per}")
    out.append(f"disagreements: {len(wrong)} items")
    for q, route in rows:
        if q["id"] in wrong:
            start = " ".join(q["question"].split())[:START_CHARS]
            out.append(f"  {q['id']}  label: {q['category']}, {q['request_type']}, offline_base {q['offline_base']}"
                       f"  route: {shown(route)}  differs: {'; '.join(wrong[q['id']])}  \"{start}\"")
    return "\n".join(out)


def confusion(rows: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[str]:
    """The confusion table of `request_type`: one row per label, one column per route."""
    count = Counter((q["request_type"], route["request_type"]) for q, route in rows)
    head, width = "label \\ route", max(len(t) for t in REQUEST_TYPES) + 2
    lines = [f"  {head}" + "".join(t.rjust(width) for t in REQUEST_TYPES)]
    lines += [f"  {label.ljust(len(head))}" + "".join(str(count[label, t]).rjust(width) for t in REQUEST_TYPES)
              for label in REQUEST_TYPES]
    return lines


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True, help="run folder under ${DATA_DIR:-data}/evals; an existing run is"
                                                        " resumed: items with a record are skipped")
    parser.add_argument("--items", type=Path, action="append", required=True,
                        help="items of the general schema: a folder (every *.yaml) or one file (repeatable)")
    parser.add_argument("--category", help="items of these categories only (comma-separated)")
    parser.add_argument("--request-type", help="items of these request types only (comma-separated)")
    parser.add_argument("--lang", help="items in these languages only (comma-separated)")
    parser.add_argument("--ids", help="comma-separated item ids")
    parser.add_argument("--limit", type=int, help="N items, a share of each category in proportion to its size")
    parser.add_argument("--half", choices=("a", "b"), help="one fixed half of the items (by their ids), before --limit")
    args = parser.parse_args(argv)
    if args.ids and args.half:  # an id of the other half would vanish silently
        parser.error("--ids and --half do not combine: name the items, or take a half")
    try:
        cfg = load_config()
        cfg.routing.enabled, cfg.routing.apply = True, False  # the call is made whatever they say: not the identity
        run.prepare(cfg, run.load_modes())  # evals.request (the token counts) as in every eval run
        items = keep(load(args.items), run._listed(args.category), run._listed(args.request_type),
                     run._listed(args.lang))
        items = [q for q in items if args.half in (None, half(q["id"]))]  # before --limit: a limit samples the half
        items = run.pick(items, run._listed(args.ids) or None, args.limit)
        if not items:
            raise ValueError("no items selected")
        folder = run.runs_dir() / args.run_id
        knowledge = Knowledge.open(cfg)  # what the store holds fills the router prompt's {sources}
        run.open_run(folder, run.manifest(cfg, args.run_id, MODE, sorted({q["file"] for q in items}),
                                          sys.argv[1:] if argv is None else argv, run.runs_dir() / ".sha-cache.json",
                                          knowledge=knowledge))
    except (ConfigError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    async def go() -> int:
        llm = LLMClient(cfg.model_backend)
        try:
            return await score(Router(cfg, llm, knowledge), items, folder)
        finally:
            await llm.aclose()

    failed = asyncio.run(go())
    paths = [folder / "items" / f"{q['id']}.json" for q in items]
    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths if p.is_file()]
    print()
    if records:
        print(report(records, items, cfg.evals.science_categories))
    print(f"run: {folder}")
    if failed:
        print(f"{failed} router calls failed upstream and have no record: run again with the same --run-id")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
