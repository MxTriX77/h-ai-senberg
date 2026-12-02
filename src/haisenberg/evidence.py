"""Evidence ledger (D-032, c9): verdicts that follow from the recorded evidence.

When the last user message lists at least `evidence.min_items` items to judge, one JSON call records per item
what it asserts, the evidence for and against it (with where each piece comes from), assumptions, gaps,
dependencies and a status. Rules in code then settle each status from that record, whatever the model said
(`settle`). When the rules change nothing and every listed item has an entry, the draft stays the answer;
otherwise one writer call writes the answer from the settled ledger and the draft. Without a readable ledger,
on an upstream error, or a writer reply that is empty or cut at its token limit, the draft stays, unchanged. With
`evidence.independent`, each listed item is also judged in its own call (thinking on, without the draft or the
ledger) and settled by the same rules; where the two settled statuses differ, the item is not settled: unverified
(R-f). Nothing here names a subject or holds language data: prompts and trigger words live in config
(`evidence`)."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from .config import Config
from .llm import LENGTH, LLMClient, UpstreamError, estimate_tokens
from .stages import CHECK, stage
from .verifier import CUT, _say, complete, fix_arithmetic, run_checkers

if TYPE_CHECKING:  # router.py imports this module
    from .router import Route

log = logging.getLogger(__name__)

ESTABLISHED, CONTRADICTED, UNVERIFIED, HYPOTHESIS = "established", "contradicted", "unverified", "hypothesis"
STATUSES = (ESTABLISHED, CONTRADICTED, UNVERIFIED, HYPOTHESIS)
PROOF = "proof"
ASSERTS = ("fact", "cause", "forecast", "computed", PROOF)
HARD = ("given", "source", "computation")  # where evidence can settle an item from
PROVENANCE = (*HARD, "knowledge", "assumption")
TOO_LONG = "too long for the context"

# A listed item: a line that starts with an id (`1.`, `(2)`, `a)`, `C1.`, `У3)`, `S4:`, also after a bullet,
# Markdown emphasis or one word: `Claim A:`), or a bulleted line without one (`- …`, `* …`, `• …`).
_ID = r"\d{1,2}|[^\W\d_]{1,2}\d{1,2}|[^\W\d_]"
_LISTED = re.compile(rf"^[ \t>]*(?:[-*•][ \t]+)?[*_]*(?:\((?P<p>{_ID})\)|(?:(?P<word>[^\W\d_]+)[ \t]+)?"
                     rf"(?P<id>{_ID})[*_]*(?P<sep>[.):：]))[*_]*[ \t]+(?P<text>\S.*)$", re.M)
_BULLET = re.compile(r"^[ \t>]*[-*•][ \t]+(?P<text>\S.*)$", re.M)
# A header item: one word and an id, then a dash and an optional title (`Claim 1 — Reaction equation`,
# `Claim 2 - …`) or `:` and nothing else (`### Claim 3:`); its text goes on over the lines below (`_body`). The word
# starts with a capital letter, so a wrapped line of prose (`is 3:`, `was 5 – 6 hours`) is not a header.
_HEADER = re.compile(rf"^[ \t>#]*(?:[-*•][ \t]+)?[*_]*(?P<word>[^\W\d_]+)[ \t]+(?P<id>{_ID})[*_]*"
                     rf"(?:[ \t]*[—–][ \t]*|[ \t]+-[ \t]+|[ \t]*[:：][*_]*[ \t]*$)[*_]*(?P<text>.*?)[*_]*[ \t]*$", re.M)
_TEMPLATE = re.compile(r"<[^<>]*>[.,;]?")  # a line that is only a placeholder to fill in
_LOOKALIKE = str.maketrans("АВСЕНКМОРТХавсенкмортх", "ABCEHKMOPTXabcehkmoptx")  # Cyrillic for Latin in ids


def listed_items(text: str, least: int) -> list[tuple[str, str]]:
    """(id as the message writes it, text) of every item the message lists, first occurrence of each id. Lines
    with an id and header lines win; without any, bulleted lines are numbered 1, 2, … in order. With a word before
    the id (`Claim A:`), the id has a digit or is one capital letter, so `Mass m: 5 g` is not an item, and a
    capital letter ends in `:` or `)`, so an initial (`An E. coli culture`, `Dr J. Smith`) is not one either. When
    at least `least` items are named (`Claim 1`, `C1`, `У3`), only those count: the bare ones (`1.`, `a)`) are then
    the request's instructions or data."""
    heads = [m for m in _HEADER.finditer(text) if m["word"][0].isupper()]
    lines = list(_LISTED.finditer(text))
    starts, found = [m.start() for m in lines + heads], []
    for m in sorted(lines + heads, key=lambda m: m.start()):
        word, iid = m["word"], m.groupdict().get("p") or m["id"]
        letter = len(iid) == 1 and iid.isupper() and m.groupdict().get("sep") != "."
        if word and not (re.search(r"\d", iid) or letter):
            continue
        t = m["text"].strip()
        if m.re is _HEADER:
            t = ": ".join(filter(None, (t, _body(text, m.end(), starts))))
        if not t or _TEMPLATE.fullmatch(t):  # `A1: <your verdict>`: a form to fill in, not an item to judge
            continue
        named = bool(word or (re.search(r"\d", iid) and not iid.isdigit()))
        found.append((f"{word} {iid}" if word else iid, t, named))
    if not found:
        found = [(str(n), m["text"].strip(), False) for n, m in enumerate(_BULLET.finditer(text), 1)]
    if len(named := [f for f in found if f[2]]) >= least:
        found = named
    seen, items = set(), []
    for iid, t, _ in found:
        if (k := key(iid)) not in seen:
            seen.add(k)
            items.append((iid, t))
    return items


def _body(text: str, end: int, starts: list[int]) -> str:
    """The lines after a header (from `end`), up to the next item line or the first blank line after some text,
    as one line."""
    stop = min((s for s in starts if s > end), default=len(text))
    para = re.split(r"\n[ \t]*\n", text[end:stop].strip(), maxsplit=1)[0]
    return " ".join(line.strip() for line in para.splitlines() if line.strip())


def key(value: Any) -> str:
    """An id for matching: its last word, case and Cyrillic look-alike letters ignored ("Claim A", "a)" → "a")."""
    words = re.findall(r"\w+", str(value))
    return words[-1].translate(_LOOKALIKE).casefold() if words else ""


@dataclass
class Entry:
    id: str
    statement: str = ""
    asserts: str = "fact"
    support: list[dict[str, str]] = field(default_factory=list)  # "for": {"evidence", "from"}
    against: list[dict[str, str]] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    strong_enough: bool = False  # the evidence for supports the statement at its full strength
    status: str = UNVERIFIED
    claimed: str = UNVERIFIED  # the model's status, before the rules
    reason: str = ""
    rule: str = ""  # the rule that changed the status (R-a … R-e), with why
    why: str = ""
    raw: dict[str, Any] = field(default_factory=dict)  # the item as the model wrote it, for offline replays


def parse_ledger(text: str, listed: list[tuple[str, str]]) -> tuple[list[Entry], list[str]] | None:
    """(entries, skipped ids) from the model's JSON, code fences or text around it allowed; None when there is no
    readable ledger. Ids that match a listed item become that item's id as the message writes it."""
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start : end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return None
    ids = {key(i): i for i, _ in listed}
    entries, seen = [], set()
    for raw in data["items"]:
        if isinstance(raw, dict) and (e := _entry(raw, ids)) and key(e.id) not in seen:
            seen.add(key(e.id))
            entries.append(e)
    skipped = []
    for s in data.get("skipped") or []:
        if (i := _id(s.get("id") if isinstance(s, dict) else s, ids)) and key(i) not in seen:
            seen.add(key(i))
            skipped.append(i)
    return entries, skipped


def _id(value: Any, ids: dict[str, str]) -> str:
    """The listed id the value names (any of its words, last first), else the value itself, stripped."""
    words = re.findall(r"\w+", str(value or ""))
    return next((ids[k] for w in reversed(words) if (k := key(w)) in ids), " ".join(words))


def _entry(raw: dict[str, Any], ids: dict[str, str]) -> Entry | None:
    if not (i := _id(raw.get("id"), ids)):
        return None
    status = str(raw.get("status") or "").strip().lower()
    status = status if status in STATUSES else UNVERIFIED
    asserts = str(raw.get("asserts") or "").strip().lower()
    return Entry(
        id=i, statement=str(raw.get("statement") or ""), asserts=asserts if asserts in ASSERTS else "fact",
        support=_evidence(raw.get("for")), against=_evidence(raw.get("against")),
        assumptions=_strings(raw.get("assumptions")), gaps=_strings(raw.get("gaps")),
        depends_on=[_id(d, ids) for d in _strings(raw.get("depends_on"))],
        strong_enough=raw.get("strong_enough") is True, status=status, claimed=status,
        reason=str(raw.get("reason") or ""), raw=raw,
    )


def _evidence(value: Any) -> list[dict[str, str]]:
    out = []
    for v in value if isinstance(value, list) else []:
        text, source = (v.get("evidence"), str(v.get("from") or "").strip().lower()) if isinstance(v, dict) else (v, "")
        if text:
            out.append({"evidence": str(text), "from": source if source in PROVENANCE else "knowledge"})
    return out


def _strings(value: Any) -> list[str]:
    return [str(v) for v in value if v] if isinstance(value, list) else []


def strong_word(text: str, words: list[str]) -> str | None:
    """The first of the words that starts a word of the text (case ignored), or None."""
    low = text.lower()
    return next((w for w in words if re.search(rf"(?<!\w){re.escape(w.lower())}", low)), None)


def wrong_computations(entries: list[Entry], rel_tol: float, prefixes: bool = True, strict: bool = True,
                       max_change: float = 0.0, task: str = "", latex: bool = False) -> list[str]:
    """Drop every evidence item from a computation whose written arithmetic is all wrong, read as the draft's
    arithmetic check reads it (`162 + 240 + 36 + 12 = 350`): a slip neither establishes (R-g) nor contradicts
    (R-a) an item. An item that also writes a right computation (`the report's 3 × 150 = 350, but 3 × 150 = 450`)
    or quotes the `task`'s is kept. Returns the trace lines."""
    lines = []
    for e in entries:
        for side in ("support", "against"):
            kept = []
            for ev in getattr(e, side):
                text = ev.get("evidence", "") if ev.get("from") == "computation" else ""
                _, found, checked = (fix_arithmetic(text, rel_tol, prefixes, task, strict, max_change, latex=latex)
                                     if text else ("", [], 0))
                fixes = [f for f in found if "note" not in f]
                if fixes and len(fixes) == checked:
                    f = fixes[0]
                    lines.append(f"- {e.id}: computation {'for' if side == 'support' else 'against'} it dropped, it is"
                                 f" wrong ({f['expression']} = {f['stated']}, would be {f['fixed']})\n")
                else:
                    kept.append(ev)
            setattr(e, side, kept)
    return lines


def settle(entries: list[Entry], strong_words: list[str]) -> list[Entry]:
    """Settle each status from the recorded evidence, first rule that applies (R-a … R-d), then R-e to a fixed
    point; return the entries whose status changed. Only R-g makes anything established.
    - R-a: evidence against from a computation → contradicted; from the given material or a source, only when the
      model said established or contradicted: its unverified or hypothesis stands (code cannot check a quoted
      passage, and a gap filed as evidence against must not make a claim false).
    - R-b: a claim of proof (`asserts: proof`, or a proof word in the statement) without evidence for its full
      strength: when the material it refers to is not here (gaps) → unverified; else, with evidence for it that
      cannot give what it claims → contradicted.
    - R-g: an unverified or contradicted plain fact or computed value that a computation supports at full
      strength, with nothing against it, no gaps and no assumptions → established (the verdict follows the
      answer's own numbers; the given material alone never establishes, a hypothesis is never promoted).
    - R-c: contradicted with nothing against it → unverified (not shown is not false).
    - R-d: established with nothing for it → unverified; resting only on assumptions → hypothesis; without
      evidence for its full strength → unverified.
    - R-e: established but built on an item that is not established → unverified, unless its own computation
      settles it (R-g's test): a premise's flawed reasoning does not undo a result computed at full strength."""
    for e in entries:
        firm = e.status in (ESTABLISHED, CONTRADICTED)  # the model's own verdict was not "not settled"
        hard = next((a["from"] for a in e.against if a["from"] == "computation" or (firm and a["from"] in HARD)),
                    None)
        proof = (e.asserts == PROOF or strong_word(e.statement, strong_words)) and not e.strong_enough
        if hard:
            _set(e, CONTRADICTED, "R-a", f"evidence against it from {_FROM[hard]}")
        elif proof and e.gaps:
            _set(e, UNVERIFIED, "R-b", "claim of proof; the material it refers to is not here")
        elif proof and e.support:
            _set(e, CONTRADICTED, "R-b", "claim of proof the evidence can't give")
        elif e.status in (UNVERIFIED, CONTRADICTED) and computed_in_full(e):
            _set(e, ESTABLISHED, "R-g", "a computation settles it at full strength and nothing is against it")
        elif e.status == CONTRADICTED and not e.against:
            _set(e, UNVERIFIED, "R-c", "nothing against it: not shown is not false")
        elif e.status == ESTABLISHED and not e.support:
            _set(e, UNVERIFIED, "R-d", "nothing for it")
        elif e.status == ESTABLISHED and all(s["from"] == "assumption" for s in e.support):
            _set(e, HYPOTHESIS, "R-d", "it rests only on assumptions")
        elif e.status == ESTABLISHED and not e.strong_enough:
            _set(e, UNVERIFIED, "R-d", "the evidence falls short of the statement's full strength")
    propagate(entries)
    return [e for e in entries if e.status != e.claimed]


def computed_in_full(e: Entry) -> bool:
    """A plain fact or computed value that a computation supports at full strength, with nothing against it, no
    gaps and no assumptions: settled by its own numbers (R-g establishes it; R-e leaves it established)."""
    return (e.asserts in ("fact", "computed") and e.strong_enough and not (e.against or e.gaps or e.assumptions)
            and any(s["from"] == "computation" for s in e.support))


def propagate(entries: list[Entry]) -> None:
    """R-e to a fixed point: an established entry built on an entry that is not established → unverified, unless
    its own computation settles it (u-06: Claim 4's theoretical CO₂, computed in full, was lowered because Claim 3,
    which it builds on, was contradicted for its reasoning while its conclusion held)."""
    by_key = {key(e.id): e for e in entries}
    changed = True
    while changed:  # only lowers established, so it ends
        changed = False
        for e in entries:
            weak = [d for d in e.depends_on if (k := key(d)) != key(e.id) and k in by_key
                    and by_key[k].status != ESTABLISHED]
            if e.status == ESTABLISHED and weak and not computed_in_full(e):
                d = by_key[key(weak[0])]
                _set(e, UNVERIFIED, "R-e", f"it depends on {d.id}, which is {d.status}")
                changed = True


def parse_entry(text: str, item: tuple[str, str], listed: list[tuple[str, str]]) -> Entry | None:
    """The entry for one item from a reply that ends with a JSON object (text or code fences around it allowed;
    also a one-item ledger `{"items": [...]}`); None without an object or a known status. The id is the item's,
    whatever the object says; without a statement, the item's text."""
    raw = _last_object(text)
    if isinstance(raw, dict) and isinstance(raw.get("items"), list):
        raw = next((r for r in raw["items"] if isinstance(r, dict)), None)
    if not isinstance(raw, dict) or str(raw.get("status") or "").strip().lower() not in STATUSES:
        return None
    iid, statement = item
    return _entry({**raw, "id": iid, "statement": raw.get("statement") or statement}, {key(i): i for i, _ in listed})


def _last_object(text: str) -> Any:
    """The last top-level JSON object in the text, or None."""
    decoder, found, at = json.JSONDecoder(), None, text.find("{")
    while at >= 0:
        try:
            found, end = decoder.raw_decode(text, at)
        except json.JSONDecodeError:
            end = at + 1
        at = text.find("{", end)
    return found


def compare(entries: list[Entry], own: dict[str, Entry]) -> tuple[int, list[Entry]]:
    """R-f: an item whose independent settled status differs from the ledger's is not settled → unverified; an
    item without a ledger entry takes its independent one. Then R-e again. (disagreements, entries added)."""
    by_key = {key(e.id): e for e in entries}
    disagree, added = 0, []
    for k, o in own.items():
        if (e := by_key.get(k)) is None:
            entries.append(o)
            added.append(o)
        elif o.status != e.status:
            disagree += 1
            _set(e, UNVERIFIED, "R-f", f"independent judgment disagrees: {o.status}")
    propagate(entries)
    return disagree, added


_FROM = {"given": "the given material", "source": "a source", "computation": "a computation"}


def _set(e: Entry, status: str, rule: str, why: str) -> None:
    if e.status != status:
        e.status, e.rule, e.why = status, rule, why


def missing(entries: list[Entry], skipped: list[str], listed: list[tuple[str, str]]) -> list[str]:
    """Listed ids with neither an entry nor a skipped mark."""
    have = {key(e.id) for e in entries} | {key(s) for s in skipped}
    return [i for i, _ in listed if key(i) not in have]


def render(entries: list[Entry], skipped: list[str], gone: list[str]) -> str:
    """The settled ledger as text for the writer."""
    out = []
    for e in entries:
        out.append(f"{e.id}: {e.statement}")
        out.append(f"  status: {e.status}" + (f" (settled by the rules: {e.why}; the ledger first said {e.claimed})"
                                             if e.status != e.claimed else ""))
        out += [f"  for ({s['from']}): {s['evidence']}" for s in e.support]
        out += [f"  against ({a['from']}): {a['evidence']}" for a in e.against]
        if e.assumptions:
            out.append("  assumptions: " + "; ".join(e.assumptions))
        if e.gaps:
            out.append("  gaps: " + "; ".join(e.gaps))
        if e.reason and e.status == e.claimed:
            out.append(f"  reason: {e.reason}")
    if skipped:
        out.append("Skipped (data or instructions): " + ", ".join(skipped))
    if gone:
        out.append("Not yet judged: " + ", ".join(gone))
    return "\n".join(out)


@dataclass
class Settled:
    answer: str
    report: dict[str, Any]  # verification.ledger


@dataclass
class _Independent:
    own: dict[str, Entry] = field(default_factory=dict)  # settled independent entries by key
    calls: int = 0
    disagreements: int = 0


def _report(entries: list[Entry], skipped: list[str], gone: list[str], written: bool, fallback: str = "",
            ind: _Independent | None = None) -> dict:
    items = [{"id": e.id, "asserts": e.asserts, "claimed": e.claimed, "status": e.status, "rule": e.rule}
             for e in entries]
    report = {"items": items, "entries": [e.raw for e in entries], "skipped": skipped, "missing": gone,
              "written": written, "fallback": fallback}  # entries: as the model wrote them, so rules can be replayed
    if ind is not None:
        for e, item in zip(entries, items):
            o = ind.own.get(key(e.id))
            item["independent"] = {"status": o.status, "claimed": o.claimed, "rule": o.rule} if o else None
        report |= {"disagreements": ind.disagreements, "independent_calls": ind.calls,
                   "independent_entries": [o.raw for o in ind.own.values()]}
    return report


def text_of(content: Any) -> str:
    """A message's content as text (content parts joined)."""
    return content if isinstance(content, str) else " ".join(
        p.get("text", "") for p in content or [] if isinstance(p, dict))


class Evidence:
    def __init__(self, cfg: Config, llm: LLMClient, checks: bool):
        self.cfg = cfg.evidence
        self.verifier = cfg.verifier  # arithmetic and checker settings, run on a written answer as on the draft
        self.checks = checks  # the draft was checked (the verifier is on)
        self.llm = llm
        self.context = cfg.context_tokens
        self.max_tokens = cfg.model_backend.max_tokens
        self.chars_per_token = cfg.model_backend.chars_per_token
        tb = cfg.reasoning_policy.thinking_budget  # an item call thinks up to the cap, then has room for its JSON;
        room = {"max_tokens": tb.max_tokens + self.cfg.item_answer_tokens} if tb.field else {}
        if tb.field and tb.enabled:  # the budget itself is sent only while the thinking budget is switched on
            room = {tb.field: tb.max_tokens, **room}
        self.item_request = {**room, **self.cfg.item_request}  # without the field: the old setup, model's max_tokens

    def triggered(self, question: str, route: Route | None = None) -> list[tuple[str, str]]:
        """The items the last user message lists, when there are enough to run the ledger; else []. `route`: the
        answer's applying route, None without one; a route that may not start a ledger (Route.may_start_ledger, an
        audit only) gives []."""
        if route is not None and not route.may_start_ledger():
            return []
        items = listed_items(question, self.cfg.min_items)
        return items if len(items) >= self.cfg.min_items else []

    def _fits(self, messages: list[dict[str, Any]], request: dict[str, Any]) -> bool:
        return estimate_tokens(messages, self.chars_per_token) <= self.context - (
            request.get("max_tokens") or self.max_tokens)

    async def _ask(self, messages: list[dict[str, Any]], request: dict[str, Any],
                   stage_name: str) -> tuple[str | None, str]:
        """(reply, problem): the reply text, or None and why there is none; a reply cut at its token limit comes
        with CUT (a JSON reader reads it as before, a cut object being no object; the writer takes it as no
        answer). `stage_name` names the call in an open stage log."""
        if not self._fits(messages, request):
            return None, TOO_LONG
        try:
            reply, finish = await complete(self.llm, messages, request, stage_name)
        except (UpstreamError, httpx.HTTPError) as e:
            log.error("evidence ledger call failed: %s", e)
            return None, f"failed: {e}"
        return reply, CUT if finish == LENGTH else ""

    async def run(self, turns: list[dict[str, Any]], items: list[tuple[str, str]], draft: str,
                  tools: str, route: Route | None = None) -> AsyncIterator[dict | Settled]:
        """Yield reasoning lines, then Settled (the answer and the report). `turns`: the conversation the model
        saw; `items`: the listed items; `draft`: the checked draft; `tools`: the tool results as text; `route`: the
        answer's applying route, None without one (a route that does not check claims, Route.checks_claims, runs no
        domain checker on a written answer)."""
        question = next((text_of(m["content"]) for m in reversed(turns) if m["role"] == "user"), "")
        conversation = "\n\n".join(f"{m['role']}: {text_of(m.get('content'))}" for m in turns)
        listed = "".join(f"{i}: {t}\n" for i, t in items)
        head = f"Conversation:\n{conversation}\n\nItems listed in the last message:\n{listed}\n"
        user = head + (f"Tool results:\n{tools}\n\n" if tools else "") + f"Draft answer:\n{draft}"
        messages = [{"role": "system", "content": self.cfg.ledger_prompt}, {"role": "user", "content": user}]
        yield _say(f"\n\nEvidence ledger: {len(items)} listed items\n")
        if tools and not self._fits(messages, self.cfg.ledger_request):
            messages[1]["content"] = head + f"Draft answer:\n{draft}"
            yield _say("- tool results left out (context budget)\n")
        reply, problem = await self._ask(messages, self.cfg.ledger_request, "ledger")
        parsed = parse_ledger(reply, items) if reply is not None else None
        if parsed is None:
            why = f"no readable ledger ({problem or 'not valid JSON'})"
            yield _say(f"- {why}; the answer stays as drafted\n")
            yield Settled(draft, _report([], [], [], False, why))
            return
        entries, skipped = parsed
        if gone := missing(entries, skipped, items):
            yield _say(f"- no entry for {', '.join(gone)}; asking again\n")
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": self.cfg.repair_prompt.replace("{missing}", ", ".join(gone))}]
            more, _ = await self._ask(messages, self.cfg.ledger_request, "ledger_repair")
            wanted = {key(i) for i in gone}
            if more and (extra := parse_ledger(more, items)):
                entries += [e for e in extra[0] if key(e.id) in wanted]
                skipped += [s for s in extra[1] if key(s) in wanted]
            if gone := missing(entries, skipped, items):
                yield _say(f"- still no entry for {', '.join(gone)} (not yet judged)\n")
        if (v := self.verifier).arithmetic_check and (dropped := wrong_computations(
                entries, v.arithmetic_rel_tol, v.arithmetic_prefixes, v.arithmetic_strict_parse, v.arithmetic_max_change,
                question if v.keep_quotes else "", v.arithmetic_latex)):
            yield _say("".join(dropped))
        changed, ind, added = settle(entries, self.cfg.strong_words), None, []
        if self.cfg.independent:
            ind = _Independent()
            async for line in self._independent(conversation, items, skipped, entries, tools, ind):
                yield line
            ind.disagreements, added = compare(entries, ind.own)
            gone = [i for i in gone if key(i) not in ind.own]
            changed = [e for e in entries if e.status != e.claimed]
            yield _say(f"- {len(ind.own)} judged independently, {ind.disagreements} disagree with the ledger"
                       + (f"; {', '.join(e.id for e in added)} judged independently only" if added else "") + "\n")
        if changed:
            yield _say("".join(f"Evidence: {e.id} {e.status} ({e.why}; model said {e.claimed})\n" for e in changed))
        elif not gone and not added:
            yield _say(f"- {len(entries)} items, no status changed: the answer stays as drafted\n")
            yield Settled(draft, _report(entries, skipped, gone, False, ind=ind))
            return
        if not self.cfg.writer:  # the ledger only reports: the answer stays the checked draft
            yield _say("- writer off: the answer stays as drafted\n")
            yield Settled(draft, _report(entries, skipped, gone, False, "writer off", ind))
            return

        messages = [{"role": "system", "content": self.cfg.writer_prompt},
                    {"role": "user", "content": f"Request:\n{question}\n\nSettled ledger:\n"
                                                f"{render(entries, skipped, gone)}\n\nDraft answer:\n{draft}"}]
        written, problem = await self._ask(messages, self.cfg.writer_request, "writer")
        answer = "" if problem else (written or "").strip()  # a reply cut at its token limit replaces nothing
        if not answer:
            why = f"no answer written ({problem or 'empty reply'})"
            yield _say(f"- {why}; the answer stays as drafted\n")
            yield Settled(draft, _report(entries, skipped, gone, False, why, ind))
            return
        yield _say("- answer written from the settled ledger\n")
        if self.checks:
            lines, v = [], self.verifier
            if v.arithmetic_check:
                with stage("arithmetic", CHECK):
                    answer, fixed, _ = fix_arithmetic(answer, v.arithmetic_rel_tol, v.arithmetic_prefixes,
                                                      question if v.keep_quotes else "", v.arithmetic_strict_parse,
                                                      v.arithmetic_max_change, latex=v.arithmetic_latex)
                lines += [f"- arithmetic: {a['expression']} = {a['stated']} → {a['fixed']}\n"
                          for a in fixed if "note" not in a]
            names = v.checkers if route is None or route.checks_claims() else []  # the domain checkers need sources
            with stage("checkers", CHECK) if names else nullcontext():
                answer, found = run_checkers(answer, names, question, v.keep_quotes, v.checkers_clear_only)
            lines += [f"- {c['checker']}: {c['text']!r} → {c['fixed']!r}\n" for c in found if c["fixed"] is not None]
            if lines:
                yield _say("".join(lines))
        yield Settled(answer, _report(entries, skipped, gone, True, ind=ind))

    async def _independent(self, conversation: str, items: list[tuple[str, str]], skipped: list[str],
                           entries: list[Entry], tools: str, ind: _Independent) -> AsyncIterator[dict]:
        """Judge each listed item the ledger did not skip or settle as unverified (up to `independent_max_items`)
        in its own call, from the conversation and the tool results only (never the draft or the ledger); settle
        the entries by the same rules into `ind.own`. An unreadable or failed reply leaves that item out. An item
        already unverified ends unverified whatever its judgment says (R-f), so it gets no call."""
        status = {key(e.id): e.status for e in entries}
        done, cap = {key(s) for s in skipped}, self.cfg.independent_max_items
        todo = [i for i in items if key(i[0]) not in done and status.get(key(i[0])) != UNVERIFIED]
        if already := [i for i, _ in items if key(i) not in done and status.get(key(i)) == UNVERIFIED]:
            yield _say(f"- {', '.join(already)}: unverified in the ledger already, which no independent judgment"
                       " can change; the ledger's judgment stays\n")
        yield _say(f"Independent judgment: {len(todo[:cap])} items, one call each\n")
        if rest := todo[cap:]:
            yield _say(f"- {', '.join(i for i, _ in rest)}: over the limit of {cap}; the ledger's judgment stays\n")
        material = f"Conversation:\n{conversation}"
        full, dropped = material + (f"\n\nTool results:\n{tools}" if tools else ""), False
        for item in todo[:cap]:
            prompt = self.cfg.item_prompt.replace("{id}", item[0]).replace("{text}", item[1])
            messages = [{"role": "system", "content": prompt}, {"role": "user", "content": full}]
            if tools and not self._fits(messages, self.item_request):
                messages[1]["content"] = material
                if not dropped:
                    dropped = True
                    yield _say("- tool results left out (context budget)\n")
            reply, problem = await self._ask(messages, self.item_request, "independent")
            if problem != TOO_LONG:
                ind.calls += 1
            if (e := parse_entry(reply, item, items) if reply is not None else None) is None:
                yield _say(f"- {item[0]}: no readable independent judgment ({problem or 'no JSON object with a status'})"
                           "; ignored\n")
            else:
                ind.own[key(e.id)] = e
        if (v := self.verifier).arithmetic_check and (wrong := wrong_computations(
                list(ind.own.values()), v.arithmetic_rel_tol, v.arithmetic_prefixes, v.arithmetic_strict_parse,
                v.arithmetic_max_change, conversation if v.keep_quotes else "", v.arithmetic_latex)):
            yield _say("".join(f"- independent: {line[2:]}" for line in wrong))
        settle(list(ind.own.values()), self.cfg.strong_words)
