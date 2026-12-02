"""The orchestrator's tool loop (ReAct): look facts up with the generated tools, then answer with sources.

`Agent.run(history)` yields `{"reasoning_content": ...}` deltas (thinking, tool steps, the draft, the
verification) while it works, a `{"draft": ...}` and, after the answer as one `{"content": ...}`, a
`{"verification": report}` for in-process callers, then `{"finish_reason": ...}`. Only standard OpenAI chat fields are used (D-003),
so any backend with tool support works. As a safety net, tool calls a chat template wrote as text are read with the
configured patterns (`reasoning_policy.tool_call_markup`), and an empty or tool-call-only answer is asked for again once
(written calculations are run first); an answer cut off where a call was removed or at its token limit gives way to
the most complete one.
With `evidence.enabled`, a message that lists items to judge then goes through the evidence ledger (evidence.py).
With `routing.enabled`, the router call (router.py) comes first, and its route follows the tool rounds as a
`{"route": ...}` item for in-process callers and a line of the reasoning. With `routing.apply` too, the route decides
the reasoner's prompt (the parts it meets), its tools and, for chat, its request, and the checks: a chat route gets
none, the claim checks need `sources`, the evidence ledger an audit. With `web.enabled`, the web route
(Route.may_search_web) is offered the web search: its claims are judged against the web passages they cite, and it
runs no ledger.
Every part the loop adds to a plain model call has a config switch (the system prompt, the tool prompt, each tool,
the thinking budget, the checks, the removal of [S#] markers): with all of them off, the request is the
conversation with the model's sampling, and the answer is the reply.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from .config import Config, PromptPart, ThinkingBudgetConfig, ToolCallMarkup
from .evidence import _LOOKALIKE, Evidence, Settled, listed_items
from .llm import LENGTH, PER_MESSAGE, LLMClient, UpstreamError, estimate_tokens, safe_prefix, safe_tokens
from .router import Route, Router
from .tools import CALC_TOOLS, CALCULATE, COMPUTE, SEARCH_WEB, Knowledge, Sources
from .verifier import CUT, Verification, Verifier, calculator_results, read_numbers, strip_cites

log = logging.getLogger(__name__)

DRAFT_MARK = "\n\nDraft answer:\n"
CUT_NOTE = "\n[... shortened: context budget]"
NO_ANSWER = "**The answer could not be completed:** the model returned no answer. Please send the question again."


def _question(history: list[dict[str, Any]]) -> str:
    """The last user message as text (content parts joined)."""
    for m in reversed(history):
        if m["role"] == "user":
            c = m["content"]
            return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""


def thinking_budget(question: str, tb: ThinkingBudgetConfig) -> int:
    """Thinking tokens for the reasoner calls of one answer: min_tokens + (max_tokens - min_tokens) x share, where
    the share (at most 1) adds up each signal's weight x level: the question's characters, the numbers written
    in it and its enumerated parts or requested answer lines."""
    counts = ((tb.chars, len(question)), (tb.numbers, len(read_numbers(question))),
              (tb.items, len(re.findall(tb.item_pattern, question))))
    share = min(1.0, sum(signal.weight * signal.level(n) for signal, n in counts))
    return round(tb.min_tokens + (tb.max_tokens - tb.min_tokens) * share)


def unscaled_room(tb: ThinkingBudgetConfig, max_tokens: int) -> int:
    """`max_tokens` of a reasoner call that carries no thinking budget: the room of a full budget when the backend
    takes budgets (a field is configured: thinking then runs up to the backend's own cap and the answer keeps its
    room), else the model's `max_tokens` (the old setup). The eval's bare arm sends the same."""
    return tb.max_tokens + tb.answer_tokens if tb.field else max_tokens


def _joined(base: str, separator: str, more: str) -> str:
    """`more` after `base`; an empty base leaves no separator behind."""
    return f"{base.rstrip()}{separator}{more}" if base.strip() else more


def _cut_of(prompt: str, parts: list[PromptPart]) -> bool:
    """The parts, joined as they are sent, say the prompt's words in its order (white space apart); the parts tagged
    `web` are additions, not cuts, and are left out."""
    return "".join(p.text for p in parts if p.when != "web").split() == prompt.split()


def _web_parts(parts: list[PromptPart]) -> str:
    """The parts tagged `web`, joined as they are sent: what follows a prompt of one's own when the web search is
    offered."""
    return "".join(p.text for p in parts if p.when == "web")


@dataclass
class _Call:
    id: str = ""
    name: str = ""
    arguments: str = ""


@dataclass
class _Reply:
    content: str = ""
    calls: dict[int, _Call] = field(default_factory=dict)
    finish: str | None = None
    prompt_tokens: int | None = None  # the stream's usage, when the backend sent one

    def add_fragment(self, frag: dict[str, Any]) -> None:
        call = self.calls.setdefault(frag.get("index", len(self.calls)), _Call())
        call.id = frag.get("id") or call.id
        fn = frag.get("function") or {}
        call.name += fn.get("name") or ""
        call.arguments += fn.get("arguments") or ""

    def tool_calls(self) -> list[dict[str, Any]]:
        return [
            {"id": c.id or f"call_{i}", "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for i, c in sorted(self.calls.items())
        ]


class _Markup:
    """Tool calls the model wrote as text, read with the patterns of reasoning_policy.tool_call_markup."""

    def __init__(self, cfg: ToolCallMarkup):
        self.call, self.function, self.parameter = (re.compile(p, re.S) for p in (cfg.call, cfg.function, cfg.parameter))

    def split(self, text: str) -> tuple[list[dict[str, Any]], str]:
        """(one tool call per call written in the text, the text without them); an unreadable call has no name."""
        calls = []
        for i, m in enumerate(self.call.finditer(text)):
            name, args = self._read(m.group(0))
            calls.append({"id": f"call_{i}", "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        return calls, self.call.sub("", text).strip()

    def cut(self, text: str) -> bool:
        """The text ends in a written call: without it, it ends where the call was."""
        ends = [m.end() for m in self.call.finditer(text)]
        return bool(ends) and not text[ends[-1]:].strip()

    def _read(self, call: str) -> tuple[str, dict[str, Any]]:
        if f := self.function.search(call):
            return f.group(1), dict(self.parameter.findall(call, f.end()))
        try:  # JSON {"name": ..., "arguments": {...}}
            data = json.loads(call[call.find("{"):call.rfind("}") + 1])
            name, args = data["name"], data.get("arguments", {})
            args = json.loads(args) if isinstance(args, str) else args
        except (ValueError, TypeError, KeyError, AttributeError):
            return "", {}
        return (name, args) if isinstance(name, str) and isinstance(args, dict) else ("", {})


class Agent:
    def __init__(self, cfg: Config, llm: LLMClient, knowledge: Knowledge):
        self.policy = cfg.reasoning_policy
        self.llm = llm
        self.knowledge = knowledge
        verify = self.policy.enable_multi_hop_verification and knowledge.available  # the store, not an offered tool
        self.verifier = Verifier(cfg, llm, knowledge) if verify else None
        self.annotated = cfg.verifier.answer_style == "annotated"
        self.strip_ids = cfg.verifier.strip_source_ids
        self.context = cfg.context_tokens
        self.max_tokens = cfg.model_backend.max_tokens  # per call without a thinking budget (and with field "")
        self.chars_per_token = cfg.model_backend.chars_per_token
        self.keep = self.policy.keep_conversation  # the budget keeps the conversation (_share, _estimate, the retry)
        self.usage = (cfg.model_backend.usage_request or {}) if self.keep else {}  # merged into the reasoner's calls
        self.too_long = re.compile(cfg.model_backend.too_long_error)
        self.heads: dict[tuple[str, tuple[str, ...]], int] = {}  # head -> the smallest prompt_tokens reported with it
        self.markup = _Markup(self.policy.tool_call_markup) if self.policy.text_tool_calls else None
        self.evidence = Evidence(cfg, llm, checks=self.verifier is not None) if cfg.evidence.enabled else None
        self.min_items = cfg.evidence.min_items  # named items that make the whole list (listed_items)
        self.router = Router(cfg, llm, knowledge) if cfg.routing.enabled else None
        r = cfg.routing
        self.routing = r if r.enabled and r.apply else None  # a route applies: it decides the prompt and the tools
        self.own: set[str] = set()  # prompts of one's own (not cut into their parts): a routed call carries them whole
        for key, parts in (("system_prompt", "system_parts"), ("tool_prompt", "tool_parts")):
            if self.routing and not _cut_of(getattr(self.policy, key), getattr(r, parts)):
                self.own.add(key)
                log.warning("reasoning_policy.%s does not say what routing.%s says: routed calls carry it whole, so"
                            " its text is not sent by need", key, parts)

    def _system(self, route: Route | None, tools: list[dict[str, Any]]) -> str:
        """The system message: the system prompt, after a blank line the tool prompt when tools are offered, on the
        next line the compute prompt when the compute tool is. With a route, the parts it meets stand in place of a
        prompt that is not one's own (a tool part only with a tool it instructs; `web` and `no_web` by whether the
        web search is offered); a prompt of one's own is sent whole, with the `web` parts after it when the web
        search is offered. A part not sent leaves no separator behind."""
        p = self.policy
        names = {t["function"]["name"] for t in tools}
        web = SEARCH_WEB in names
        system = p.system_prompt if p.use_system_prompt else p.bare_system_prompt
        tool_text = p.tool_prompt if tools and p.use_tool_prompt else ""
        if route is not None and p.use_system_prompt:
            if "system_prompt" not in self.own:
                system = "".join(part.text for part in self.routing.system_parts if route.meets(part.when, web))
            elif web and (more := _web_parts(self.routing.system_parts)):
                system = _joined(system, "\n", more)
        if route is not None and tool_text:
            if "tool_prompt" not in self.own:
                has = {"sources": bool(names - {*CALC_TOOLS, SEARCH_WEB}),  # what a part instructs
                       "calculation": CALCULATE in names}
                tool_text = "".join(part.text for part in self.routing.tool_parts
                                    if route.meets(part.when, web) and has.get(part.when, True))
            elif web and (more := _web_parts(self.routing.tool_parts)):
                tool_text = _joined(tool_text, "\n", more)
        if tool_text:
            system = _joined(system, "\n\n", tool_text)
        if COMPUTE in names:
            system = _joined(system, "\n", p.compute_prompt)
        return system

    def _calculations(self, written: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The calculate calls among calls written as text that cannot run as a round: run anyway (plain code), when
        the calculator is among the answer's tools."""
        run = self.policy.run_written_calculations and any(t["function"]["name"] == CALCULATE for t in tools)
        return [c for c in written if c["function"]["name"] == CALCULATE] if run else []

    async def _run_tool(self, messages: list[dict[str, Any]], call: dict[str, Any], sources: Sources,
                        budget: int, tools: list[dict[str, Any]],
                        round_tools: list[dict[str, Any]] | None = None) -> tuple[str, bool]:
        """Run one tool call and append its result, shortened to fit the prompt budget of the call that reads it:
        (the result lines for the reasoning, whether the result fitted). A configured tool that is not among the
        answer's tools (the route does not keep it) is not run: it gets the error of an unknown tool. The web search
        is awaited, and runs only when the round offers it (`round_tools`, default the answer's tools: not in a
        calculator-only round); where the answer has no web search, Knowledge.run answers it as an unknown tool, as
        with the web off."""
        fn = call["function"]
        offered = [t["function"]["name"] for t in tools]
        now = offered if round_tools is None else [t["function"]["name"] for t in round_tools]
        if fn["name"] == SEARCH_WEB and SEARCH_WEB in offered:
            if SEARCH_WEB in now:
                result, lines, _ = await self.knowledge.run_web(fn["arguments"], sources)
            else:  # a round that does not offer it
                why = f"unknown tool {SEARCH_WEB!r}; available: {', '.join(now) or 'none'}"  # Knowledge's wording
                result, lines = f"Error: {why}", [f"error: {why}"]
        elif fn["name"] not in offered and fn["name"] != SEARCH_WEB and any(
                t["function"]["name"] == fn["name"] for t in self.knowledge.tools):
            why = f"unknown tool {fn['name']!r}; available: {', '.join(offered) or 'none'}"  # Knowledge's wording
            result, lines = f"Error: {why}", [f"error: {why}"]
        else:
            result, lines, _ = self.knowledge.run(fn["name"], fn["arguments"], sources)
        shown = "".join(f"- {line}\n" for line in lines) + "\n"
        message = {"role": "tool", "tool_call_id": call["id"], "content": ""}
        if self.keep:  # the room by the safe count: the longest start of the result that it counts within the room
            left = budget - self._estimate([*messages, message], tools)
            fits = left >= 0 and len(safe_prefix(result, left, self.chars_per_token)) == len(result)
            if not fits:
                left = budget - self._estimate([*messages, {**message, "content": CUT_NOTE}], tools)
                result = safe_prefix(result, left, self.chars_per_token) + CUT_NOTE
        else:
            room = int((budget - self._estimate([*messages, message], tools)) * self.chars_per_token)
            fits = len(result) <= room
            if not fits:
                result = result[: max(0, room - len(CUT_NOTE))] + CUT_NOTE
        if not fits:
            shown += "- (result shortened to fit the context; no more lookups)\n\n"
        messages.append({**message, "content": result})
        return shown, fits

    def _estimate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], strict: bool = False) -> int:
        """Prompt tokens of a call with these messages, counting the tools offered in the answer. With
        keep_conversation: the head (the system message, if the messages start with one, and the tools) as the
        smaller of today's estimate and the smallest prompt the backend reported with it, the allowance per message
        once for the request (the template's prompt for the reply), then each later message by _count."""
        if not self.keep:
            return estimate_tokens(messages, self.chars_per_token, tools)
        n = 1 if messages and messages[0]["role"] == "system" else 0
        head = estimate_tokens(messages[:n], self.chars_per_token, tools)  # the application's own prose and schemas
        if (measured := self.heads.get(_head(messages[:n], tools))) is not None:
            head = min(head, measured)
        return head + PER_MESSAGE + sum(self._count(m, strict) for m in messages[n:])

    def _count(self, message: dict[str, Any], strict: bool = False) -> int:
        """One message of the conversation with keep_conversation: by the safe count, or with `strict` (after a
        refusal for length) every character as one token."""
        return estimate_tokens([message], 1) if strict else safe_tokens([message], self.chars_per_token)

    def _fit_history(self, head: list[dict[str, Any]], history: list[dict[str, Any]],
                     budget: int, tools: list[dict[str, Any]], strict: bool = False) -> list[dict[str, Any]]:
        """Drop the oldest turns until the system message (`head`, empty without one) + history use at most half
        of the prompt budget (the rest is for tool results); what remains starts with a user message, and the last
        message is always kept. With keep_conversation the share follows the tools offered (_share), `strict` keeps
        the half and counts every character of the history as one token, and each message is counted once."""
        history = list(history)
        if self.keep:
            room = budget // 2 if strict else _share(budget, tools)
            counts = [self._count(m, strict) for m in history]
            total, start = self._estimate(head, tools) + sum(counts), 0
            while len(history) - start > 1 and total > room:
                total, start = total - counts[start], start + 1
                while len(history) - start > 1 and history[start]["role"] != "user":
                    total, start = total - counts[start], start + 1
            return history[start:]
        while len(history) > 1 and self._estimate([*head, *history], tools) > budget // 2:
            history.pop(0)
            while len(history) > 1 and history[0]["role"] != "user":
                history.pop(0)
        return history

    async def run(self, history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        route = await self.router.route(history) if self.router else None  # never fails: a failed call falls back
        routed = route if self.routing else None  # the route applies (routing.apply)
        # The tools of this answer; the web search only on an applying web route (Route.keeps), never without a route.
        tools = (routed.keeps(self.knowledge.tools) if routed
                 else [t for t in self.knowledge.tools if t["function"]["name"] != SEARCH_WEB])
        web = any(t["function"]["name"] == SEARCH_WEB for t in tools)  # the web route with web.enabled
        system = self._system(routed, tools)
        tb = self.policy.thinking_budget  # one budget for every reasoner round; the retry and the checks get none
        thinking: dict[str, Any] = {}
        shrunk = ""
        chat = routed is not None and routed.request_type == "chat"
        scaled = bool(tb.field) and tb.enabled and not chat
        if chat:  # no thinking budget: the answer's room alone, then the chat request (e.g. thinking off)
            thinking = {**({"max_tokens": tb.answer_tokens} if tb.field else {}), **self.routing.chat_request}
        elif scaled:  # this answer's reasoner calls may write the budget plus the answer room
            think = thinking_budget(_question(history), tb)
            thinking = {tb.field: think, "max_tokens": think + tb.answer_tokens}
        elif tb.field:  # no budget sent: the backend's own cap, and the room a full budget gets
            thinking = {"max_tokens": unscaled_room(tb, self.max_tokens)}
        budget = self.context - (thinking.get("max_tokens") or self.max_tokens)  # prompt tokens a reasoner call may use
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}] if system.strip() else []
        head = list(messages)  # the system message, if any
        turns = self._fit_history(head, history, budget, tools)
        messages += turns
        need = self._estimate(messages, tools)
        if scaled and need > budget:  # a long question: think less, down to min_tokens, rather than refuse it
            fit = max(tb.min_tokens, self.context - need - tb.answer_tokens)
            if fit < thinking[tb.field]:
                thinking, shrunk = {tb.field: fit, "max_tokens": fit + tb.answer_tokens}, " (shrunk to fit the prompt)"
                budget = self.context - thinking["max_tokens"]
        if need > budget:
            yield {"content": f"The question is too long for the model's context (about {need} tokens; at most"
                              f" {budget} fit). Please shorten it."}
            yield {"verification": {}}
            yield {"finish_reason": "stop"}
            return
        sources = Sources()
        calc_rounds = self.policy.max_calc_rounds
        calc_only = [t for t in tools if t["function"]["name"] in CALC_TOOLS] if calc_rounds else []
        rounds, calcs, room_left, ask_again, refitted = 0, 0, True, False, False
        while True:
            lookups_left = rounds < self.policy.max_search_depth
            calcs_left = bool(calc_only) and calcs < calc_rounds
            may_call = bool(tools) and room_left and (lookups_left or calcs_left)
            offered = tools if lookups_left or not calc_only else calc_only  # lookups used up: the calculator alone
            fields: dict[str, Any] = {**self.usage, **({"tools": offered} if tools else {})}  # the retry's too
            if tools and not may_call:
                fields["tool_choice"] = "none"
            if (prompt := self._estimate(messages, tools)) > budget:  # only by the few chars of a cut note
                fields["max_tokens"] = self.context - prompt
            reply = _Reply()
            call = self._call(messages, {**thinking, **fields}, reply, "reasoner")  # a lowered max_tokens wins
            try:
                async for delta in call:
                    yield delta
            except UpstreamError as e:  # raised before the first chunk: nothing of this call was yielded
                if not (self.keep and not refitted and rounds == calcs == 0 and e.status in (400, 413)
                        and self.too_long.search(e.message)):
                    raise
                refitted = True  # refused for length: once more, every character of the history counted as a token
                turns = self._fit_history(head, history, budget, tools, strict=True)
                messages = [*head, *turns]
                continue
            finally:
                await call.aclose()
            sent = fields.get("tools", [])
            if (self.keep and reply.prompt_tokens and "tool_choice" not in fields
                    and reply.prompt_tokens * 8 >= estimate_tokens(messages, 1, sent) - PER_MESSAGE * len(messages)):
                # a real prompt holds its head, so the smallest one reported bounds it (not after tool_choice "none":
                # a backend may leave the tools out of such a prompt; not a report below an eighth of the request's
                # characters, which no text reaches: a backend that counts only what it read anew after a cache hit)
                key = _head(head, sent)
                self.heads[key] = min(reply.prompt_tokens, self.heads.get(key, reply.prompt_tokens))
            calls = reply.tool_calls() if may_call else []
            cut = final = False
            if not calls and self.markup:
                written, rest = self.markup.split(reply.content)
                if written:  # the template's tool-call text in the reply: run it if allowed, else drop it and ask again
                    names = {t["function"]["name"] for t in offered}
                    run = may_call and all(c["function"]["name"] in names for c in written)
                    calc = [] if run else self._calculations(written, tools)  # run all the same, then ask again
                    note = "run" if run else f"{_fate(written, calc)}, final answer asked again"
                    yield {"reasoning_content": f"\n\n> tool call written as text: {note}\n"}
                    cut, final = self.markup.cut(reply.content), bool(calc)
                    calls, reply.content, ask_again = (written if run else calc), rest, not run
            if not calls:
                break
            if calcs_left and (not lookups_left or all(c["function"]["name"] in CALC_TOOLS for c in calls)):
                calcs += 1
            else:
                rounds += 1
            messages.append({"role": "assistant", "content": reply.content or None, "tool_calls": _sendable(calls)})
            for c in calls:
                fn = c["function"]
                yield {"reasoning_content": f"\n\n> {fn['name']}({_show_args(fn['arguments'])})\n"}
                shown, fits = await self._run_tool(messages, c, sources, budget, tools, offered)
                room_left = room_left and fits  # a shortened result: no further tool rounds after this one
                yield {"reasoning_content": shown}
            if final:
                break
        if self.keep:  # the earlier messages sent, after the rounds like the route (for in-process callers) and a line
            given = max((i for i, m in enumerate(history) if m["role"] == "user"), default=len(history))
            kept = max(0, given - (len(history) - len(turns)))  # the history is trimmed from its start
            yield {"history": {"given": given, "kept": kept}}  # the server forwards only text fields
            if kept < given:
                yield {"reasoning_content": f"\n\n> history: {given - kept} of {given} earlier messages left out"
                                            " (context budget)\n"}
        if route is not None:  # after the rounds too: the first item stays the reasoner's (its reasoning or failure)
            yield {"route": route.item()}  # for in-process callers (evals); the server forwards only text fields
            yield {"reasoning_content": route.line()}
        if scaled:  # after the rounds, so the first reasoning delta is still the model's own
            yield {"reasoning_content": f"\n\n> thinking budget: {thinking[tb.field]} tokens{shrunk}\n"}
        text = reply.content.strip()
        if not text and self.policy.empty_answer_retry and not ask_again:
            yield {"reasoning_content": "\n\n> empty answer: final answer asked again\n"}
            ask_again = True
        if ask_again:  # without tools, from the conversation so far; once more after a calculation written in it
            ask = list(messages)
            first = thinking if chat else {}  # a chat retry: its first call's max_tokens and chat request
            fields = {**first, **fields, **({"tool_choice": "none"} if tools else {}),
                      **self.policy.answer_retry_request}
            tried = [("the draft", text, cut, reply)]
            for name in ("the retry", "the answer after its calculation"):
                ask.append({"role": "user", "content": self.policy.answer_retry_prompt})
                # the retry has no budget: max_tokens as configured, if it fits
                room = self.context - self._estimate(ask, tools)
                if (fields.get("max_tokens") or self.max_tokens) > room:  # a null max_tokens is not sent
                    fields["max_tokens"] = room
                retry = _Reply()
                call = self._call(ask, fields, retry, "answer_retry")
                try:
                    async for delta in call:
                        yield delta
                finally:
                    await call.aclose()
                written, again = self.markup.split(retry.content) if self.markup else ([], retry.content.strip())
                calc = self._calculations(written, tools) if len(tried) == 1 else []  # one more call at most
                if written:  # the retry's written calls are never dropped silently
                    note = _fate(written, calc) + (", final answer asked once more" if calc else "")
                    yield {"reasoning_content": f"\n\n> tool call written as text in the retry: {note}\n"}
                tried.append((name, again, bool(written) and self.markup.cut(retry.content), retry))
                if not calc:
                    break
                ask.append({"role": "assistant", "content": again or None, "tool_calls": _sendable(calc)})
                for c in calc:
                    fn = c["function"]
                    yield {"reasoning_content": f"\n\n> {fn['name']}({_show_args(fn['arguments'])})\n"}
                    shown, _ = await self._run_tool(ask, c, sources, self.context - self.max_tokens, tools)
                    yield {"reasoning_content": shown}
            name, text, cut, reply = tried[-1]
            if not text:
                yield {"reasoning_content": "\n\n> no answer on the retry\n"}
            # Never a fragment that ends where a call was removed or at its token limit: the most complete answer (the
            # most listed items named, then a reply that ended over one cut at its limit, then one without a removed
            # call at its end, then the longer).
            if cut or not text or reply.finish == LENGTH:
                items = listed_items(_question(history), self.min_items)
                if ranked := [((_items_named(t[1], items), t[3].finish != LENGTH, not t[2], len(t[1])), t)
                              for t in tried if t[1]]:
                    (named, ended, complete, chars), (name, text, cut, reply) = max(ranked, key=lambda r: r[0])
                    state = CUT if not ended else "complete" if complete else "ends at a removed tool call"
                    listed = f"{named} of {len(items)} listed items, " if items else ""
                    yield {"reasoning_content": f"\n\n> answer kept: {name} ({listed}{state}, {chars} characters)\n"}
        answer, draft = text or NO_ANSWER, text
        yield {"draft": draft}  # for in-process callers (evals); the server forwards only text fields
        report: dict[str, Any] = {}
        question = _question(history)
        trail = ask if ask_again else messages  # the retry's copy holds its own tool results too
        if self.verifier and draft and not chat:  # a chat route is not checked: the draft is the answer
            check = self.verifier.verify(question, draft, sources, _calculated(trail), routed, web)
            try:
                async for item in check:
                    if isinstance(item, Verification):
                        answer, report = item.answer, item.report()
                    else:
                        yield item
            finally:
                await check.aclose()
        # No ledger on the web route: its rules may turn a verdict on evidence from a web passage, and a web source
        # never rewrites an answer.
        if self.evidence and draft and not chat and not web and (items := self.evidence.triggered(question, routed)):
            run = self.evidence.run(turns, items, answer, _tool_results(trail), routed)
            try:
                async for item in run:
                    if isinstance(item, Settled):
                        answer, report = item.answer, {**report, "ledger": item.report}
                    else:
                        yield item
            finally:
                await run.aclose()
        if self.annotated:
            yield {"content": answer + sources.source_list(answer)}
        else:  # a plain chat answer: the ids and the checks stay in the reasoning block
            yield {"content": strip_cites(answer) if self.strip_ids else answer}
        yield {"verification": report}  # for in-process callers (evals); the server forwards only text fields
        yield {"finish_reason": reply.finish or "stop"}

    async def _call(self, messages: list[dict[str, Any]], fields: dict[str, Any], reply: _Reply, stage: str):
        """Stream one model call: reasoning and the draft go out as reasoning; tool calls are collected. `stage`
        names the call in an open stage log."""
        stream = self.llm.stream_chat(messages, stage=stage, **fields)
        try:
            async for chunk in stream:
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                if text := delta.get("reasoning_content"):
                    yield {"reasoning_content": text}
                if text := delta.get("content"):
                    if not reply.content:
                        yield {"reasoning_content": DRAFT_MARK}
                    reply.content += text
                    yield {"reasoning_content": text}
                for frag in delta.get("tool_calls") or []:
                    reply.add_fragment(frag)
                reply.finish = choice.get("finish_reason") or reply.finish
                if isinstance(usage := chunk.get("usage"), dict) and isinstance(n := usage.get("prompt_tokens"), int):
                    reply.prompt_tokens = n if n > 0 else None  # OpenAI: in the last chunk, when the request asked
        finally:
            await stream.aclose()


def _sendable(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The calls as the history may carry them: arguments that are not JSON (cut off at the token limit) become
    `{}`, since the backend rejects every later request that holds them; the tool result says the call failed."""
    out = []
    for c in calls:
        try:
            json.loads(c["function"]["arguments"] or "{}")
            out.append(c)
        except json.JSONDecodeError:
            out.append({**c, "function": {**c["function"], "arguments": "{}"}})
    return out


def _share(budget: int, tools: list[dict[str, Any]]) -> int:
    """Prompt tokens the system message and the history may use with keep_conversation: half of the budget when a
    knowledge tool is offered (its results need the rest), three fifths otherwise; what stays free is also the
    margin for lowercase text the count cannot bound (two thirds of its real tokens at worst, measured)."""
    names = {t["function"]["name"] for t in tools}
    return budget // 2 if names - set(CALC_TOOLS) else budget * 3 // 5


def _head(system: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[str, tuple[str, ...]]:
    """A head's signature: the text of the system message (none: no head message) and the names of the tools."""
    names = tuple(t["function"]["name"] for t in tools)
    return json.dumps([m.get("content") for m in system], ensure_ascii=False), names


def _fate(written: list[dict[str, Any]], calc: list[dict[str, Any]]) -> str:
    """What became of calls written as text that could not run as a tool round."""
    if not calc:
        return "removed"
    return "calculation run" + (", other calls removed" if len(calc) < len(written) else "")


def _tool_results(messages: list[dict[str, Any]]) -> str:
    """The tool calls of the conversation with their results, as text (for the evidence ledger)."""
    calls, out = {}, []
    for m in messages:
        for c in m.get("tool_calls") or []:
            calls[c["id"]] = f"{c['function']['name']}({_show_args(c['function']['arguments'])})"
        if m["role"] == "tool":
            out.append(f"> {calls.get(m['tool_call_id'], 'tool')}\n{m['content']}")
    return "\n\n".join(out)


def _calculated(messages: list[dict[str, Any]]) -> list[float]:
    """The numbers the calculator calls of the conversation returned (verifier.calculator_results)."""
    names = {c["id"]: c["function"]["name"] for m in messages for c in m.get("tool_calls") or []}
    return [v for m in messages if m["role"] == "tool" and names.get(m["tool_call_id"]) in CALC_TOOLS
            for v in calculator_results(m["content"])]


def _items_named(text: str, items: list[tuple[str, str]]) -> int:
    """How many of the request's listed items text names: each id as written, as a whole word, Cyrillic
    look-alike letters read as Latin (`С1` names `C1`)."""
    text = text.translate(_LOOKALIKE)
    return sum(bool(re.search(rf"(?<!\w){re.escape(i.translate(_LOOKALIKE))}(?!\w)", text)) for i, _ in items)


def _show_args(arguments: str) -> str:
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return arguments
    if not isinstance(args, dict):
        return arguments
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())
