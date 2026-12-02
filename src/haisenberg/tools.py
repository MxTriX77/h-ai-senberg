"""Agent tools generated from the knowledge in the Layer 1 store (D-021), and the sources they return.

The tools follow the kinds of knowledge the store reports (`L1Store.kinds()`): one `search_knowledge`
over every text source and one `lookup_<kind>` per structured kind. Their texts come from `tools.*` in
the config. Nothing here names a specific source.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import calc, compute
from .config import Config, ConfigError
from .l1 import dense as l1_dense
from .l1.dense import DenseArticleRecord, DenseEncyclopedia
from .l1.store import STOPWORDS, L1Error, L1Store, Record
from .l2.dense import DenseIndex, DensePassageRecord, Embed, HybridSearch
from .l2.store import L2Error, L2Store, PassageRecord
from .launcher import LauncherError, Supervisor, embedding_view
from .llm import EmbeddingClient, UpstreamError
from .stages import TOOL, stage

if TYPE_CHECKING:  # the web package reads term_share from this module: it is imported where it is built (open)
    from .web import WebEvidence

log = logging.getLogger(__name__)

SEARCH = "search_knowledge"
CALCULATE = "calculate"  # built-in arithmetic tool, offered next to the knowledge tools
COMPUTE = "compute"  # built-in procedures tool (dates, lists, schedules), offered right after the calculator
CALC_TOOLS = (CALCULATE, COMPUTE)  # their rounds are calculator rounds (reasoning_policy.max_calc_rounds)
SEARCH_WEB = "search_web"  # the web plug-in's search (web.enabled), offered on the web route only (Route.keeps)
TEXT = "text"  # the kind searched by SEARCH
WEB = "web"  # the kind of a web passage among an answer's sources
ARG_CHARS = 300  # most characters of a call's arguments kept in its stage record
_CITE = re.compile(r"\[S(\d+)\]")


@dataclass
class Source:
    id: str  # "S1", "S2", ...
    kind: str
    record: Record
    passage: str  # exactly what the model was shown
    literature: bool = False  # a literature passage (Layer 2), not a reference record; a web passage too
    web: bool = False  # a web passage (haisenberg.web): evidence of the lowest rank, never the ground of a rewrite


class Sources:
    """The records retrieved for one answer, numbered S1, S2, ... in the order first seen, and how many web searches
    the answer has made (Knowledge.run_web, at most web.max_searches)."""

    def __init__(self) -> None:
        self._by_key: dict[tuple, Source] = {}
        self.items: list[Source] = []
        self.web_searches = 0

    def add(self, kind: str, record: Record, passage: str) -> tuple[Source, bool]:
        """(source, is_new); a record seen before (same citation URL and, for a literature passage, passage
        number) keeps its id."""
        key = (record.citation.url, record.citation.locator.get("passage"))
        if key in self._by_key:
            return self._by_key[key], False
        src = Source(f"S{len(self.items) + 1}", kind, record, passage, isinstance(record, PassageRecord),
                     getattr(record, "web", False) is True)  # WebPassageRecord's mark
        self._by_key[key] = src
        self.items.append(src)
        return src, True

    def get(self, sid: str) -> Source | None:
        """The source with id 'S<n>', or None if it was not issued."""
        n = int(sid[1:]) if sid[:1] == "S" and sid[1:].isdigit() else 0
        return self.items[n - 1] if 0 < n <= len(self.items) else None

    def cited(self, text: str) -> list[Source]:
        """Issued sources cited as [S#] in text, in id order."""
        found = {int(n) for n in _CITE.findall(text)}
        return [s for i, s in enumerate(self.items, 1) if i in found]

    def source_list(self, text: str) -> str:
        """The source list for the sources text cites ('' when it cites none)."""
        lines = []
        for s in self.cited(text):
            c = s.record.citation
            lines.append(f"- [{s.id}] {s.record.label()}: {c.source} ({c.version}), {c.license}, {c.url}")
        return "\n\nSources:\n" + "\n".join(lines) if lines else ""


class Knowledge:
    """The store plus the tools generated from it; no store (or depth 0) means no tools. With a literature store
    (enabled by the knowledge setting), searches also return up to retrieval.literature_k of its passages, ranked
    by BM25, or with a dense literature store too, by BM25 and embeddings fused (HybridSearch). With a dense
    encyclopedia store, the encyclopedia records of a query with a non-Latin word are ranked by BM25 and embeddings
    fused (DenseEncyclopedia). With the web plug-in (web.enabled), `search_web` is among the tools as one that can be
    offered: the route decides (Route.keeps), and it runs only through `run_web`. A tool named in
    reasoning_policy.tools_off is not offered to the model; `available` says whether the store offers knowledge at
    all, whatever is offered."""

    def __init__(self, store: L1Store | None, cfg: Config, literature: L2Store | HybridSearch | None = None,
                 dense_encyclopedia: DenseEncyclopedia | None = None, web: WebEvidence | None = None):
        self.store = store
        self.literature = literature
        self.encyclopedia = dense_encyclopedia or store
        self.literature_k = cfg.retrieval.literature_k
        self.top_k = cfg.retrieval.top_k_proofs
        self.passage_chars = cfg.retrieval.passage_chars
        self.min_share = cfg.retrieval.min_term_share
        self.min_similarity = cfg.retrieval.dense.min_similarity
        labelled = literature is not None and cfg.retrieval.label_sources  # base: no labels, no extra tool text
        self.labels = cfg.retrieval.source_labels if labelled else None
        kinds = store.kinds() if store is not None and cfg.reasoning_policy.max_search_depth > 0 else {}
        self.available = bool(kinds)  # the store offers knowledge: what the verifier needs, not an offered tool
        off = set(cfg.reasoning_policy.tools_off)
        self.domains = kinds.get(TEXT, [])
        self._kind_of: dict[str, str] = {}  # offered tool name -> kind
        self._stored: dict[str, str] = {}  # every knowledge tool the store has -> kind (the verifier's own searches)
        self.tools: list[dict[str, Any]] = []
        for kind in sorted(kinds, key=lambda k: (k != TEXT, k)):
            name = SEARCH if kind == TEXT else f"lookup_{kind}"
            self._stored[name] = kind
            if name not in off:
                self._kind_of[name] = kind
                self.tools.append(_tool(name, self.domains if kind == TEXT else None, cfg, literature=labelled))
        rounds = cfg.reasoning_policy.max_search_depth > 0
        self.web = web if web is not None and cfg.web.enabled and rounds and SEARCH_WEB not in off else None
        self.web_chars, self.max_searches = cfg.web.passage_chars, cfg.web.max_searches
        web_text = cfg.tools.get(SEARCH_WEB)
        self.none_left = web_text.none_left if web_text else ""  # the result once no web search is left
        if self.web is not None:  # after the store's tools, before the calculator's
            self.tools.append(_tool(SEARCH_WEB, None, cfg))
        built_in = self.available and CALCULATE in cfg.tools  # built in, next to the knowledge the store offers
        self.calculator = built_in and CALCULATE not in off
        if self.calculator:
            self.tools.append(_tool(CALCULATE, None, cfg, param="expressions",
                                    schema={"type": "array", "items": {"type": "string"}}))
        # switch; its texts are then required
        self.computer = built_in and cfg.reasoning_policy.compute_tool and COMPUTE not in off
        if self.computer:
            self.tools.append(_tool(COMPUTE, None, cfg, param="operations",
                                    schema={"type": "array", "items": {"type": "string"}}))

    @property
    def stored(self) -> list[tuple[str, str]]:
        """(name, kind) of every knowledge tool the store has, offered to the model or not, in the order the tools
        are generated; `domains` are the text search's."""
        return list(self._stored.items())

    @classmethod
    def open(cls, cfg: Config) -> Knowledge:
        """The stores the knowledge setting enables. Raises ConfigError when it enables a literature store that
        cannot be opened (an A/B run must never fall back to less knowledge)."""
        r, store, literature = cfg.retrieval, None, None
        try:
            store = L1Store(r.path("encyclopedia"), r.top_k_proofs)
        except L1Error as e:
            log.warning("no knowledge tools: %s", e)
        if (path := r.enabled("literature")) is not None:
            try:
                literature = L2Store(path)
            except L2Error as e:
                raise ConfigError(f"KNOWLEDGE={r.knowledge} (retrieval.knowledge) needs the literature store: {e}") from e
        if (path := r.enabled("literature_dense")) is not None:
            literature = _hybrid(cfg, literature, path)
        dense = None
        if (path := r.enabled("encyclopedia_dense")) is not None and store is not None:
            dense = _dense_encyclopedia(cfg, store, path)
        web = None
        if cfg.web.enabled:
            from .web import WebEvidence  # here: the web package imports this module

            web = WebEvidence(cfg)
        return cls(store, cfg, literature, dense, web)

    async def aclose(self) -> None:
        """Close the web plug-in's HTTP client, if any."""
        if self.web is not None:
            await self.web.aclose()

    def run(self, name: str, arguments: str, sources: Sources, k: int | None = None,
            internal: bool = False) -> tuple[str, list[str], list[str]]:
        """Run one tool call returning at most k records (default retrieval.top_k_proofs):
        (result text for the model, one line per result for the reasoning, the records' source ids). `internal`: the
        verifier's own call, which may use a knowledge tool the store has but the model is not offered. An open
        stage log gets one record per call: stage `tool`, or `research` for an internal one."""
        with stage("research" if internal else "tool", TOOL, tool=name, arguments=arguments[:ARG_CHARS]) as record:
            result, lines, ids = self._run(name, arguments, sources, k, internal)
            if record is not None:
                record["results"] = len(ids)
            return result, lines, ids

    async def run_web(self, arguments: str, sources: Sources) -> tuple[str, list[str], list[str]]:
        """Run one search_web call through the web plug-in, as `run` runs a store search: (result text for the
        model, one line per result and one per note of the search for the reasoning, the passages' source ids). A
        search that finds nothing or fails, for any reason, says so to the model and never raises (an error inside
        the plug-in is logged). Once the answer has made web.max_searches searches (`sources.web_searches`), a call
        gets tools.search_web.none_left and makes no request. An open stage log gets one `tool` record with the
        number of results and of cache misses (replay mode)."""
        with stage("tool", TOOL, tool=SEARCH_WEB, arguments=arguments[:ARG_CHARS]) as record:
            result, lines, ids, misses = await self._run_web(arguments, sources)
            if record is not None:
                record["results"], record["misses"] = len(ids), misses
            return result, lines, ids

    async def _run_web(self, arguments: str, sources: Sources) -> tuple[str, list[str], list[str], int]:
        if self.web is None:
            why = f"unknown tool {SEARCH_WEB!r}; available: {', '.join(self._kind_of) or 'none'}"
            return f"Error: {why}", [f"error: {why}"], [], 0
        why = ""  # the store tools' wording (_call)
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            why = "arguments are not valid JSON"
        else:
            if not isinstance(args, dict):
                why = "arguments must be a JSON object"
            elif not isinstance(query := args.get("query"), str) or not query.strip():
                why = "'query' must be a non-empty string"
        if why:
            return f"Error: {why}", [f"error: {why}"], [], 0
        if sources.web_searches >= self.max_searches:
            return self.none_left, [f"no web search left ({self.max_searches} made)"], [], 0
        sources.web_searches += 1
        try:
            found = await self.web.search(query)
        except Exception as e:  # inside the plug-in (the network itself never raises here): the answer goes on
            log.exception("web search %r failed", query)
            return f"Nothing found for {query!r}.", [f"lookup failed: {type(e).__name__}: {e}", "nothing found"], [], 0
        if not found.passages:
            return f"Nothing found for {query!r}.", [*found.notes, "nothing found"], [], found.misses
        blocks, lines, ids = [], [], []
        for record in found.passages:  # the label carries the mark: (web: host, fetch date)
            src, new = sources.add(WEB, record, record.passage(query, self.web_chars))
            blocks.append(f"[{src.id}] {record.label()}\n{src.passage}" if new
                          else f"[{src.id}] {record.label()} (shown above)")
            lines.append(f"[{src.id}] {record.label()}" + ("" if new else " (shown above)"))
            ids.append(src.id)
        return "\n\n".join(blocks), lines + found.notes, ids, found.misses

    def _run(self, name: str, arguments: str, sources: Sources, k: int | None,
             internal: bool) -> tuple[str, list[str], list[str]]:
        if name == CALCULATE and self.calculator:
            return (*_each(arguments, "expressions", lambda e: calc.run_tool(json.dumps({"expression": e}))[0]), [])
        if name == COMPUTE and self.computer:
            return (*_each(arguments, "operations", compute.run), [])
        try:
            kind, query, records = self._call(name, arguments, k or self.top_k, internal)
        except _BadCall as e:
            return f"Error: {e}", [f"error: {e}"], []
        if not records:
            return f"Nothing found for {query!r}.", ["nothing found"], []
        weak: list[str] = []
        if kind == TEXT and self.min_share > 0:  # drop hits that share little more than a word with the query
            relevant = [getattr(r, "score", None) == 0  # the store matched its title or alias
                        or isinstance(r, DensePassageRecord | DenseArticleRecord)
                        and r.similarity >= self.min_similarity  # near in meaning
                        or term_share(query, f"{r.label()} {r.passage(query, self.passage_chars)}") >= self.min_share
                        for r in records]
            weak = [f"weak match, not used: {r.label()}" for r, ok in zip(records, relevant) if not ok]
            records = [r for r, ok in zip(records, relevant) if ok]
            if not records:
                return f"Nothing relevant found for {query!r}.", [*weak, "nothing relevant found"], []
        blocks, lines, ids = [], [], []
        for record in records:
            src, new = sources.add(kind, record, record.passage(query, self.passage_chars))
            if new:
                tag = ("" if self.labels is None
                       else f"; {self.labels.literature if src.literature else self.labels.reference}")
                blocks.append(f"[{src.id}] {record.label()} ({kind}; {', '.join(record.domains)}{tag})\n{src.passage}")
                lines.append(f"[{src.id}] {record.label()}")
            else:
                blocks.append(f"[{src.id}] {record.label()} (shown above)")
                lines.append(f"[{src.id}] {record.label()} (shown above)")
            ids.append(src.id)
        return "\n\n".join(blocks), lines + weak, ids

    def _call(self, name: str, arguments: str, k: int, internal: bool = False) -> tuple[str, str, list[Record]]:
        kind = (self._stored if internal else self._kind_of).get(name)
        if kind is None:
            raise _BadCall(f"unknown tool {name!r}; available: {', '.join(self._kind_of) or 'none'}")
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            raise _BadCall("arguments are not valid JSON") from None
        if not isinstance(args, dict):
            raise _BadCall("arguments must be a JSON object")
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise _BadCall("'query' must be a non-empty string")
        try:
            if kind != TEXT:
                return kind, query, self.store.lookup(kind, query, k)
            domain = args.get("domain") or None
            if domain is not None and domain not in self.domains:
                raise _BadCall(f"unknown domain {domain!r}; use one of {', '.join(self.domains)}")
            records = self.encyclopedia.search_encyclopedia(query, k, domain)
            if self.literature is not None:
                records += self.literature.search(query, self.literature_k, domain)
            return kind, query, records
        except (L1Error, L2Error, sqlite3.Error, UpstreamError) as e:
            raise _BadCall(f"lookup failed: {e}") from e


class _BadCall(Exception):
    pass


def _hybrid(cfg: Config, store: L2Store, path) -> HybridSearch:
    """The hybrid literature search over the dense store at path. Raises ConfigError: an A/B run must never fall
    back to less knowledge."""
    e, r = cfg.embedding, cfg.retrieval
    need = f"KNOWLEDGE={r.knowledge} (retrieval.knowledge) needs the dense literature index"
    try:
        index = DenseIndex(path, e.model_id, store, r.dense.nprobe)
    except L2Error as err:
        raise ConfigError(f"{need}: {err}") from err
    return HybridSearch(store, index, _embedder(cfg, need, index, path), e.query_prefix, r.dense)


def _dense_encyclopedia(cfg: Config, store: L1Store, path) -> DenseEncyclopedia:
    """The cross-lingual encyclopedia search over the dense store at path. Raises ConfigError, as _hybrid."""
    e, r = cfg.embedding, cfg.retrieval
    need = f"KNOWLEDGE={r.knowledge} (retrieval.knowledge) needs the dense encyclopedia index"
    try:
        index = DenseIndex(path, e.model_id, store, r.dense.nprobe, "encyclopedia", l1_dense.REBUILD_COMMAND)
    except L2Error as err:
        raise ConfigError(f"{need}: {err}") from err
    return DenseEncyclopedia(store, index, _embedder(cfg, need, index, path), e.query_prefix, r.dense)


def _embedder(cfg: Config, need: str, index: DenseIndex, path) -> Embed:
    """The query embedder for the dense index at path. Starts the embedding server (or reuses one that answers) and
    embeds one probe; raises ConfigError (starting with `need`) when that fails or the dimensions differ."""
    e = cfg.embedding
    client = EmbeddingClient(e)
    try:
        if e.server.enabled:
            Supervisor(embedding_view(cfg)).start()  # tied to this process, restarted if it dies
        dim = client.embed(["probe"]).shape[1]
    except (LauncherError, UpstreamError) as err:
        raise ConfigError(f"{need} and its embedding server ({e.api_base}): {err}") from err
    if dim != index.vectors.shape[1]:
        raise ConfigError(f"{need}: the embedding backend at {e.api_base} returns {dim} dimensions, the index at"
                          f" {path} holds {index.vectors.shape[1]}; check embedding.model_id and the server's model")
    return client.embed


def term_share(query: str, text: str, skip: str = "") -> float:
    """Share of the query's content words found in the text; words of 4+ letters match on their first four
    letters (close to the store's stemming), shorter ones exactly. The query's words that are found in `skip`
    in that way are not counted."""
    def words_of(of: str) -> Callable[[str], bool]:
        have = set(re.findall(r"\w+", of.lower()))
        stems = {h[:4] for h in have if len(h) >= 4}
        return lambda w: (w[:4] in stems) if len(w) >= 4 else (w in have)

    skipped, found = words_of(skip), words_of(text)
    words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOPWORDS and not skipped(w)]
    if not words:
        return 1.0
    return sum(map(found, words)) / len(words)


def _each(arguments: str, param: str, run: Callable[[Any], str]) -> tuple[str, list[str]]:
    """A built-in list tool (`calculate`, `compute`): every entry of `param` through `run`, one result line each."""
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return "Error: arguments are not valid JSON", ["Error: arguments are not valid JSON"]
    entries = args.get(param) if isinstance(args, dict) else None
    if isinstance(entries, str):  # a list written as text ('["2 * 3", "4 / 5"]') or one entry
        try:
            listed = json.loads(entries)
        except json.JSONDecodeError:
            listed = None
        entries = listed if isinstance(listed, list) else [entries]
    if not isinstance(entries, list) or not entries:
        lines = [f"Error: '{param}' must be a non-empty list of {param}"]
    else:
        lines = [run(e) for e in entries]
    return "\n".join(lines), lines


def _tool(name: str, domains: list[str] | None, cfg: Config, param: str = "query",
          schema: dict[str, Any] | None = None, literature: bool = False) -> dict[str, Any]:
    """OpenAI function tool: parameters from code (`schema`: the main parameter's type, default string), texts
    from tools.<name> in the config (with `literature`, its `literature` text follows the description)."""
    text = cfg.tools.get(name)
    if text is None:
        raise ConfigError(f"tools.{name}: the store offers this tool but the config has no text for it")
    properties: dict[str, dict[str, Any]] = {param: schema or {"type": "string"}}
    if domains is not None:
        properties["domain"] = {"type": "string", "enum": domains}
    for key, schema in properties.items():
        if key not in text.parameters:
            raise ConfigError(f"tools.{name}.parameters.{key}: missing description")
        schema["description"] = text.parameters[key]
    description = f"{text.description} {text.literature}" if literature and text.literature else text.description
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": [param]},
        },
    }
