"""Load `config/config.yaml` (+ `.env`), interpolate ${VAR} / ${VAR:-default}, validate, resolve paths."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

CONFIG_ENV = "HAISENBERG_CONFIG"
PROFILE_ENV = "MODEL_PROFILE"  # selects config/model_cfg/<name>.yaml, merged over config/config.yaml
PROFILES_DIR = "model_cfg"  # the folder next to config.yaml that holds only the model profiles
CAP_FLAG = "reasoning-budget"  # llama_server.flags: the server's hard cap on thinking tokens
PREDICT_FLAG = "n-predict"  # llama_server.flags: the server's limit on the tokens of one reply, thinking included
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(Exception):
    """Any problem with the configuration; the message names the file, key or variable."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AppConfig(_Section):
    host: str
    port: int
    debug: bool
    keepalive_s: PositiveFloat  # streamed responses: seconds of silence before an SSE keep-alive comment


class ModelBackendConfig(_Section):
    provider: str
    api_base: str
    api_key: str
    model_id: str
    temperature: float
    seed: NonNegativeInt | None = None  # sent as `seed` when set; None (empty EVAL_SEED) = no seed
    max_tokens: int
    timeout_s: PositiveFloat | None  # read limit; None = wait as long as the backend needs
    wait_s: NonNegativeFloat  # retry a backend that refuses connections or answers 503 this long
    context_tokens: PositiveInt | None = None  # None = llama_server.ctx_size
    chars_per_token: PositiveFloat  # token estimate for the context budget
    usage_request: dict[str, Any] | None = None  # with keep_conversation: merged into the reasoner's calls; null: none
    too_long_error: str  # regex: the message of a backend's refusal for length (keep_conversation retries once)
    extra_body: dict[str, Any] = {}

    @field_validator("seed", mode="before")
    @classmethod
    def _empty_seed(cls, v: Any) -> Any:
        return None if v == "" else v

    @field_validator("too_long_error")
    @classmethod
    def _regex(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        try:
            re.compile(v)
        except re.error as e:
            raise ValueError(f"invalid regular expression: {e}") from None
        return v


class ToolCallMarkup(_Section):
    """How chat templates write a tool call as text (regular expressions; `.` also matches a newline)."""

    call: str  # one whole call, also cut off; removed from the answer
    function: str  # the tool name (group 1); a call without it is read as JSON {"name", "arguments"}
    parameter: str  # one argument: name (group 1) and value (group 2)

    @field_validator("call", "function", "parameter")
    @classmethod
    def _regex(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as e:
            raise ValueError(f"invalid regular expression: {e}") from None
        return v


class BudgetSignal(_Section):
    """One feature of the question for the thinking budget: level 0 up to `start`, 1 from `full`, linear between."""

    start: NonNegativeFloat
    full: PositiveFloat
    weight: Annotated[float, Field(ge=0, le=1)]  # its part of the share

    @model_validator(mode="after")
    def _range(self) -> BudgetSignal:
        if self.full <= self.start:
            raise ValueError("full must be greater than start")
        return self

    def level(self, count: float) -> float:
        return min(1.0, max(0.0, (count - self.start) / (self.full - self.start)))


class ThinkingBudgetConfig(_Section):
    """Thinking tokens per reasoner call: min_tokens + (max_tokens - min_tokens) x the question's share (0-1)."""

    field: str  # request field the backend reads per call (llama-server: thinking_budget_tokens); "" = send none
    enabled: bool  # false: no budget is sent and a reasoner call gets the room of a full one (max + answer tokens)
    min_tokens: PositiveInt
    max_tokens: PositiveInt
    answer_tokens: PositiveInt  # room for the answer: such a call's max_tokens is its budget plus this
    chars: BudgetSignal  # characters of the question
    numbers: BudgetSignal  # numbers written in it
    items: BudgetSignal  # enumerated parts and requested answer lines (item_pattern matches)
    item_pattern: str  # regex: one match per part or answer line

    @field_validator("item_pattern")
    @classmethod
    def _regex(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as e:
            raise ValueError(f"invalid regular expression: {e}") from None
        return v

    @model_validator(mode="after")
    def _bounds(self) -> ThinkingBudgetConfig:
        if self.min_tokens > self.max_tokens:
            raise ValueError("min_tokens must not exceed max_tokens")
        return self


class ReasoningPolicyConfig(_Section):
    system_prompt: str
    use_system_prompt: bool  # false: bare_system_prompt replaces system_prompt (layer switch)
    bare_system_prompt: str  # the system line without the suite's rules; empty = no system message
    tool_prompt: str
    use_tool_prompt: bool  # false: tools are offered without tool_prompt (layer switch)
    enable_multi_hop_verification: bool
    max_search_depth: NonNegativeInt
    tools_off: list[str]  # tools not offered although the store has them, by name as under `tools` (layer switch)
    max_calc_rounds: NonNegativeInt  # rounds of calculator calls only, not counted in max_search_depth; 0 = counted
    compute_tool: bool  # offer the compute tool (procedures) next to the calculator, with compute_prompt
    compute_prompt: str  # added after the tool prompt when the compute tool is offered
    text_tool_calls: bool  # a tool call written as text is run (rounds left) or removed and the answer asked again
    tool_call_markup: ToolCallMarkup
    empty_answer_retry: bool  # an empty final answer is asked again once
    run_written_calculations: bool  # a written calculate call that cannot run as a round is run before asking again
    answer_retry_prompt: str  # the user turn that asks again for the final answer
    answer_retry_request: dict[str, Any] = {}  # fields merged into that call (e.g. thinking off)
    thinking_budget: ThinkingBudgetConfig
    keep_conversation: bool  # the context budget: reserve by tools, the head as measured, the safe count (layer switch)

    @field_validator("system_prompt", "tool_prompt", "compute_prompt", "answer_retry_prompt")
    @classmethod
    def _not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v


class RouteConfig(_Section):
    """A route (haisenberg.router): the kind of request, and whether it needs outside facts, the offline sources and
    exact calculation."""

    request_type: str  # one of haisenberg.router.REQUEST_TYPES
    facts: bool
    sources: bool
    calculation: bool

    @field_validator("request_type")
    @classmethod
    def _known_type(cls, v: str) -> str:
        from .router import REQUEST_TYPES

        if v not in REQUEST_TYPES:
            raise ValueError(f"{v!r} is not one of {list(REQUEST_TYPES)}")
        return v


class PromptPart(_Section):
    """A part of a routed prompt (haisenberg.router): its text is sent when the route meets its `when`."""

    when: str  # one of haisenberg.router.NEEDS or WEB_NEEDS
    text: str

    @field_validator("when")
    @classmethod
    def _known_need(cls, v: str) -> str:
        from .router import NEEDS, WEB_NEEDS

        if v not in (*NEEDS, *WEB_NEEDS):
            raise ValueError(f"{v!r} is not one of {[*NEEDS, *WEB_NEEDS]}")
        return v

    @field_validator("text")
    @classmethod
    def _not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v


class RoutingConfig(_Section):
    """Request routing (haisenberg.router): one model call sorts the last user message before the reasoner."""

    enabled: bool  # the router call runs and its route is recorded (layer switch)
    apply: bool  # the route decides the reasoner's prompt parts and tools (layer switch)
    prompt: str  # the router's instructions; {sources}: one line per knowledge tool the store has
    input: str  # the router's user message; {context}: the earlier turns, {message}: the last user message
    source_line: str  # one line of {sources}: {description}, {name}, {domains}
    source_domains: str  # {domains} of the text search's line; its own {domains}: the store's domains
    none: str  # {sources} without a store, {context} without earlier turns
    cut_mark: str  # put where a long last message was cut
    request: dict[str, Any] = {}  # fields merged into the router call
    context_chars: NonNegativeInt  # last characters of the earlier turns the router sees; 0 = none
    message_chars: PositiveInt  # a longer last message is shown as its first and last halves
    fallback: RouteConfig  # the route when the call fails or its reply is not a route
    system_parts: Annotated[list[PromptPart], Field(min_length=1)]  # reasoning_policy.system_prompt cut by need
    tool_parts: Annotated[list[PromptPart], Field(min_length=1)]  # reasoning_policy.tool_prompt cut by need
    chat_request: dict[str, Any] = {}  # fields merged into the reasoner calls of a chat route

    @field_validator("prompt", "input", "source_line", "none")
    @classmethod
    def _not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v

    @field_validator("prompt", "input", "source_line", "source_domains")
    @classmethod
    def _placeholders(cls, v: str, info) -> str:
        needs = {"prompt": ("{sources}",), "input": ("{context}", "{message}"), "source_line": ("{description}",),
                 "source_domains": ("{domains}",)}[info.field_name]
        if missing := [p for p in needs if p not in v]:
            raise ValueError(f"must contain {' and '.join(missing)}")
        return v


class StoreConfig(_Section):
    """A knowledge store: its kind says which ingest script builds it and which code reads it."""

    # Layer 1 (ingest.build_l1), Layer 2 literature (ingest.build_l2), or the vectors of either (ingest.embed_l1 /
    # ingest.embed_l2, a folder)
    kind: Literal["encyclopedia", "literature", "literature_dense", "encyclopedia_dense"]
    path: Path


class SourceLabels(_Section):
    """What a tool result calls a source when a literature store is enabled (retrieval.label_sources)."""

    reference: str  # a Layer 1 record (encyclopedia article, compound, constant)
    literature: str  # a literature passage

    @field_validator("reference", "literature")
    @classmethod
    def _not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v


class DenseConfig(_Section):
    """The dense stores: how ingest.embed_l2 indexes the literature vectors (index, nprobe), and how a hybrid
    literature search or a cross-lingual encyclopedia search ranks (the rest)."""

    index: str  # FAISS index factory, e.g. 'IVF4096,PQ64'
    nprobe: PositiveInt  # index lists searched per query
    rerank: PositiveInt  # index hits re-scored exactly with the stored vectors
    candidates: PositiveInt  # length of the BM25 ranking and of the dense ranking that are fused
    rrf_k: NonNegativeInt  # reciprocal rank fusion: score = sum of 1 / (rrf_k + rank)
    # a passage of the dense ranking at least this similar (cosine) to the query passes min_term_share's filter
    min_similarity: Annotated[float, Field(ge=-1, le=1)]


class RetrievalConfig(_Section):
    raw_dir: Path
    stores: dict[str, StoreConfig]  # every knowledge store by name
    knowledge_sets: dict[str, list[str]]  # knowledge setting -> the stores it enables
    knowledge: str  # the knowledge setting in use (the A/B switch), one of knowledge_sets
    dense: DenseConfig
    layer2_chunk_chars: PositiveInt  # longest passage the Layer 2 build stores
    literature_k: PositiveInt  # most literature passages added to one search result when a literature store is enabled
    top_k_proofs: PositiveInt
    passage_chars: PositiveInt
    min_term_share: Annotated[float, Field(ge=0, le=1)]  # search hits need this share of the query's words; 0 = off
    label_sources: bool  # with a literature store enabled: results say what each source is (source_labels)
    source_labels: SourceLabels

    @field_validator("knowledge_sets")
    @classmethod
    def _sets(cls, v: dict[str, list[str]], info) -> dict[str, list[str]]:
        stores = info.data.get("stores", {})
        for name, members in v.items():
            if unknown := [m for m in members if m not in stores]:
                raise ValueError(f"{name}: unknown stores {unknown}; declared: {sorted(stores)}")
            kinds = {stores[m].kind for m in members}
            if len(kinds) < len(members):
                raise ValueError(f"{name}: at most one store of each kind")
            if "literature_dense" in kinds and "literature" not in kinds:  # the vectors index its passages
                raise ValueError(f"{name}: a literature_dense store needs a store of kind 'literature'")
            if "encyclopedia_dense" in kinds and "encyclopedia" not in kinds:  # the vectors index its articles
                raise ValueError(f"{name}: an encyclopedia_dense store needs a store of kind 'encyclopedia'")
        return v

    @field_validator("knowledge")
    @classmethod
    def _knowledge(cls, v: str, info) -> str:
        if "knowledge_sets" in info.data and v not in info.data["knowledge_sets"]:
            raise ValueError(f"{v!r} is not one of {sorted(info.data['knowledge_sets'])}")
        return v

    def path(self, kind: str) -> Path:
        """The path of the store of this kind: the enabled one, else the first declared (what a build writes)."""
        found = self.enabled(kind) or next((s.path for s in self.stores.values() if s.kind == kind), None)
        if found is None:
            raise ConfigError(f"retrieval.stores declares no store of kind {kind!r}")
        return found

    def enabled(self, kind: str) -> Path | None:
        """The path of the store of this kind that the knowledge setting enables; None if it enables none."""
        names = self.knowledge_sets[self.knowledge]
        return next((self.stores[n].path for n in names if self.stores[n].kind == kind), None)


class ToolText(_Section):
    """Model-facing texts of one agent tool; the tools themselves are generated from the store."""

    description: str
    parameters: dict[str, str] = {}
    literature: str = ""  # added to the description when a literature store is enabled (retrieval.label_sources)
    none_left: str = ""  # the result of a call beyond the tool's limit (search_web: web.max_searches)

    @field_validator("description")
    @classmethod
    def _description(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v

    @field_validator("parameters")
    @classmethod
    def _parameters(cls, v: dict[str, str]) -> dict[str, str]:
        if empty := [k for k, text in v.items() if not text.strip()]:
            raise ValueError(f"empty description for {empty}")
        return v


class VerdictWords(_Section):
    """What a verdict is made of, case ignored (verifier.consistency_keep_verdicts)."""

    stems: list[str]  # a word starting with one is a verdict word (correct, неверн …)
    negators: list[str]  # whole words that turn a verdict around (not, не …)


class VerifierConfig(_Section):
    judge_prompt: str
    rel_tol: NonNegativeFloat
    unit_checks: bool  # code checks compare a number with a record value only as the same quantity (unit, property)
    record_check: bool  # numbers and formulas of a claim are checked in code against the retrieved records
    claim_judge: bool  # one judge call rates the remaining claims (and re-searched ones); false: neither
    arithmetic_check: bool  # recompute "a × b = c" in the draft and fix wrong results
    checkers: list[str] = []  # domain checker plug-ins run on every draft (haisenberg.checkers), e.g. element_balance
    checkers_clear_only: bool  # a checker's fix that the checker doubts (maybe not its subject) is only reported
    arithmetic_rel_tol: NonNegativeFloat  # "a × b = c" in the draft is fixed when c is off by more
    arithmetic_prefixes: bool  # c may also be scaled by an SI prefix of its chain (2452 W = 2.45 kW)
    arithmetic_answer_lines: bool  # an answer line stating exactly a fixed wrong c gets the fixed value too
    carry_fixes_forward: bool  # a fixed c's old value written later gets the fixed value, then one more check
    arithmetic_strict_parse: bool  # a × 10ⁿ is one number, only whole left sides, unit conversions skipped
    arithmetic_latex: bool  # arithmetic inside LaTeX delimiters \( \) \[ \] and with \text{…} units is read too
    arithmetic_max_change: NonNegativeFloat  # a fix changing c by this factor or more, or its sign, is only reported
    skip_derived_claims: bool  # computations and labelled answer/verdict lines are never judged
    skip_labelled_claims: bool  # with skip_derived_claims: labelled lines too (false: only computations)
    computation_needs_arithmetic: bool  # only written arithmetic with its result is a computation (false: any = or <)
    claims_any_script: bool  # a sentence with a letter of any script can be a claim (false: only with a Latin letter)
    claims_in_tables: bool  # every data row of a table is a claim, read with its header (false: no table row is one)
    keep_uncorrected: bool  # a "contradicts" verdict without a correction marks the claim unverified, not removed
    ignore_prompt_echo: bool  # a judge correction repeating the judge's own instructions is ignored
    judge_minimal_edits: bool  # a judge correction is applied only as a minimal edit the cited passages state
    support_quotes: bool  # a "supports" counts only with a quote that code finds in the passage; claims get a status
    support_prompt: str  # the judge's instructions with support_quotes
    quote_min_words: PositiveInt  # a quote has at least this many words, or a number
    quote_min_share: Annotated[float, Field(ge=0, le=1)]  # ... and holds this share of the claim's words; 0 = off
    context_chars: NonNegativeInt  # with support_quotes: characters of heading and of previous sentence sent with a claim
    judge_batch: NonNegativeInt  # claims per judge call; 0 = all in one
    judge_all_sources: bool  # every waiting claim meets the sources of the answer's own lookups, cited or not
    judge_passages: PositiveInt  # with judge_all_sources: sources chosen by word share per judge call
    research_k: PositiveInt
    max_research: NonNegativeInt
    research_values_first: bool  # the re-search slots go first to claims that state a number with a unit
    request: dict[str, Any] = {}  # fields merged into every judge call
    answer_style: Literal["plain", "annotated"]  # plain chat answer, or labels + ids + sources (debugging)
    strip_source_ids: bool  # plain style: [S#] markers are removed from the final answer
    consistency_check: bool  # one review call over the whole answer and the task (conclusions vs calculations...)
    consistency_prompt: str
    consistency_quotes: bool  # a review fix needs a quoted conflicting passage of the answer that it agrees with
    consistency_keep_verdicts: bool  # the review never changes a verdict (its verdict_words), in any format
    verdict_words: VerdictWords
    keep_quotes: bool  # text the answer quotes from the task is never rewritten by checkers, judge or review
    reference_over_literature: bool  # a claim supported only by literature is not supported when a reference disagrees

    @field_validator("checkers")
    @classmethod
    def _known_checkers(cls, v: list[str]) -> list[str]:
        from .checkers import CHECKERS

        if unknown := [n for n in v if n not in CHECKERS]:
            raise ValueError(f"unknown checker {unknown}; available: {sorted(CHECKERS)}")
        return v

    @field_validator("judge_prompt", "consistency_prompt", "support_prompt")
    @classmethod
    def _not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v


class EvidenceConfig(_Section):
    """Evidence ledger for requests that list items to judge (D-032); see haisenberg.evidence."""

    enabled: bool
    min_items: PositiveInt  # the last user message lists at least this many items
    strong_words: list[str]  # a statement holding one (at a word start) is a claim of proof
    ledger_prompt: str
    repair_prompt: str  # {missing}: the listed ids without an entry
    writer_prompt: str
    writer: bool  # the answer is rewritten from a ledger whose statuses changed; false: the ledger only reports
    independent: bool  # also one judgment per listed item in its own call, without the draft or the ledger
    independent_max_items: PositiveInt  # at most this many items get one
    item_prompt: str  # {id}, {text}: the item to judge
    item_answer_tokens: PositiveInt  # room for an item's answer after its thinking: max_tokens = thinking cap + this
    ledger_request: dict[str, Any] = {}  # fields merged into the ledger and repair calls
    writer_request: dict[str, Any] = {}  # fields merged into the writer call
    item_request: dict[str, Any] = {}  # fields merged into each independent judgment call

    @field_validator("ledger_prompt", "repair_prompt", "writer_prompt", "item_prompt")
    @classmethod
    def _not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v

    @field_validator("repair_prompt")
    @classmethod
    def _names_missing(cls, v: str) -> str:
        if "{missing}" not in v:
            raise ValueError("must contain {missing}")
        return v

    @field_validator("item_prompt")
    @classmethod
    def _names_the_item(cls, v: str) -> str:
        if "{id}" not in v or "{text}" not in v:
            raise ValueError("must contain {id} and {text}")
        return v


class LlamaServerConfig(_Section):
    enabled: bool
    executable: str
    model_path: Path
    host: str
    port: int
    ctx_size: int
    startup_timeout_s: float
    env: dict[str, str] = {}
    flags: dict[str, Any] = {}


class EmbeddingConfig(_Section):
    """The embedding model of the dense stores: an OpenAI-compatible embeddings backend and its own llama-server,
    started on demand when the knowledge setting enables such a store."""

    api_base: str
    api_key: str
    model_id: str  # sent as `model`, the server's alias; the index records it
    query_prefix: str  # put before every search query, never before a passage
    batch: PositiveInt  # passages per request while building
    workers: PositiveInt  # parallel requests while building
    timeout_s: PositiveFloat
    server: LlamaServerConfig


class PythonTestsConfig(_Section):
    """The one code check of the eval's general items: the answer's code against the item's tests."""

    enabled: bool  # false: nothing is executed
    timeout_s: PositiveFloat  # wall-clock limit per run
    memory_mb: NonNegativeInt  # address-space limit where the system has one; 0 = none


class EvalsConfig(_Section):
    """Settings of the measuring tools (evals.run, evals.review); the chat never reads them."""

    budgets_s: dict[str, PositiveFloat]  # request type -> median seconds per answer; a type without one is not judged
    science_categories: list[str]  # item categories in which a call of a science tool is expected
    science_tools: list[str]  # a call of one of these on an item of another category counts as domain drift
    request: dict[str, Any] = {}  # fields merged into every model call of an eval run, in every arm alike
    python_tests: PythonTestsConfig


class WebConfig(_Section):
    """The web evidence plug-in (haisenberg.web): whether answers may use it (on the web route only, see
    haisenberg.router.Route.may_search_web), a search provider, the page fetch's limits and the cache."""

    enabled: bool  # the search_web tool on the web route (layer `web`); needs tools.search_web
    max_searches: PositiveInt  # web searches of one answer, over every call of every round
    replace: dict[str, str] = {}  # text -> its replacement in every web passage's text, title and headings
    providers: dict[str, dict[str, Any]]  # adapter name -> its settings, checked by the adapter (haisenberg.web.search)
    provider: str  # the adapter in use, one of providers (declared after them: its check reads them)
    mode: Literal["live", "replay"]  # replay: only what the cache holds, no request leaves the machine
    cache_dir: Path  # searches and fetched pages
    results: PositiveInt  # results asked of the provider per search
    pages: PositiveInt  # pages fetched per search
    passages: PositiveInt  # passages returned per search
    passage_chars: PositiveInt  # longest passage
    timeout_s: PositiveFloat  # one page fetch, redirects included
    max_bytes: PositiveInt  # one page fetch
    user_agent: str  # sent with every request

    @field_validator("provider")
    @classmethod
    def _provider(cls, v: str, info) -> str:
        if "providers" in info.data and v not in info.data["providers"]:
            raise ValueError(f"{v!r} is not one of {sorted(info.data['providers'])}")
        return v

    @field_validator("pages")
    @classmethod
    def _pages(cls, v: int, info) -> int:
        if "results" in info.data and v > info.data["results"]:
            raise ValueError(f"{v} is more than results ({info.data['results']})")
        return v

    @field_validator("user_agent")
    @classmethod
    def _not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v

    @field_validator("replace")
    @classmethod
    def _replaced(cls, v: dict[str, str]) -> dict[str, str]:
        if "" in v:
            raise ValueError("an empty text cannot be replaced")
        return v


class UiConfig(_Section):
    dist_dir: Path
    settings: dict[str, Any] = {}


class Config(_Section):
    app: AppConfig
    model_backend: ModelBackendConfig
    reasoning_policy: ReasoningPolicyConfig
    routing: RoutingConfig
    retrieval: RetrievalConfig
    tools: dict[str, ToolText]
    verifier: VerifierConfig
    evidence: EvidenceConfig
    evals: EvalsConfig
    llama_server: LlamaServerConfig
    embedding: EmbeddingConfig
    web: WebConfig
    ui: UiConfig

    _root: Path = PrivateAttr()

    @property
    def root(self) -> Path:
        """Project root: the parent of the folder that holds the config file."""
        return self._root

    @property
    def context_tokens(self) -> int:
        """The backend's context size in tokens: model_backend.context_tokens, else llama_server.ctx_size."""
        return self.model_backend.context_tokens or self.llama_server.ctx_size

    @model_validator(mode="after")
    def _tools_off_known(self) -> Config:
        """A tool switched off by name has texts under `tools` (a typo would leave the tool on)."""
        if unknown := [n for n in self.reasoning_policy.tools_off if n not in self.tools]:
            raise ValueError(f"reasoning_policy.tools_off: unknown tool {unknown}; known: {sorted(self.tools)}")
        return self

    @model_validator(mode="after")
    def _web_tool_texts(self) -> Config:
        """With web.enabled the search_web tool has its texts: a description, its query's, and the result once no
        search is left (none_left)."""
        from .tools import SEARCH_WEB

        text = self.tools.get(SEARCH_WEB)
        if self.web.enabled and (text is None or "query" not in text.parameters or not text.none_left.strip()):
            raise ValueError(f"tools.{SEARCH_WEB}: web.enabled is on, so the tool needs its description,"
                             " parameters.query and none_left")
        return self

    @model_validator(mode="after")
    def _thinking_fits(self) -> Config:
        """The largest thinking budget plus the answer room fits the context, and under a local llama-server's cap."""
        tb, server = self.reasoning_policy.thinking_budget, self.llama_server
        if not tb.field:
            return self
        top = f"reasoning_policy.thinking_budget.max_tokens ({tb.max_tokens})"
        if tb.max_tokens + tb.answer_tokens >= self.context_tokens:
            raise ValueError(f"{top} + answer_tokens ({tb.answer_tokens}) leaves no room for the prompt in the"
                             f" context ({self.context_tokens} tokens)")
        cap = server.flags.get(CAP_FLAG)
        if server.enabled and cap is not None and not isinstance(cap, bool) and cap != "":  # passed on by the launcher
            try:
                cap = int(cap)
            except (TypeError, ValueError):
                raise ValueError(f"llama_server.flags.{CAP_FLAG}: {cap!r} is not a whole number") from None
            if 0 <= cap < tb.max_tokens:  # -1: no cap
                raise ValueError(f"{top} exceeds the server cap llama_server.flags.{CAP_FLAG} ({cap})")
        return self

    @model_validator(mode="after")
    def _items_fit(self) -> Config:
        """An independent item call (the thinking cap plus its answer room) leaves room for its prompt; without the
        budget field (the old setup) item calls keep the model's max_tokens and this is not checked."""
        ev, tb = self.evidence, self.reasoning_policy.thinking_budget
        cap = tb.max_tokens
        if tb.field and ev.enabled and ev.independent and cap + ev.item_answer_tokens >= self.context_tokens:
            raise ValueError(f"reasoning_policy.thinking_budget.max_tokens ({cap}) + evidence.item_answer_tokens"
                             f" ({ev.item_answer_tokens}) leaves no room for an item's prompt in the context"
                             f" ({self.context_tokens} tokens)")
        return self

    @model_validator(mode="after")
    def _replies_fit(self) -> Config:
        """A local llama-server cuts every reply at its n-predict tokens, thinking included, whatever max_tokens a
        call asks for: n-predict is at least the longest reply a call of this config asks for, or negative (-1: no
        limit). A remote backend's limit is not known here. The independent item calls are not counted: they are
        off (D-046), and while evidence.item_answer_tokens is not above answer_tokens a reasoner call asks for more."""
        server, tb = self.llama_server, self.reasoning_policy.thinking_budget
        limit = server.flags.get(PREDICT_FLAG)
        if not server.enabled or limit is None or isinstance(limit, bool) or limit == "":  # the launcher sends no value
            return self
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            raise ValueError(f"llama_server.flags.{PREDICT_FLAG}: {limit!r} is not a whole number") from None
        asked = [("model_backend.max_tokens", self.model_backend.max_tokens)]  # a call without its own max_tokens
        if tb.field:  # a reasoner call: its budget and the answer room (without a budget sent: the same room)
            asked.append((f"reasoning_policy.thinking_budget.max_tokens + answer_tokens ({tb.max_tokens} +"
                          f" {tb.answer_tokens})", tb.max_tokens + tb.answer_tokens))
        for name, request in {"model_backend.extra_body": self.model_backend.extra_body,
                              "model_backend.usage_request": self.model_backend.usage_request or {},
                              "reasoning_policy.answer_retry_request": self.reasoning_policy.answer_retry_request,
                              "routing.request": self.routing.request,
                              "routing.chat_request": self.routing.chat_request,
                              "verifier.request": self.verifier.request,
                              "evidence.ledger_request": self.evidence.ledger_request,
                              "evidence.writer_request": self.evidence.writer_request,
                              "evals.request": self.evals.request}.items():
            if isinstance(n := request.get("max_tokens"), int) and not isinstance(n, bool):
                asked.append((f"{name}.max_tokens", n))
        key, need = max(asked, key=lambda a: a[1])
        if 0 <= limit < need:  # -1: no limit
            raise ValueError(f"llama_server.flags.{PREDICT_FLAG} ({limit}) cuts the longest reply a call may ask for:"
                             f" {key} = {need} tokens; set {PREDICT_FLAG} to at least {need} (or -1, no limit) in the"
                             " model profile, or lower that setting")
        return self


# (section, field) pairs resolved against the project root when relative.
_PATH_FIELDS = [
    ("retrieval", "raw_dir"),
    ("llama_server", "model_path"),
    ("web", "cache_dir"),
    ("ui", "dist_dir"),
]


def load_config(path: Path | str | None = None) -> Config:
    """Load, interpolate and validate the config. Raises ConfigError."""
    if path is None:
        path = os.environ.get(CONFIG_ENV) or Path.cwd() / "config" / "config.yaml"
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    root = path.parent.parent

    load_dotenv(root / ".env", override=False)

    raw = _read_yaml(path)
    source = str(path)
    profile = os.environ.get(PROFILE_ENV)
    if profile:
        profile_path = path.parent / PROFILES_DIR / f"{profile}.yaml"
        if not profile_path.is_file():
            available = sorted(p.stem for p in (path.parent / PROFILES_DIR).glob("*.yaml"))
            raise ConfigError(
                f"model profile '{profile}' not found: {profile_path} (available: {', '.join(available) or 'none'})"
            )
        raw = _merge(raw, _read_yaml(profile_path))
        source = f"{path} + {profile_path.name}"

    data = _interpolate(raw, "")
    try:
        cfg = Config.model_validate(data)
    except ValidationError as e:
        problems = "; ".join(  # a whole-config check has no location: its message names the keys
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" if err["loc"] else err["msg"] for err in e.errors()
        )
        raise ConfigError(f"{source}: {problems}") from e

    for section, name in _PATH_FIELDS:
        sec = getattr(cfg, section)
        p = getattr(sec, name)
        if not p.is_absolute():
            setattr(sec, name, root / p)
    for store in cfg.retrieval.stores.values():
        if not store.path.is_absolute():
            store.path = root / store.path
    if not cfg.embedding.server.model_path.is_absolute():
        cfg.embedding.server.model_path = root / cfg.embedding.server.model_path
    cfg._root = root
    return cfg


def _read_yaml(path: Path) -> dict:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e


def _merge(base: dict, overlay: dict) -> dict:
    """Overlay wins; nested sections merge key by key, other values are replaced."""
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _interpolate(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return {k: _interpolate(v, f"{key}.{k}" if key else str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v, f"{key}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, str):
        return _VAR.sub(lambda m: _substitute(m, key), value)
    return value


def _substitute(m: re.Match[str], key: str) -> str:
    name, default = m.group(1), m.group(2)
    val = os.environ.get(name)
    if default is not None:
        return val if val else default
    if val is None:
        raise ConfigError(f"environment variable {name} is not set (used by {key})")
    return val
