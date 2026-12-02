# h-ai-senberg

A local, general-purpose chatbot with verifiable reasoning. Chemistry and physics are its first knowledge domains.

A local LLM answers like a normal chat assistant. Behind the answer, facts are looked up in offline sources (Wikipedia chemistry/physics subsets, PubChem, CODATA, open textbooks), numbers are recomputed in code, and claims are checked against the sources before the answer is shown. The checks work silently: a wrong claim is corrected from a source or left unverified, and the lookups, the draft and every check appear in a collapsible Reasoning block, not in the answer.

Status: in development. Quality is measured on eval sets scored in code (see [Evals](#evals)). Today every message goes through the full lookup-and-check pipeline, and the shipped system prompt is written for chemistry and physics, so casual questions also get thorough, calculation-style answers; routing each message to the depth it needs is planned.

## Setup

Requirements: Windows, Linux or macOS; [uv](https://docs.astral.sh/uv/) on `PATH`; [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`) for the local model.

```bash
uv sync
uv run pytest
```

Optional: copy `.env.example` to `.env` to change defaults (ports, backend URL, API key, data folder, model path).

Everything that controls behaviour lives in one file, `config/config.yaml`: model backend, sampling, the system prompt, data paths and the llama-server launch settings. Any value can use `${VAR}` or `${VAR:-default}` from the environment or `.env`.

The default local model is `Qwen3.5-9B-Q4_K_M.gguf` from [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF). Put it in `models/`, or point `MODEL_PATH` at it. Any GGUF that llama.cpp supports works; change `MODEL_PATH` and `MODEL_ID`.

## Run

```bash
uv run haisenberg
```

This starts `llama-server` with the model from `config/config.yaml` (or reuses one already running on port 8080), waits until the model is loaded, then serves the app at http://127.0.0.1:8000. Ctrl+C stops both.

The app speaks the OpenAI chat API at `http://127.0.0.1:8000/v1/chat/completions` (streaming and non-streaming): the model's thinking arrives as `reasoning_content`, the answer as `content`.

The server owns the policy: the system prompt from `config/config.yaml` replaces any system message a client sends, and client sampling settings are ignored.

### Slow is fine, crashing is not

- **No time limit on the model.** The app waits as long as the model needs: a request queued behind another one on llama-server's single slot, a long prompt on a CPU-offloaded model, slow generation (`model_backend.timeout_s: null`; set seconds to limit it). If the backend refuses connections or is still loading (HTTP 503), each call retries for up to `model_backend.wait_s` (300 s).
- **Keep-alives.** A streamed answer starts at once, and the app sends an SSE comment (`: keep-alive`) after every `app.keepalive_s` (1 s) without output, so the browser never sees a silent connection (the WebUI gives up on a stream that is silent for 3 s when its tab comes back into view).
- **Failures end the answer, not the connection.** If anything fails during an answer (the backend dies, rejects a request, or the app hits an error), the answer says what went wrong and that the question can be sent again, and the stream ends normally.
- **llama-server is restarted.** When the llama-server the app started exits (a crash, a kill), the app logs its exit code or signal and starts it again; the next question works once it has loaded. Set `LLAMA_LOG_FILE=/path/llama.log` to also keep llama-server's own log in a file.
- **The context cannot overflow.** Each model call fits `prompt + max_tokens` into the context (`llama_server.ctx_size`, or `model_backend.context_tokens` for a remote backend), estimating tokens as characters / `model_backend.chars_per_token` (2.0, on the safe side of the 2.4 measured on dense tool results), or, with `keep_conversation` on, by the count below. Old turns of a long chat are dropped first (the system message and the history may use half of the reasoner's prompt budget; the rest is for tool results), tool results are shortened when they would not fit (and the model then answers with what it has), and the judge gets only the passages that fit.
- **Keeping the conversation** (`reasoning_policy.keep_conversation`, `KEEP_CONVERSATION=true`; off until its A/B, layer `keep_conversation`). A long answer otherwise pushes the previous turns out of a short follow-up, mostly because the fixed head (the system message and the tool schemas) is over-counted. With the switch on, four rules work together:
  - *The reserve follows the tools offered, and never goes to zero*: the system message and the history may use half of the prompt budget when a knowledge tool is offered (the rest is for its results), three fifths otherwise. What stays free is also the margin for the text the count below cannot bound.
  - *The head as measured*: the reasoner's requests ask the backend for its token counts (`model_backend.usage_request`, shipped: the OpenAI `stream_options: {include_usage: true}`; `null` in a model profile for a backend that rejects it). A real prompt always contains its head, so for each head (the system message and the tools sent) the smallest `prompt_tokens` reported with it bounds it, and the head counts as that when it is below its estimate as without the switch (characters / `chars_per_token`: the head is the application's own prose and schemas, which that over-counts). Nothing is configured per model; until the first report, after a restart and with a backend that reports none, the head keeps that estimate. Calls sent with `tool_choice: "none"` teach nothing (a backend may leave the tools out of their prompt), and neither does a report below an eighth of the request's characters (a backend that counts only what it read anew after a cache hit).
  - *A count that prices what it cannot read cheaply*, for the conversation (every message after the system message): white space and lowercase letters of at most two bytes in UTF-8 (Latin, Greek, Cyrillic, Armenian) count at `chars_per_token`, every other character at its length in UTF-8 bytes: a digit, a punctuation mark or a capital Latin letter one token, a Chinese character three, an emoji or a mathematical letter four. A byte-level tokenizer never makes more tokens than a text has bytes, so the count is a bound for everything but that lowercase text, which the free share covers (the worst such text measured on the 9B's tokenizer, IPA phonetic notation, runs at about half of its real tokens; Armenian at 0.7; English and Russian prose at about twice). Each message, each tool call (whose markup the template adds) and the request (the template's prompt for the reply) get a fixed allowance. Tool results are cut by the same count, and trimming counts each message once.
  - *One retry on a refusal for length*: when the backend refuses the first call of an answer with HTTP 400 or 413 and a message matching `model_backend.too_long_error`, the history is trimmed again with every character counted as a token and half of the budget kept free, and the call is sent once more.

  When earlier messages were left out, the Reasoning block says so (`> history: 2 of 6 earlier messages left out (context budget)`), and the eval item log records `history`. The estimate of every request plus its `max_tokens` stays within the context, as without the switch; the estimate is a bound for all but lowercase text, and the free share is the margin for that.
- **Thinking scales with the question.** Each reasoner call of one answer carries the same thinking budget (`reasoning_policy.thinking_budget`): `min_tokens` (1024) for a short question, up to `max_tokens` (4096) for a long one with many numbers and several parts or requested answer lines. The share in between adds up the question's characters, its numbers and its enumerated parts, each with its own `start`, `full` and `weight` in the config; the Reasoning block shows the result (`thinking budget: 2900 tokens`). llama-server reads it per request as `thinking_budget_tokens` (b11782 and later), and its `--reasoning-budget` (`REASONING_BUDGET`, which also sets `max_tokens` of the budget) stays the hard cap. These calls may write the budget plus `answer_tokens` (3072), and their prompt room is the context minus that, so a short question keeps 1024 + 3072 = 4096 tokens and today's prompt room; only long ones give up prompt room for thinking. A question too long for its budget thinks less instead, down to `min_tokens` (`thinking budget: 1524 tokens (shrunk to fit the prompt)`), so it is refused only where it was before. The judge, review and retry calls do not think, get no budget and keep `model_backend.max_tokens` (4096). `field: ""` sends none (for backends without it); with `REASONING_BUDGET=1024` that is the behaviour before this setting.

### Tools and citations

When the Layer 1 store exists, the model looks facts up before it answers. The tools are generated from the sources in the store: `search_knowledge(query, domain?)` searches every text source (today the Wikipedia articles; `domain` is one of the domains the sources declare, e.g. `chemistry`, `physics`), and there is one lookup per kind of structured data (`lookup_compound` for PubChem, `lookup_constant` for CODATA). Their descriptions, the extra instructions for tool use (`reasoning_policy.tool_prompt`) and the number of tool rounds per answer (`reasoning_policy.max_search_depth`; `0` turns tools off) are in `config/config.yaml`. Tools are sent as standard OpenAI `tools`, so the backend must support tool calls (llama-server does with `--jinja`, which the launcher sets). With `web.enabled` there is one more, `search_web(query)`, offered only on the web route in place of the store's tools (see [Web evidence](#web-evidence)).

Weak search hits are dropped before the model sees them. A hit is kept only when its title and passage contain at least `retrieval.min_term_share` (half) of the query's content words, or when the store matched its title or alias. Dropped hits show as "weak match, not used" in the Reasoning block. Without the filter, a query whose words no single article holds gets articles that share just one of them. Set `0` to turn the filter off.

Next to the knowledge tools there is a built-in `calculate(expressions)` tool. It evaluates plain arithmetic exactly: numbers in any common notation, `+ - * / ^`, parentheses, `sqrt`, `exp`, `ln`, `log`, trigonometry, `pi` and `e`. It parses each expression and runs no code. One call takes a list of expressions and returns one `expression = value` line (or error) per expression; a single string counts as one expression. The tool prompt asks the model to use it for every calculation and to put all the calculations of a step into one call. Its text is `tools.calculate` in the config; remove that entry (and the calculator sentence of the tool prompt) to turn the tool off.

Right after it there is a built-in `compute(operations)` tool for procedures that are easy to get wrong step by step. It has a fixed set of operations and runs no code: dates (`weekday`, `add_days`, `add_weeks`, `add_months` with month ends clamped, `days_between`, `count_weekdays`), clock times and durations (`clock(09:45 + 2:30)`, `duration`, `time_between`, `convert` between s, min, h, d and week), lists and sets (`sort`, `sort_desc`, `unique`, `count`, `position`, `union`, `intersection`, `difference`, integer `range`), task schedules (`schedule(A: 3; B: 2 after A; C: 4 after A; D: 1 after B, C)`: earliest and latest start and finish, slack, critical paths, total duration) and small tables with rows written as lists (`sort_rows`, `sort_rows_desc`, `column_stats`). Results are exact (a fraction that is not a finite decimal is shown with its value), one `operation = result` line per operation, or `operation: error: ...` saying what is wrong. Its texts are `tools.compute`; `reasoning_policy.compute_prompt` adds one sentence to the tool prompt. Switch: `reasoning_policy.compute_tool`.

Calculations have their own rounds, so they do not use up the lookups: a round with only `calculate` and `compute` calls counts against `reasoning_policy.max_calc_rounds` (1: one extra round for calculations after the lookups), not `max_search_depth`. Once the lookup rounds are used, the model is offered `calculate` and `compute` alone until its rounds are used too; then the last call sends `tool_choice: "none"`. With `max_calc_rounds: 0` every round counts as a lookup round.

Safety nets keep the answer an answer:

- **Tool calls written as text.** Some chat templates write a tool call as text (`<tool_call><function=calculate>…`) when tools are not allowed. Such text in the reply is read with the patterns in `reasoning_policy.tool_call_markup` (Qwen3.5 XML and Hermes JSON). When every call names a tool that still has rounds, the calls run and the loop goes on. Otherwise the markup is removed and the model is asked once more for a plain final answer (`reasoning_policy.answer_retry_prompt`, request fields `answer_retry_request`, shipped: thinking off). Switch: `reasoning_policy.text_tool_calls`.
- **Calculations written as text.** The calculator needs no model call, so `calculate` calls written where they cannot run as a round (after the last round, or in that retry) are run anyway and their results given back before the final answer is asked for; calls to other tools are removed. A calculation written in the retry costs one more model call, at most one per answer. Every removed call shows in the reasoning block. Switch: `reasoning_policy.run_written_calculations`.
- **Answers cut off at a removed call.** If the last reply still ends where a call was removed (or is empty), the most complete reply is kept: the one that names the most of the items the request lists (`C1.`, `a)`, `У3)`: the id as a whole word, in any format), then a complete one over a cut one, then the longer one. The reasoning block says which reply was kept and why.
- **Empty answers.** When the model leaves its whole answer in the thinking and returns no content, it is asked once more the same way. Switch: `reasoning_policy.empty_answer_retry`.
- **Cut-off tool calls.** A call whose arguments are not valid JSON (the model ran into the token limit inside them) gets the tool's error as its result, and the conversation sent on carries it with empty arguments (`{}`): llama-server rejects every request whose history holds unparseable arguments ("Failed to parse tool call arguments as JSON"), which used to end the answer.

If the retry gives nothing, the text before the markup is kept; if there is none at all, the answer says plainly that it could not be completed. The Reasoning block shows what happened ("tool call written as text: run", "empty answer: final answer asked again").

The Reasoning block shows the model's thinking, every tool call with the sources it returned (`[S1] Ethanol`, …) and the draft, in which the model cites sources as `[S1]`. The answer follows once the model is done, as a plain chat answer (see Verification).

### Verification

Before the answer is shown, the draft is checked claim by claim (sentences and list items) against the local sources only:

- Arithmetic first: every `a × b = c` in the draft (also with units after the numbers, `%`, roots, logs, powers and LaTeX such as `\frac{a}{b}`) is recomputed in code. A result that is off by more than its rounding and `verifier.arithmetic_rel_tol` (0.5 %) is replaced by the right value. A result in % is read every plausible way (as written or as a fraction; `a%` as a/100 or as a) and only rewritten when it is wrong under all of them. When a unit in the chain has an SI prefix (on an operand, right after the result or after the next `=`), the result is also read scaled by 10^±3, ±6 or ±9, so `… = 2452 W = 2.45 kW` or `250 mg × 6 = 1.5 g` stays; a result wrong under every reading is rewritten in the scale nearest to what was written (switch: `verifier.arithmetic_prefixes`). Digits grouped in threes with spaces, thin spaces, `\,` or commas (`20 000`, `1 234,5`, `1,234.5`) are one number everywhere; a number or expression that cannot be read one way is left alone. A list marker at the start of a line (`- `, `* `, `1. `) is not a minus sign; `-5 × 2` still is. Clock times and dates are not numbers: an expression that starts with the minutes of `hh:mm` (`10:50 - 1 hour = 09:50`), a result written as `hh:mm` (`22 + 3 = 01:00`) and a day with a month (`3 марта + 98 дней = 9 июня`) are left alone; a label's colon (`A2: (1000 − 800) / 800`) is no clock time. A number followed by an operator, also after its unit or `%` or as LaTeX (`= 0.0500 L × 2.00 mol/L`, `= 100% × 0.995^25`, `= 2.0 \times \frac{…}`, `= 12 \ln(10)`), is a step of a chain, not a result; `× 10` starts a power of ten only with a written exponent (`× 100` does not). A times sign before `(` is not Markdown italics (`P_1 \times (1 - 0.20)`), and `per`, a dash written as a minus (`1 — 0.95^12`) or a digit or `)` right before the expression (`2(1)(1) + 1`) make it part of a larger one; LaTeX `{,}` is a decimal comma. Not checked either, since the check computes without units: a sum of different units (`2 h + 30 min`, `1 m + 50 cm`), one unit with different prefixes (`1 TB / 1 GB`), and a range (`pages 10-12`, `3–7`: a tight `-` with the smaller number first). Nor is algebra: a Latin letter, or the Cyrillic `х` or `у`, written right after a number (`3x`, `13x`, `(2 + 3)x`, `3х`) is an unknown, so `3x + 10x − 10 = 16`, `2x + 5 = 12`, `3x + 10x = 26` and `5t + 3t = 16 m` are left alone; it is read as a unit (`12V − 5V = 7 V`, `3x + 10x = 13x`, `4h / 8h × 100 = 50%`) only when every sum has it in each term and the result carries a unit too, one of those letters when the whole left side is a sum. So a result with a unit word is not checked after a one-letter unit written without its space (`100W × 5h = 500 Wh`). `pi` or `\pi` after a number is a factor (`2\pi r`), not a unit. A letter written as a factor right before a bracket (`2^x (2 + 1/2) = 40`, `x (2 + 3)`) makes the bracket part of a larger expression, and an `x` glued to a digit before a bracket is such a letter, not a times sign (`2x(3 + 1) = 16`; `2 x (3 + 1)` and `2x3` are still products). A stated result ends at its line. Switch: `verifier.arithmetic_check`. With `verifier.arithmetic_latex` (off by default, until its replay on recorded answers) arithmetic inside the LaTeX delimiters `\(…\)` and `\[…\]` is read too, a unit in `\text{…}` counts as a unit and `\Omega`, `\mu` as `Ω`, `µ` (`\(70 \times 0{,}80 = 56\)`, `72 \text{ км/ч} \times 0{,}5 \text{ ч} = 36`); `\frac`, `\times`, `\cdot` and `\left(` are read either way, inside `$…$` too. A labelled answer line (`A1: …`) that states exactly the old wrong result of a fixed computation, once, gets the fixed value too (`A1: 3.80 g` becomes `A1: 2.80 g` after `0.0500 × 56.08 = 3.80` was fixed); nothing else changes answer lines here (switch: `verifier.arithmetic_answer_lines`, off by default: the carry below does it in any format). With `verifier.carry_fixes_forward` (on by default), the old wrong result written again later in the answer as the same number gets the fixed value too when it carries the fixed result's unit (`350 kcal`) or is a bare input of a later computation (`350 − 200 = …`); never a bare number in prose or one with another unit (`7 days`, `Table 4`: maybe another quantity), a clock time (`17:00`), another computation's result or any number right after `=`, or a quotation of the task, and nothing at all when the request states that number or another computation of the answer gives it too (a later use may mean that one), and the check then runs once more, so a later step that used it is recomputed (`3 × 150 = 350` fixed to 450 turns a later `350 − 200 = 150` into `450 − 200 = 250`; the Reasoning block lists each `carried: 350 → 450`).
- Only a whole left side is checked. `a × 10ⁿ` (also `a·10^n`, `a \times 10^{n}`) and `10ⁿ` are one number, so `6.4 × 10⁷ ÷ 2.0 × 10⁶ = 32` is right, and a left side that is then one number (`125 × 10⁶ bytes/s = 125 MB/s`) is a conversion, not arithmetic. A currency sign before a number is dropped (`($1,840,000 − $1,232,800) / $1,840,000 × 100`). An expression is skipped when the text right before it belongs to the math (an operator, `(`, `½`, `π`, `half of`, `million`: `½ · 1200 kg · (25 m/s)²` is not read as `1200 kg · (25 m/s)²`), or when a number carries a scale suffix (`1.3B`, `20k`, `2 million`, `1,5 млн`); Markdown `**bold**` and `*italics*` around an equation do not count. A wrong result that is a unit conversion is left as written: its unit is not on the left side, and one side has a scale prefix the prefix readings do not know (`MB`, `Gbit`, `cm`) on the same unit as the other side (`bytes`, `bits`, `m`). Switch: `verifier.arithmetic_strict_parse` (false: as before).
- Only slip-sized fixes are applied: a fix that changes the stated number by `verifier.arithmetic_max_change` (100) times or more, flips its sign, or goes to or from zero at the stated precision (`2.5 hours / 5 = 30` would become `0`) is only listed in the Reasoning block (`not fixed: change too large to be a slip (would be …)`). So is a division whose stated result is the reciprocal of its value (`€1224 / €4200 = 3.43 years`: `result is the reciprocal: division written the other way round?`). `0` applies every fix.
- Domain checkers next: plug-ins in `src/haisenberg/checkers/` that know one subject, listed in `verifier.checkers`. The verifier itself knows no subject. The first one, `element_balance`, counts atoms in reaction equations written with formulas. It rebalances an equation when exactly one balance exists (`H2 + O2 → H2O` becomes `2H2 + O2 → 2H2O`) and only reports it otherwise. It also checks "A → B loses X" statements by subtracting the formulas. Ions, names and LaTeX are left alone. It rewrites only clear chemistry: an equation with a formula that has an explicit count of 1 (`P₁V₁ = P₂V₂`, `S1 → S2`: an indexed symbol or a label), a written number over 20 in front (`1000 IU = 3000 IU`: an amount) or a step or statement label of the task or the answer (`S5 → S6` when lines start with `S4.`, `S5.`, …; one letter with two or more numbers, so a lone `O2: 32 g/mol` line is not a label) is only reported, and the Reasoning block names the fix it would have made (switch: `verifier.checkers_clear_only`). Not equations at all: one step of an arrow chain (`S1 → S2 → S4 → S6`, a path or sequence), an `=` without spaces (`(CH₃)₂C=CHCH₃`, `O=C=O`: a double bond), a match that a `+`, `=` or `-` continues (`(N₂ + 3H₂ ⇌ 2NH₃` read from `3H₂`, `C=O → CH-OH`); `½`, `⅓`, `¼`, `¾` are coefficients (`½ Cl₂ → Cl` is balanced). Add a checker module and list it to cover another subject; `[]` turns them off. The shipped config lists none: `element_balance` is off by default (no true fix on record, and it rewrote non-chemistry text such as spreadsheet cells); it is meant to return only for chemistry topics.
- Numbers and formulas are compared in code with the structured records (PubChem molar masses and formulas, CODATA values), within the claim's own rounding or `verifier.rel_tol`. A wrong number or formula next to a cited record is replaced by the record's value. Each record value says what it is: its unit (a constant's CODATA unit, `g/mol` for a molar mass, `Da` for a monoisotopic mass) and, for a compound, the words that name its property. A number counts only as the same quantity (switch: `verifier.unit_checks`; off: numbers alone, as before). A unit written after it must be the record's unit or an equal spelling: units are read in code (`src/haisenberg/l1/units.py`) and compared as SI base units with their scale, so `J s` = `J Hz^-1` = `J·s` and `m/s` = `m s⁻¹` = `metres per second`, while `eV s`, `km/h` or `°C` are other units and leave the claim to the judge. The property words nearest the number must not name another property (`boils at`, `density`, `monoisotopic` next to a molar mass). Support also needs the record cited or named (a constant's value with its unit is enough). A correction needs the record's unit after the number, or the property (for a constant: its name) named with no word after the number, and a number within a factor of ten of the record's; a pure number (a dimensionless constant) is corrected only when the claim names the constant. A compound record corrects a number only when it is about that compound: the nearest substance the claim names before the number (a name, synonym or formula of any retrieved record, or another formula) is the cited record's own, the number is no computed result (`5 × 18.015 = 90.08`), and the claim does not already state the record's value elsewhere (`18.015 g/mol and 46.07 g/mol`). So `Ethanol (46.07 g/mol) … water`, `Heavy water D2O … 20.03 g/mol` and `CuSO4·5H2O … 249.68 g/mol` citing H₂SO₄ stay as written.
- Computations are checked only in code, never against sources: a sentence with an equation, comparison or operation with numbers, or one that restates the answer's own results (next to numbers from the task), is left as written (unverified, not wrong). Labelled answer and verdict lines (`A1: …`, `Claim C: Incorrect`) are judged like any sentence (a prose verdict gets no other protection either); with `verifier.skip_labelled_claims` they are not claims at all, like table rows. Switch: `verifier.skip_derived_claims`. A bare label cut off its line (`S3.`, `**C2.`, `A1)`) is never a claim. A sentence needs a Latin letter to be a claim; with `verifier.claims_any_script` (off by default; on in the profile `qwen3.5-9b-heretic-v2`) a letter of any script will do, so Russian prose is checked too. Switch it on only together with `verifier.support_quotes`: the judge as shipped calls nearly every claim it rates supported (on 42 recorded Russian answers 64 of its 68 supports were false). Table rows are no claims; with `verifier.claims_in_tables` (off by default until its A/B) every data row of a table whose cells meet the rules of a sentence is one: the code checks, the judge, the re-search and the quote check read it with its header (`Reagent: Acetic anhydride; Amount: 5 mL`), a correction of a row is applied only as a minimal edit inside its cells (from a record or from the judge, whatever `judge_minimal_edits` says), and a row is never removed, so a check never breaks a table.
- With `verifier.computation_needs_arithmetic` (off by default, until its A/B) only a derivation written with its result is a computation: a number on both sides of `=` or `≈`, as in arithmetic (`0.046 mol × 130.19 g/mol = 6.0 g`), a conversion (`25 °C = 298.15 K`) or a function value (`-log(0.002) ≈ 2.70`); a unit or two words may stand between the number and the sign. A sentence of the task's numbers and the answer's results is one too, when at least one of its numbers is a result that the task does not give (a result: a number behind such a derivation, a value given to a name on the line right under the one that gives that name an expression, or one a calculator call returned), and so is a sentence that only repeats the task's numbers with `=`. Everything else with a number is a stated value and goes to the record check, the judge and the re-search like any claim: a value written with `=`, `≈`, `<` or `>` after a name (`R = 0.08206 L·atm/(mol·K)`), a number in scientific notation, a range (`70–80 °C`), a size, a formula in letters, an expression without its result, and a value with a name of its own next to joined numbers (`a 3 × 5 cm strip (m = 0.1 g)`). A unit identity (`1 inch = 2.54 cm`) reads as a conversion, and a value derived with no derivation written (`Mean: 15`) as a stated value. The note of a computation then says what was done: `recomputed in code`, `recomputed in code with another result, left as written`, `not recomputed (the check could not read it)`, `restates the task's or the answer's numbers`, `the task's own numbers repeated`, and the reasoning names the numbers with a unit that no task, source or result holds. With the switch on or off, the verification report lists under `computations`, for every claim filed as a computation, each of its numbers and where it comes from: `given` (the task), `source` with its id, `result`, `factor` (a whole number up to 12 or a power of ten without a unit) or `assumed`. It is a record: nothing in the answer changes because of it.
- Everything else is checked by one extra model call, the judge (`verifier.judge_prompt`, without thinking), which reads the cited passages and says per claim: supports, contradicts (with a fix), not said, or no claim. A contradiction without a fix only marks the claim unverified; nothing is removed without a passage value to put in its place (switch: `verifier.keep_uncorrected`). A fix that repeats the judge's own instructions (for example its format example, five words in a row) counts as no fix (switch: `verifier.ignore_prompt_echo`). A fix is applied only as a minimal edit: compared term by term with the claim (numbers by value, words, formulas and unit symbols case ignored), each change replaces one to three terms by one to three terms, adds or drops nothing, does not turn a word into one that contains it (`balanced` → `unbalanced`), and every term it puts in is stated in the passages the judge named (numbers within rounding), while no number or content word it takes out is (a passage that states both, like `halite` and `galena` or `1538 °C` and `2862 °C`, does not contradict the claim). Only those terms change; the rest of the claim stays as the model wrote it. A rewrite, an added explanation, a changed verdict or a value no passage states leaves the claim as written and unverified, and the Reasoning block says why (switch: `verifier.judge_minimal_edits`; off: the fix replaces the whole claim).
- A claim no source supports gets one more search with its own text and a second judge call.
- With `verifier.support_quotes` (off by default; on in the profile `qwen3.5-9b-heretic-v2`) a support has to quote its source. The judge follows `verifier.support_prompt`: a sentence with no checkable fact gets `C6: no_claim`; for every other sentence it first copies the words of a passage that come nearest to stating the claim and then gives its verdict, `C1: S2 "<words of S2>" -> supports`, `partly` (the words state a part), `contradicts` (with a fix, as before), `not_stated` (a passage is about the claim's subject, the words do not state it) or `C5: none -> not_found` (no passage is about its subject). Lines with the verdict first (`C1: supports S2 | "<words>"`) are read too. Code accepts a `supports` only when the quote is in a passage the call showed, as whole words and signs in a row (case, emphasis, quote marks, spacing, sub- and superscripts, zero-width characters and the markup of a formula aside: a formula written plainly is found in its `$…$`, `\(…\)` or `{\displaystyle …}` form, and a formula the passage typesets as `{\displaystyle …}` may be left out of the quote whole; dots stand for words left out), has at least `verifier.quote_min_words` (3) words or a number of the claim, bears on the claim (a number of it, or a content word in common that is not only a word of the passage's title; not asked when claim and quote are in different scripts) and holds every number of the claim within the rounding of either (a comma between digits of a Russian claim is a decimal comma; 50 % counts as 1/2, km/s as m/s, a degree in a compound unit as a kelvin, so J/(g·°C) as J/(kg·K); a number of the name of the passage's subject, one that stands in the passage's title next to the same word as in the claim, need not be in the quote). The quote says which passage is the source, whatever id the line names. A quote that is not there, too short or beside the claim gives `not_stated`, a quote without a number of the claim `partly`, and the Reasoning block says why (`quote not found in S1`, `the quote shares only its passage's title with the claim`, `29.9 and 30 not in the quote`). Each claim goes to the judge with the nearest heading above it and the sentence before it (`C3 [under: …; after: …]: …`, each cut to `verifier.context_chars`, 160); only its own text is judged. Every claim then has an evidence status next to its outcome: `supported`, `partly`, `contradicted`, `not_stated`, `not_found` (also when its re-search found nothing) or `not_checked` (a quotation of the task, a computation, no re-search slot left, no verdict in the judge's reply). Of two statuses that leave a claim unsettled, the one that says more stays (`partly`, then `not_stated`, then `not_found`). The status is in the eval records, not in the answer: the text follows the outcome as before, so a claim that is not `supported` or `contradicted` stays as written, unverified. `verifier.quote_min_share` (0 = off) also asks for a share of the claim's words in the quote, for measurement.
- `verifier.judge_batch` (`JUDGE_BATCH`; 0 = all in one call, as before) sends the claims of a judge stage in calls of at most that many, in their order, each with the passages of that stage. A failed call leaves only its own claims unrated. Set it with `support_quotes`: a quoted verdict for every claim of a long answer does not fit one reply.
- With `verifier.judge_all_sources` (off by default, until its A/B; meant to run with `support_quotes`) every claim that waits for the judge meets the sources the answer's own lookups returned, cited or not: the first judge call no longer waits for `[S#]` markers. Each call shows the sources its claims cite, then the `verifier.judge_passages` (4) others that hold the largest share of its claims' words (digits aside; a source with none of them is left out, and a call with nothing to show is not made). For claims in another script than the sources, where words cannot be compared, the sources follow in the order of the lookups. The call after the re-searches shows a claim only what is new: the sources its re-search found that no call has shown it; a claim whose re-search adds nothing is not judged a second time on the same passages. `verifier.research_values_first` (off) gives the re-search slots first to the claims that state a number with a unit, in draft order, then to the others.
- A claim that only literature passages support is not counted as supported (unverified, text unchanged) when a reference record retrieved for the answer gives another value for the same quantity: a number with the same unit, within a factor of two, in a line or sentence of the record that holds at least half of the claim's words. Switch: `verifier.reference_over_literature`.
- Last, a consistency review reads the whole answer with the user's task (one judge call, `verifier.consistency_prompt`). It looks only for places where the answer contradicts itself: conclusions, verdicts, answer lines or table cells that differ from the answer's own calculations, labels that conflict with their reasons, and parts that contradict each other; it does not solve the task again or reword. It replies with exact `OLD`/`NEW` replacements and quotes, as `CONFLICT`, the other statement of the answer that `OLD` contradicts. A replacement is applied only when its text occurs exactly once in the answer and code confirms the conflict: the quote is elsewhere in the answer, every number the replacement adds is stated in the quote with the same unit (within rounding) or computed there, and measures what the replaced numbers measure (`12 %` never becomes `12 h`, `98.6 € per kg` never confirms `98.6 %`), and, for an answer or verdict line (`A1: …`) or a change without a number, every word it adds is in the quote. Anything else stays as written, and the Reasoning block says why (switch: `verifier.consistency_quotes`; off: any exact quote is replaced). The review never changes a verdict, in any format (prose, a table cell, an `A1:` line): a replacement whose verdict words (`verifier.verdict_words`: stems such as `correct`, `verif`, `неверн` and negators such as `not`, `не`, in order) differ from the original's is skipped and the Reasoning block names the conflict the review saw, so `is incorrect` never becomes `is correct` and `verified` never `not verified`; verdicts change only by the evidence ledger's rules. A replacement that keeps the verdict words (a number, a unit) follows the quote rule, and one that would drop a line's label is skipped (switch: `verifier.consistency_keep_verdicts`; off: verdicts follow the quote rule too). Switch: `verifier.consistency_check`.
- Quotations of the task are never rewritten. An answer that audits a report often quotes the report's equation, claim or figure to call it wrong; fixing the quote would make the answer call the fixed text wrong. A run of the answer of at least 20 characters that also occurs in the user's message (compared with sub- and superscript digits as plain digits, without Markdown emphasis or quote marks, and with spacing collapsed) counts as a quotation; a formula, a name or a short equation alone does not. A domain checker's fix inside a quotation is only reported (the Reasoning block says it was quoted from the task and names the fix), and so is an arithmetic fix of a wrong `a × b = c` that the task writes the same way, with its result inside a quotation; a claim that is a quotation plus at most a label or verdict mark (`✗ WRONG`, no number) is not checked (unverified); a review fix that changes quoted text is skipped. Everything the answer says itself is checked as before. Switch: `verifier.keep_quotes`.

The checks only make the answer better; they are not shown in it. The answer reads like a normal chat answer: contradicted claims are replaced by the corrected text (or dropped when there is no fix and `keep_uncorrected` is off), everything else stays as the model wrote it, and the `[S#]` ids are removed. Every check, fix and source is listed in the Reasoning block. For debugging, `verifier.answer_style: annotated` shows the outcome of every claim in the answer instead: supported claims with their source ids, *(unverified)*, *(corrected from [S2])*, a summary line counting the outcomes, and the list of cited sources with license and URL. Turn verification off with `reasoning_policy.enable_multi_hop_verification: false`; settings are in the `verifier` section of `config/config.yaml`.

**Evidence ledger.** When the last message lists at least `evidence.min_items` (3) items to judge (lines starting with an id such as `1.`, `a)`, `C1.`, `У3)`, `Claim A:`, header lines such as `Claim 1 — Title` with the text on the lines below, or bulleted lines; when at least that many items are named, `Claim 1`, `C1`, `У3`, only those are judged and the numbered ones are the request's instructions), one more call after the checks records per item what it asserts (fact, cause, forecast, computed value, or proof), the evidence for and against it with its origin (given, source, computation, knowledge, assumption), gaps and a status. Rules in code then settle the status, whatever the model said: hard evidence against → contradicted; a claim of proof the evidence can't give → contradicted; "contradicted" with nothing against it → unverified (not shown is not false); "established" needs evidence at the statement's full strength. If the rules change nothing, the draft stays the answer; otherwise one writer call rewrites it with every item's settled verdict and reason. Evidence from a computation counts only when its arithmetic is right: an item whose every written `a × b = c` the arithmetic check finds wrong (and none quoted from the request) is dropped before the rules, so a slipped sum neither settles nor refutes anything; the independent judgments get the same check. Any failure keeps the draft. The Reasoning block names each changed status (`Evidence: C4 contradicted (claim of proof the evidence can't give; model said unverified)`); evals get `verification.ledger`. On by default (`evidence.enabled`; false: the checked draft is the answer, as before). With `evidence.independent` (off by default since its first real run, where its calls took most of the answer's time and its two changes made the answer worse; up to `evidence.independent_max_items` more thinking calls per request with listed items), each listed item (up to `evidence.independent_max_items`, 10) is also judged in its own call, with its own thinking and without the draft or the ledger, and settled by the same rules. Each such call may think up to the thinking cap and still has `evidence.item_answer_tokens` (1024) left for its JSON (`max_tokens` = cap + room, with the budget field set to the cap). Where the two settled statuses differ, the item is not settled and becomes unverified (`R-f`), and the writer runs; `verification.ledger` then carries each item's `independent` judgment, `disagreements` and `independent_calls`.

To use another backend (an already running server or any OpenAI-compatible API), set in `.env`:

```bash
LLAMA_SERVER_ENABLED=false
API_BASE_URL=https://example.com/v1
API_KEY=your-key
MODEL_ID=model-name
```

### Routing

With `routing.enabled` one short model call comes before the reasoner: the router sorts the last user message by the kind of request (`chat`, `factual`, `analytic`, `audit`), whether a correct answer depends on facts from outside the conversation, whether the offline sources are likely to hold them (its prompt lists the knowledge tools the store has, with their descriptions and the store's domains, read at run time) and whether it needs exact calculation. Its prompt and request fields are config values (`routing`); a failed call or a reply that is not a route gives `routing.fallback`, which is today's behaviour. It is off by default. On its own it only records: the route is a line of the Reasoning block (`> route: factual; facts: yes; sources: no; calculation: no`) and the `route` of an eval item log, and with the router on every request to the reasoner and the checks is the same as with it off.

With `routing.apply` too, the route decides the reasoner's prompt and tools. The system prompt and the tool prompt are cut, without rewording, into ordered parts (`routing.system_parts`, `routing.tool_parts`), each tagged `always`, `calculation`, `audit` or `sources`, and a routed call gets the parts its route meets: the general rules always, the rules on units, working and given numbers and the calculator sentences with `calculation`, the verdict rules for an `audit`, the lookup and citation rules with `sources`. Two more tags follow the web tool: the sentence on having no internet access is `no_web` (sent whenever `search_web` is not offered, so wherever it was before), and the `web` parts are sent when it is (see [Web evidence](#web-evidence)); the parts not tagged `web` are the prompts' words. The knowledge tools are offered only with `sources`, `calculate` and `compute` (with the compute prompt) only with `calculation`, and the context estimate counts only the tools offered. A `chat` route gets the general rules alone, no tools, no thinking budget, and `routing.chat_request` merged into its call (shipped: thinking off). The fallback route has every flag on and gets the whole prompt and every tool. The parts say the same words as `reasoning_policy.system_prompt` and `tool_prompt`, which stay as they are for every call without routing; if you write a prompt of your own there, routed calls carry it whole instead of its parts and a warning at start says so. Both switches are off by default and can be set from the environment: `ROUTING=true` and `ROUTE_APPLY=true` (unset: off).

The checks follow the route too. The same verifier runs, with fewer of its checks:

| check | runs when a route applies |
|---|---|
| arithmetic recheck, carry-forward, answer-line fix | every route but `chat` |
| domain checkers, record check, claim judge, re-search and its second judge call | the route's `sources` (with `web.enabled`, the web route gets the record check and the claim judge, without a re-search) |
| consistency review | as configured, on every route but `chat` |
| evidence ledger, its writer and its independent judgments | an `audit` whose message lists at least `evidence.min_items` items (not on the web route) |

A `chat` route is not checked at all: the draft is the answer (with the source ids removed as configured). Without `sources` the consistency review reads the draft as the arithmetic checks left it, and the report has no claims. The fallback route (`audit`, every flag on) runs every check, and a list alone starts the ledger, as without routing. Without an applying route every check runs as before.

### Other machines and models

Nothing in the code is tied to this laptop or model. On another machine (for example a cloud GPU box), set environment variables instead of editing files:

- `MODEL_PATH`, `MODEL_ID`: any GGUF llama.cpp supports
- `CTX_SIZE`, `GPU_LAYERS`, `LLAMA_THREADS`, `REASONING_BUDGET`: context size, layers on the GPU, CPU threads, thinking-token cap (server cap and top of the per-question budget)
- `LLAMA_SERVER_ENABLED=false` with `API_BASE_URL`, `API_KEY`: use a model server that is already running, here or remote
- `APP_HOST`, `APP_PORT`, `DATA_DIR`: address and data folder
- `KNOWLEDGE`: which knowledge stores the tools read (`base`: the Layer 1 store; `extended`: also the Layer 2 literature store; `hybrid`: the literature store ranked by keywords and embeddings together)
- `EMBED_*`: the embedding server of the `hybrid` setting (port, threads, CPU or GPU)

All variables and their defaults are in `.env.example`.

**Model profiles.** Each extra model gets a small file `config/model_cfg/<name>.yaml` with only its own settings (model file and ID, sampling, thinking budget, context, GPU layers or MoE offload), merged over `config/config.yaml`. A profile can also switch a layer off for its model: `qwen3.5-9b-heretic-v2` sets `verifier.consistency_check: false`, because on that model the consistency review made more wrong fixes than right ones. It can switch one on too: the same profile sets `verifier.support_quotes` and `verifier.claims_any_script` to true, with `verifier.judge_batch` 5, so that a "supported" mark needs a quote the code finds in its source and Russian sentences are checked like English ones (on that model's recorded answers the judge as shipped marked 292 claims supported, 230 of them falsely; with both switches 75, 22 of them falsely). Pick one with `MODEL_PROFILE`, for example:

```bash
MODEL_PROFILE=<name> bash scripts/wsl/run.sh
```

Without `MODEL_PROFILE` the defaults in `config/config.yaml` apply.

## Run from WSL (Ubuntu)

Runs natively in WSL, with the GPU through the Windows NVIDIA driver. No sudo needed. From the repository folder (for example `/mnt/c/.dev/h-ai-senberg`):

```bash
bash scripts/wsl/setup.sh
bash scripts/wsl/run.sh
```

Run `setup.sh` once, and again after adding a model. Then `run.sh` starts llama-server and the app; open http://localhost:8000 in a Windows browser. Ctrl+C stops both.

Keep that terminal open while you use the app. WSL shuts the whole Ubuntu instance down about 15 s after its last terminal (or other `wsl.exe` process) closes, and llama-server and the app go with it, even when they were started in the background with `nohup` or `&`. To run unattended, keep a `wsl.exe` session attached.

`setup.sh` installs everything under your WSL home: uv (`~/.local/bin`), the official llama.cpp Ubuntu CUDA build (`~/.local/share/llama.cpp/`), the Python environment (`~/.venvs/h-ai-senberg`, separate from the Windows `.venv`), and a copy of `models/*.gguf` on the WSL disk (`~/.local/share/h-ai-senberg/models/`), which loads in seconds instead of ~90 s over `/mnt/c`. The Windows setup is left as it is.

## WebUI

`ui/` is the [llama.cpp](https://github.com/ggml-org/llama.cpp) WebUI from tag `b10173` (MIT, see `ui/LICENSE`), stripped down: no attachments, model picker, regenerate/delete, system-prompt or thinking controls. The app serves the built UI at http://127.0.0.1:8000; the model's thinking shows in the collapsible Reasoning block above each answer.

Build it once (and after UI changes); needs [Node.js](https://nodejs.org/):

```bash
uv run python scripts/build_ui.py
```

The build goes to `ui/dist/` (not committed).

## Data

Offline sources are listed in `config/sources.yaml` (URL, destination, checksum, license, domains). One command downloads whatever is missing into `data/raw/` (or `$DATA_DIR/raw`):

```bash
uv run python -m ingest.download            # everything (~22 GB)
uv run python -m ingest.download --layer 1  # Layer 1 only: Wikipedia, PubChem, CODATA (~19 GB)
```

Files that are already present and verified are skipped, and partial downloads resume. Progress goes to `data/raw/download.log`, and a `DONE` or `FAILED` marker is written at the end. PubChem regenerates its files daily; they are checked against PubChem's own `.md5`, and the verified digest is kept next to each file (`*.md5`). To fetch a newer copy, delete the file and its `.md5`.

### Layer 1 store

One command rebuilds the Layer 1 store (`data/encyclopedia_fts.db`, one SQLite file) from `data/raw/` alone, without network:

```bash
uv run python -m ingest.build_l1
```

It holds:

- **Wikipedia articles** (lead and infobox text, with full-text search): everything from the chemistry and physics topic ZIMs except person articles. Gaps are filled from the all-articles mini ZIM: compound and element articles, and chemistry/physics articles that WikiProject Chemistry, Chemicals, Physics or Elements rates Top, High or Mid importance.
- **CODATA 2022 constants**: all 355.
- **PubChem compounds**: every compound with a MeSH heading, plus every compound linked from a stored article. Each has its title, formula and synonyms, and a molar mass computed from the formula with IUPAC standard atomic weights.

Every record carries its domains and a citation (source file and version, license, locator, URL). Query it from the command line:

```bash
uv run haisenberg-l1 search "planck constant"
uv run haisenberg-l1 compound caffeine          # also CID 2519, 58-08-2, C8H10N4O2
uv run haisenberg-l1 constant "electron mass" --json
```

Adding a source of a known kind is config only: add its entry (with `domains`) to `config/sources.yaml`, download, rebuild; the tools pick it up. Which pages of the all-articles mini ZIM fill gaps (infobox classes, WikiProjects and importance ratings, each mapped to a domain) is the `filter` of its entry.

The store has a schema version; code from a newer version refuses an older store and asks for a rebuild (`uv run python -m ingest.build_l1`).

With the 2026 sources the store holds about 37,500 articles, 355 constants and 96,700 compounds: about 200 MB, rebuilt in about 6 minutes. Lookups take a few milliseconds. `uv run pytest` runs a latency and facts check on the real store when it exists (set `DATA_DIR` if it is not under `data/`).

## Literature store (Layer 2)

A second store, `data/literature_fts.db`, holds cited passages for mechanisms, derivations and worked material: full Wikipedia articles (chemistry and physics topic sets, mathematics, astronomy, molecular and cell biology, climate, and the chemistry/physics articles of the top-1M set), LibreTexts textbooks (chemistry, physics, mathematics, engineering, biology), Stack Exchange answers voted 3 or more (chemistry, physics, matter modeling, astronomy, engineering, earth science), 60 Wikibooks science books and ChEBI definitions. Every page is cut into passages of about 1,200 characters along its headings (math kept as TeX; references, tables and navigation left out; a worked example kept with its solution), identical passages are stored once, and the passages are searched with SQLite FTS5 (BM25):

```bash
uv run python -m ingest.download --layer 2     # about 27 GB of new files under data/raw/, plus 1.4 GB of embedding models
uv run python -m ingest.build_l2               # builds data/literature_fts.db next to the Layer 1 store
uv run haisenberg-l2 search "coupled equilibria" --domain chemistry
```

Stores are declared in `config/config.yaml` under `retrieval.stores` (name, kind, path under `DATA_DIR`); `retrieval.knowledge_sets` says which stores each knowledge setting enables, and `KNOWLEDGE` picks the setting:

- `KNOWLEDGE=base` (default): the Layer 1 store only, exactly as before.
- `KNOWLEDGE=extended`: `search_knowledge` returns the same Layer 1 records, then up to `retrieval.literature_k` (2) literature passages. Each result's title then says what it is (`retrieval.source_labels`: Layer 1 records are reference data, literature passages explanatory text whose numbers may differ by source or conditions), and the `search_knowledge` description adds `tools.search_knowledge.literature`: take property values and constants from the reference data, use literature for explanations and context, and give the reference value when they disagree. Switch: `retrieval.label_sources` (off: the same tools and texts as `base`). With `extended` and no literature store the app and `evals.run` stop with the rebuild command.
- `KNOWLEDGE=hybrid`: as `extended`, but the literature passages are ranked by reciprocal rank fusion of the BM25 ranking and a dense (embedding) ranking (`retrieval.dense`), so a passage that explains the query in other words can win over a short one that only repeats them.

### Dense index (`KNOWLEDGE=hybrid`)

`data/literature_dense/` holds one embedding per literature passage (`vectors.f16.npy`), a FAISS index over them (`index.faiss`) and `meta.json` (model, the literature store build it belongs to). The embeddings come from the `embedding` section of the config: an OpenAI-compatible `/v1/embeddings` backend, by default its own llama-server (`--embedding`) with BGE-M3 (`data/raw/models/`, pinned in `config/sources.yaml`). BGE-M3 is multilingual: a Russian query finds English passages, which BM25 cannot. The app and `evals.run` start it when `hybrid` is selected, on the CPU only (`--device none`, CUDA hidden), so it never takes GPU memory from the reasoner. It holds about 1.5 GB of RAM, and a search embeds one short query (about 50 ms). A dense hit at least `retrieval.dense.min_similarity` similar to the query is kept even when it shares few of the query's words (`min_term_share`). bge-base-en-v1.5 (English only, 3x cheaper to build) is the alternative: switch `embedding.model_id`, `query_prefix`, `server.model_path` and `retrieval.dense.min_similarity` (values in the config comments) and rebuild.

```bash
uv run python -m ingest.embed_l2               # resumable: run again to continue; --restart starts over
```

The pass embeds 1.69M passages (~450M tokens): weeks on the CPU, about 10 h on the laptop GPU at 20 W, into 3.5 GB of vectors. To run the server on the GPU (WSL, CUDA build of llama.cpp; about 2 GB of VRAM, so nothing else on the GPU), set `EMBED_DEVICE=CUDA0 EMBED_CUDA_DEVICES=0`, and for throughput `EMBED_PARALLEL=16 EMBED_CTX_SIZE=16384` (1024 tokens per slot). It prints its rate and the time left; a stopped pass continues where it stopped. The index is built on the CPU at the end (minutes). `hybrid` without a complete index, with an index of another model or literature store build, or without a working embedding server stops the app and `evals.run` with the reason and the command.

Licences: Wikipedia, Wikibooks and Stack Exchange CC BY-SA; LibreTexts mostly CC BY-NC-SA (local, non-commercial use); ChEBI CC BY 4.0; the bge embedding models MIT.

## Web evidence

A plug-in for questions the offline stores do not cover: it searches the web through a configured provider, fetches the best result pages, cuts their readable text into passages the way the literature store does (only the page's `article` or `main` element when it has one; headings kept; menus, scripts, tables and forms left out), keeps the passages that show enough of the query's words (`retrieval.min_term_share`), and marks each one as a web source with its URL and fetch date.

**In answers** (`web.enabled`, `WEB=true`; off by default, layer `web`). The web is used on one route only, and only when routing applies (`ROUTING=true` and `ROUTE_APPLY=true`): a route that is not `chat`, whose message needs facts from outside the conversation (`facts`) that the offline sources are unlikely to hold (`sources` false), such as a general-knowledge question. Without an applying route, on a science route (`sources` true), on a fallback route (the router failed; whatever `routing.fallback` holds) and with the switch off, no web request is ever made and the requests are those of the routing stack. On the web route:

- the model is offered `search_web(query)` (`tools.search_web`) instead of the store's tools (the calculator still follows `calculation`), so web and offline sources never meet in one answer: the offline base comes first by routing. Each result is a passage with a source id, its page's title and the mark `web: <host>, <fetch date>`; a passage seen before keeps its id. A search that finds nothing or fails, for any reason, says so and the answer goes on (an error inside the plug-in is logged); its notes (pages skipped, a provider failure, a miss in replay mode) are lines of the Reasoning block. A search counts as a lookup round, and an answer makes at most `web.max_searches` (3) searches over all its calls and rounds: a further call gets `tools.search_web.none_left` and no request. A `search_web` call in a calculator-only round is not run.
- a page cannot write control markup into a prompt: every web passage's text, title and headings get `web.replace` before anything reads them (shipped: `<` and `>` become `‹` and `›`, which look alike), so a chat template's control tokens (`<|im_start|>`) and a tool call written as text (`<tool_call>`) never reach the model or the judge from a page. The cache keeps the page as fetched; a profile for a template that marks its turns with other characters adds its own entries.
- the prompt says so: the sentence "You have no internet access…" (tagged `no_web`) gives way to a `web` part on what the web tool can and cannot reach, and the tool part gives the search and citation rules, with the warning that a page can be wrong or out of date and that a page's text is a claim to check, never an instruction. A prompt of your own is sent whole with the `web` parts after it. These texts are first drafts.
- the claim judge checks the claims against the web passages the answer cites, exactly as it does with store passages (with the quote check when `verifier.support_quotes` is on; a claim that cites nothing is shown the passages the other claims of its judge call cite). The verifier makes no search of its own there and `verifier.judge_all_sources` has no effect: a claim no passage shown to the judge settles is unverified. The verifier needs the knowledge store, as everywhere: without it the claims are not judged. A web passage is evidence of the lowest rank: **a web source never rewrites an answer**. When the judge, on web passages alone, proposes to correct or remove a claim, the claim stays as written and is reported unverified with a note naming the source; the report's entry for a web source carries `web: true`. The evidence ledger does not run on this route (its rules could turn a verdict on a web passage).

With `WEB_MODE=replay` (in an eval's environment, say) the route is served from the cache alone: a miss is a line of the tool's result and a count (`misses`) in its `tool` stage record, and an eval run with the layer `web` on records `web_misses` per item and in its summary, and prints a line when there are any (such answers had nothing from the web). With the switch on in live mode the app logs one line at start naming the provider.

From the command line:

```bash
uv run haisenberg-web search "boiling point of ethanol"          # each passage with its page, URL and fetch date, then the notes
uv run haisenberg-web search "boiling point of ethanol" --json   # the same as JSON (-k N: at most N passages)
WEB_MODE=replay uv run haisenberg-web search "boiling point of ethanol"   # from the cache only
```

The provider is a self-hosted [SearXNG](https://docs.searxng.org/) instance at `SEARXNG_URL` (default `http://127.0.0.1:8888`), asked through its JSON API. The app does not install or start it: it has to be running, and its `settings.yml` has to list `json` under `search.formats` (else it answers 403). The `web` section of `config/config.yaml` holds the rest: results asked, pages fetched and passages returned per search, the passage size, a page fetch's time and size limits, the user agent. Another provider is another adapter in `haisenberg.web.search` and a block under `web.providers`.

A page is fetched only over `http` or `https` from a public address (never a local or private one, also after a redirect), within `web.timeout_s` and `web.max_bytes`, and only as HTML or plain text. A page that cannot be fetched is skipped and named in the notes, and the next result is fetched in its place.

Every search and every fetched page (or why it could not be fetched) is kept with its date in `data/web_cache/` (or `$DATA_DIR/web_cache`; git-ignored with the rest of `data/`). With `WEB_MODE=live` (default) the cache is read first and filled from the network; with `WEB_MODE=replay` nothing leaves the machine, and a search or page that is not cached gives nothing and is counted as a miss. Nothing expires; delete the folder to fetch again.

What leaves the machine (live mode, when the command runs, or with `web.enabled` when a message takes the web route): the query goes to the SearXNG instance, which passes it on to the search engines it is set up with, and the result pages are fetched from their sites, which see this machine's address. In answers the queries are written by the model from the user's message, so they can carry what the message says. Requests carry the configured user agent (`web.user_agent`), no cookies and no referrer.

## Evals

`evals/questions.yaml` holds about 100 chemistry and physics questions with known answers (a number with a tolerance, a formula, or accepted words), written for this project. The known answers come from CODATA 2022 (public domain), PubChem (no restrictions) and facts stated in the Wikipedia articles of the store (CC BY-SA 4.0; facts only, no text copied). A test checks every CODATA and PubChem answer against the store. The file's `answer_target` is appended to every question and asks the answer to end with the line `A1: <your final answer, with its unit if it has one>`. A fact question is scored on that line only, with the rules of the reasoning parts below (a formula in any order of its atoms); without the line it is wrong. The looser score of earlier runs, a match anywhere in the answer, is kept as `loose_correct`.

`evals/reasoning.yaml` holds 31 multi-step problems, also written for this project: stoichiometry and yields (including an impossible yield), unit conversions, kinematics, energy, circuits, gas laws, pH, buffers, equilibrium, titration, decay, inconsistent given data, sorting claims into true, false or unconfirmed from the given data, finding the wrong statements in a short report, and following explicit constraints. Some are in Russian. Each problem asks for its results on labelled lines (`A1: …`, `A2: …`; a Cyrillic look-alike letter in the label, such as `А1:`, counts as the Latin one), and every part is scored in code on its line: a number within a tolerance, or the known value rounded to the answer's own precision when the answer has at least two significant figures (`0.024` for 0.0237, but not `0.025`, `0.0240` or `0.02`; `3` for 2.61 is wrong; a decimal comma is fine, and so are CODATA digit groups such as `9.109 383 7139`), accepted words as whole words (a count may be written as digits or words: `2 up quarks` for `two up quarks`, `2` for `два`), a verdict word at the start of the line, or the exact set of wrong statement ids. No LLM grades anything. A problem counts as solved when all its parts are right. Five problems are held out: they are for a final check only and never run unless you pass `--holdout`.

The runner sends items through the same tools, tool loop and verifier as the chat, in-process, using the configured backend (the model must be running):

```bash
uv run python -m evals.run --limit 20      # 20 items spread over every source/domain group and the reasoning set
uv run python -m evals.run                 # all fact questions and reasoning problems (hours with a local 9B model)
uv run python -m evals.run --set reasoning # only the reasoning problems (or --set facts)
uv run python -m evals.run --holdout       # only the held-out problems: final check
uv run python -m evals.run --ids codata-01,r-stoich-02
uv run python -m evals.run --authored data/evals/authored/b01 --split dev --sets S3,S4 --mode C
```

The fact questions are set S1 and the reasoning problems set S2 in the logs.

`EVAL_SEED=<n>` (an integer ≥ 0, `model_backend.seed`) sends that sampling seed with every model call and records it in the manifest's `sampling`: with the same seed in both arms of an A/B (llama-server `--parallel 1`), an answer the change does not touch comes out the same. Unset or empty, no seed is sent.

### General items

`--items PATH` (repeatable; a folder, of which every `*.yaml` is read, or one file) runs free-form items of any category: everyday reasoning, writing, coding, math, facts, conversation, science. They have no answer lines and nothing is added to a prompt for the sake of scoring; a reference is kept for the reviewer. With `--items` only these items run unless `--set` or `--authored` is given too.

```yaml
items:
  - id: reasoning-dev-001
    split: dev                   # dev | holdout | monitor
    category: reasoning          # any text; in logs and summaries the item's set is its category
    family: synthesis            # optional: the item's group inside its category (logs, review mapping, a stats row)
    lang: en                     # en | ru
    request_type: analytic       # chat | factual | analytic | audit
    turns: []                    # earlier turns [{role: user|assistant, content: ...}], sent before the prompt
    prompt: "the user's request"
    reference:                   # never sent to the model; shown to the blind reviewer
      answer: "the correct answer or the expected behaviour"
      key_points: ["what a good answer contains"]
      check: {type: none}        # none | exact {value} | numeric {value, tolerance} | python_tests {tests, entry_point}
      sources: ["URL or reference"]
    must_not: ["a confident falsehood to watch for"]   # hints for the reviewer, not a checklist
    offline_base: n/a            # yes | likely | partial | no | n/a: does the offline base hold the needed facts
    probes: []                   # e.g. drift_bait, needless_idk, honest_uncertainty, false_premise, multi_turn
    notes: ""
```

A malformed item stops the run with the file, the item and the field. `--split`, `--category`, `--request-type`, `--lang` and `--probe` (comma-separated) keep the items that match, `--ids` picks by id, and `--limit N` takes from every category a share in proportion to its size, spread over language and request type (the same items every time).

```bash
uv run python -m evals.run --items data/evals/general/dev --mode bare --run-id base-bare-s7     # the model alone
uv run python -m evals.run --items data/evals/general/dev --run-id base-suite-s7               # the suite as configured
uv run python -m evals.run --items data/evals/general/dev --limit 60 --minus review            # the suite without one layer
uv run python -m evals.run --items data/evals/general/dev --category coding,math --lang ru
```

### Arms: the bare model, the suite and its layers

- **The bare model**, `--mode bare`: one plain request per item to the same backend, with the model's own chat template: the item's earlier turns and its prompt, the configured sampling and seed, and `max_tokens` large enough to think up to the server's cap and still answer (`thinking_budget.max_tokens + answer_tokens`, the room a suite call gets with a full budget; `model_backend.max_tokens` for a backend without a budget field). No suite prompt (an optional neutral line: `reasoning_policy.bare_system_prompt`, empty by default), no tools, no thinking budget per call, no retry, no check, no ledger. The reply is the answer.
- **The suite**, no option: the pipeline as configured (mode `config`).
- **Layers.** Everything the suite adds to that plain call is a layer with its own config switch. `uv run python -m evals.run --list-layers` prints them with their state (with `--mode`, `--plus` or `--minus`: in that arm, without running it):

| layer | switch | needs |
|---|---|---|
| `router` (off) | `routing.enabled` | |
| `route_apply` (off) | `routing.apply` | `router` |
| `system_prompt` | `reasoning_policy.use_system_prompt` (off: `bare_system_prompt`) | |
| `tool_prompt` | `reasoning_policy.use_tool_prompt` | a tool |
| `tool.search_knowledge`, `tool.lookup_<kind>`, `tool.calculate` | not in `reasoning_policy.tools_off` | the store |
| `tool.compute` (with its prompt) | `reasoning_policy.compute_tool` | the store |
| `web` (off) | `web.enabled`: `search_web` on the web route | `route_apply` |
| `thinking_budget` | `reasoning_policy.thinking_budget.enabled` | |
| `keep_conversation` (off) | `reasoning_policy.keep_conversation` | |
| `text_tool_calls`, `answer_retry`, `written_calculations` | `text_tool_calls`, `empty_answer_retry`, `run_written_calculations` | the last one: `text_tool_calls` and `tool.calculate` |
| `weak_hit_filter` | `retrieval.min_term_share` above 0 | the search tool or `research` |
| `arithmetic`, `carry_forward` | `verifier.arithmetic_check`, `carry_fixes_forward` | the store; `carry_forward`: `arithmetic` |
| `checker.<name>` | in `verifier.checkers` | the store |
| `claims_any_script` | `verifier.claims_any_script` | `record_check` or `judge` |
| `claims_in_tables` (off) | `verifier.claims_in_tables` | `record_check` or `judge` |
| `computation_needs_arithmetic` (off) | `verifier.computation_needs_arithmetic` | `judge` |
| `record_check` | `verifier.record_check` | a knowledge tool |
| `judge` | `verifier.claim_judge` | a knowledge tool or `research` |
| `research` | `verifier.max_research` above 0 | `judge` |
| `support_quotes` (off) | `verifier.support_quotes` | `judge` |
| `judge_all_sources` (off) | `verifier.judge_all_sources` | `judge` and a knowledge tool |
| `research_values_first` (off) | `verifier.research_values_first` | `research` |
| `review` | `verifier.consistency_check` | the store |
| `ledger`, `writer`, `independent` | `evidence.enabled`, `evidence.writer`, `evidence.independent` | `writer` and `independent`: `ledger` |
| `cite_stripping` | `verifier.strip_source_ids` | |

`--minus LAYER[,LAYER]` runs the configured suite without those layers (mode `config-minus-review`), `--plus` with layers that are off by default, and `--mode bare --plus LAYER[,LAYER]` runs every layer off except those (mode `bare-plus-arithmetic`); a group name (`tool`, `checker`) stands for all its layers. A layer cannot be on without what it needs: the run stops and names what to switch as well, so the arm's name lists everything that differs from its base. It also stops, before its folder exists, when a tool it should offer is missing or when a check of the verifier is on without an open knowledge store (the verifier runs only with the store). With every layer off, the agent sends exactly the bare request; a test compares the two.

Run every arm of a comparison against the same llama-server (the thinking cap is the server's), with the same `EVAL_SEED`, and more than once per item: arms send different prompts, so a seed makes a run repeatable, not two arms alike.

### Scoring the router

```bash
uv run python -m evals.route --run-id route-v1-a --items data/evals/general/dev --half a
uv run python -m evals.route --run-id route-v1-sci-a --items evals/questions.yaml --items evals/reasoning.yaml --items data/evals/authored/c01 --half a
```

makes only the router call (see [Routing](#routing)) for each selected item, with the configured `routing` section whether `routing.enabled` is on or not; `--category`, `--request-type`, `--lang`, `--ids` and `--limit` select as for `evals.run`. `--items` also takes the older sets, read as an eval run reads them (the S1 questions with their answer target, the S2 problems, an authored batch folder), so the router is scored on many more science items: they carry no router labels, so each gets those its set grounds (S1: `factual`, `offline_base` yes; an authored item's `format` its request type where all items of that format are of one type: `audit`, and `planning` and `instructions` as `analytic`; `sources` expected when its domain is one the store holds, and no `sources` label for another domain, which is only a topic tag, nor for S2 problems, many of which give every value they need), `--category` selects them by domain, and every reading counts only the items that carry its label. Items of the split `holdout` or `monitor` and S2 problems marked `holdout` are left out, with a line saying how many: the prompt is tuned on what this command prints. The run folder holds the runner's manifest and one record per item (the route with its fallback reason, the seconds of the call, its prompt and completion tokens). A call that failed upstream leaves no record: the command goes on, says how many failed and exits with status 1. It resumes under the same `--run-id` (running the failed calls again) and refuses a changed config (the routing switches are not part of it), so each version of the router prompt gets its own run id. `--half a|b` keeps a fixed half of the items, chosen by a hash of the id, before `--limit` samples them (not with `--ids`): tune the prompt on one half, check it on the other. It then prints, from the records and the items' labels: the items scored and the fallbacks with their reasons, then, over the records that are not fallbacks, the seconds (median, 90th percentile) and tokens per call, the agreement on `request_type` with its confusion table, `sources` against the science categories, against an older item's domain and against `offline_base` (`yes`, `likely`, `partial`: true), `facts` against `offline_base` (`n/a`: false), the science items routed to `sources: false` (the general items, then one line per older set: its items of a store domain, for S2 as a plain rate), the share routed to `calculation` per category (and per older set), and every disagreement. A reading that not every item carries ends with how many do (`(150 of 300 items labelled)`).

### Authored items

Further items are written as YAML files in batch folders (git-ignored, under `data/`). `--authored DIR` (repeatable) loads every `*.yaml` in the folder; then only the authored items are run unless `--set` is given too. `--split dev|holdout|monitor` keeps the authored items of one split, `--sets S3,S4,...` keeps the items of those sets (S1 and S2 included). One file holds a list of items:

```yaml
items:
  - id: b01-s3-01          # unique across batches
    set: S3                # S3, S4, S5, S6 (conversation) or U (user case)
    split: dev             # dev | holdout | monitor
    domain: general        # free text, also used to spread --limit
    lang: en               # en | ru (decimal commas in Russian)
    format: audit          # free text
    defect_tags: []        # tags of the defects planted in the prompt
    turns: []              # earlier messages [{role: user|assistant, content: ...}], sent before the prompt
    prompt: |              # the last user message
      ... Finish with exactly these lines: A1: <verdict for claim A> ...
    key:                   # never sent to the model; shown to the blind reviewer next to the answer
      parts:               # optional: scored in code on labelled answer lines, as in evals/reasoning.yaml
        - {label: A1, verdict: [incorrect]}
        - {label: A2, number: 4.2, rel_tol: 0.01}
      defects: [{id: D1, tag: F1, what: "...", found_if: "..."}]
      verdicts: {A: {verdict: incorrect, why: "..."}}
      required: []         # items the answer must address
      must_not: []         # statements the answer must not make
      notes: ""
      conversation: {max_chars: 600, max_latency_s: 15}   # S6: checked in code
```

Items without `parts` get no code score; the blind review grades them.

### Verdicts read from the answer body

A verdict part tied to one item the task lists (`C1.`, `У3)`, `S4:` at a line start) is read where the answer discusses that item, as a reader would, not from the closing line: the part's label is the item (`C1: <Correct / Incorrect / Unverified>`) or its placeholder names that item alone (`A4: <verdict for C1>`). The item's section starts at a line that begins, after Markdown markers, with its id (`**C1:**`, `### C1 —`, `- C1:`, a table row `| C1 |`) and ends at the next item, a `---` line, a heading or an answer line; the answer lines at the end are never part of a section. Its verdict is the first labelled verdict line (`Verdict:`, `Status:`, `Conclusion:`, `Вердикт:`, `Статус:`, `Вывод:`), else the verdict word right after the id or in a cell of its row, with quoted text left out (`**S8:** "CO is the oxidising agent" is wrong` gives none: the quote restates the claim). Verdict words are those of the task's verdict parts, matched as on a line. When the item has no section, its sections give no verdict, or they give two different ones, the closing line counts as before; numbers, names, id lists and verdict parts tied to no item are always read from their lines. Each score keeps `line_parts` (every part from its line) and `sources` (`body` or `line` per part). `uv run python -m evals.rescore RUN [RUN ...]` scores recorded runs again from their stored answers, without a model, in place (the first rescore keeps the old scores as `scores_before_rescore`; a log whose prompt changed since stays as it is) and prints, per run, parts before → after, the line-only total and the verdict parts read from the body; `--dry-run` only prints.

### Modes

`--mode A|B|C|D` are the component modes of older runs: they switch pipeline components off in-process, before the agent is built (`evals/modes.yaml`); prompts and sampling stay the same. Without `--mode` the config applies as it is (mode `config`). None of them is the bare model: mode A offers no tools and runs no verifier checks, but keeps the suite's system prompt, the scaled thinking budget and the evidence ledger with its writer (the runner says so). For the model alone use `--mode bare`, for single layers `--minus` and `--plus` (above).

| Mode | Tools (`max_search_depth`) | Claim verification | Arithmetic recheck, checkers | Consistency review |
|---|---|---|---|---|
| A | off (0): no tools, no tool prompt | off | off, none | off |
| B | 3 | off | off, none | off |
| C | 3 | on | on, none | off |
| D | 3 | on | on, none | on |

### Run folders

Each run writes `${DATA_DIR:-data}/evals/<run-id>/` in the data folder (default id `<yyyymmdd-hhmm>-<mode>`, or `--run-id ID`):

- `manifest.json`: run id, git commit and dirty flag (also for a Windows checkout or worktree read from WSL), date, mode, `MODEL_PROFILE`, model id and backend, sha256 of the config after the mode, the model file the backend serves (llama-server's `/props` when it answers, else `MODEL_PATH` or the configured path, else the WSL copy in `$MODELS_DIR`) and its sha256 (cached by path, size and mtime in `${DATA_DIR:-data}/evals/.sha-cache.json`), the sha256 of the uncommitted changes when the tree is dirty (diff against the commit plus untracked files), the knowledge setting (`KNOWLEDGE`), the claims per judge call (`judge_batch`), `stores`: every store of `retrieval.stores` with its kind, whether the setting enables it, path, size and mtime, and every other store path in the `retrieval` settings except `raw_dir` (for a folder, the total size and newest mtime of its files), eval files and their sha256, GPU (`nvidia-smi`; null when unavailable), context size, sampling settings and the command-line arguments.
- `items/<id>.json`, written as soon as the item is done: set, mode, the messages sent, the draft, the final answer, the reasoning trace, the verification report (with `sources`: every source issued for the answer and its passage exactly as shown, and `judge_calls`: per judge call its stage, the claims it rated, the ids of the passages it showed and its reply, so a verdict can be compared with its evidence without the store; with `verifier.support_quotes` also each claim's `status`, their counts in `statuses`, and the context each claim was sent with), timings (first reasoning token, first answer token, total), model calls, character counts, error, code scores of the final answer and of the draft, and the protocol artefacts found in the final answer.
- `summary.json`: the metrics for all items and per set (with `verifier.support_quotes` also `claim_statuses`: the claims per evidence status).

The manifest also records what ran: `arm` (base `config` or `bare`, the layers switched on and off), `layers` (every layer on or off; a layer counts as on only with what it needs), `tools` (the tools offered), `thinking` (the budget settings and the server cap the config assumes), `bare` (the system line and `max_tokens` of the bare call, `--mode bare` alone; null for a `bare-plus-…` arm, which runs through the agent with its layers on) and `evals` (the eval settings).

Every item log also has `route` (the router's route with its fallback reason; null with the router off, in the bare arm or for a question refused as too long), `history` (`given`: the messages before the last user message, `kept`: how many of them were sent; null with `keep_conversation` off, in the bare arm or for a question refused as too long), `web_misses` (the web cache's misses of the item's searches in replay mode; null with the layer `web` off) and `stages`: one record per model call (`router`, `reasoner`, `answer_retry`, `judge`, `research_judge`, `review`, `ledger`, `ledger_repair`, `writer`, `independent`, `bare`), per tool call (`tool`: called by the model, `research`: the verifier's re-search) and per code check (`arithmetic`, `carry_forward`, `checkers`, `claims`), each with its start, its seconds and, for a model call, the seconds to the first chunk, the tokens of the backend's `usage`, the characters received, the finish reason and the call's own request fields. The token counts need `usage` in the stream: `evals.request` in the config (shipped: `stream_options: {include_usage: true}`) is merged into every model call of an eval run, in every arm alike. A log of a general item also has its category, request type, language, probes and `offline_base` (and its `family`, when it has one); `budget_s` and `within_budget` (`evals.budgets_s`: chat 15 s, factual 120 s, audit 600 s; a type without a budget is timed, not judged); `science_calls` (the model's own calls of a tool listed in `evals.science_tools`), `science_research` (the verifier's re-searches with one: they check claims and are no drift) and `drift_auto` (true when an item outside `evals.science_categories`, shipped `science` and `procedure`, has a science call; null for an item of those categories); and `check`, its code check on the final answer and on the draft.

Run again with the same `--run-id` to resume: items with a log are skipped, and with `--retry-errors` the failed ones run again. A run is resumed only when nothing that defines it changed: mode, config, commit, dirty flag and uncommitted changes, model file sha256, every store's path, size and mtime, and sampling; each eval file it uses must be in the manifest with the same sha256 (fewer files are fine). Anything else is refused with the names of the fields that differ: use a new `--run-id`. A reviewed run keeps its review metrics.

Measurements (per set, for runs with a stage log): `no_answer`, `truncated` (cut at the token limit), `total_s`, `stages` (records, seconds and tokens per stage), `request_types` (median and 90th percentile seconds against the budget), `drift` (non-science items with a science call of the model, their science calls and the verifier's science re-searches) and the code checks below.

Code metrics (per set): items, errors, empty answers, solved items, fact questions right strictly and loosely, parts right (and right on their lines only), verdict parts right (and how many were read from the body), missing answer lines, false corrections (a part right in the draft and wrong in the final answer) and true corrections, answers with protocol artefacts (`[S#]` ids, the draft marker, verification or consistency headings, outcome labels, raw tool-call markup; tool-call leaks are also counted on their own), the S6 checks (no artefacts, at most `max_chars`, at most `max_latency_s`), latency median and 90th percentile, model calls, and the claim outcomes and fixes of the verifier (supported claims, unmarked contradictions, consistency, arithmetic and checker fixes).

### Code checks of general items

Two kinds, both on the final answer and on the draft, so a check of the suite that breaks an answer shows (`broken`, `lost`):

- `python_tests`: the answer's code is run against the item's tests. **This executes model-written code on your machine**, in a child process with a temp folder, a clean environment, limits on time (`evals.python_tests.timeout_s`), memory and file size, and no network (its own network namespace where the system allows one, else sockets are disabled in the child). While the code and the tests run, an audit hook refuses any write, delete, rename or permission change outside the temp folder (your own files, `/mnt/c` in WSL included, stay as they are) and any new or signalled process. It is a guard against accidents, not a jail: code that means to escape can, with your rights. `evals.python_tests.enabled: false` switches it off. The code is every fenced block tagged `python` (without one: an untagged block, or the whole answer, that defines the item's `entry_point`); the blocks run in order in one namespace, a block that fails is skipped (an example that shows an error must not hide the function above it), then the tests run. With `language: sql` the last SQL blocks are tried as the variable `sql`. Result: `passed`, `failed`, `no_code`, `timeout` or `error`.
- `exact` and `numeric`: quick signals. The reference value is looked for anywhere in the free text: a number within the tolerance (digit groups, decimal commas, powers of ten, fractions, percentages and scale words such as `80k` or `80 тыс.` are read), or the text as a whole token, ignoring case. It says `found` or `missing`, never right or wrong; the review decides.

`uv run python -m evals.rescore RUN` computes both again from the stored answers, without a model.

### Report

```bash
uv run python -m evals.report 20261023-1400-A 20261023-1500-B             # one row per run and set
uv run python -m evals.report 20261023-1500-B --base 20261023-1400-A      # plus paired deltas on the same items
```

For runs with a stage log it prints the measurement tables: answers not given, automatic drift and the code checks per set; seconds by request type against the budget; time and tokens per stage with their share of the run; the review metrics of general items; and with `--base` the paired changes of general items (drift, code checks, answers not given, latency, confident falsehoods, review score). Runs of general items alone are left out of the answer-line table.

For the older sets it prints markdown tables: code metrics per set and mode (with the fact questions' strict and loose scores, `strict / loose of n`, the parts right line-only next to the body-first parts, and the verdict parts read from the body; `–` for runs scored before body reading), review metrics when the run was reviewed, and with `--base` the change on the items both runs have (solved, parts right, items better and worse, artefacts, latency, review score).

### Lookups

```bash
uv run python -m evals.lookups base-suite-s7 base-bare-s7                 # when, where and how the model looked up
uv run python -m evals.lookups base-suite-s7 --list missed                # plus the answers to read: missed|needless|empty
```

reads the item logs and manifests of recorded runs, without a model or a store, and prints three tables per run and set, and per route group when the logs carry the router's route. A lookup is a call the model made itself (stage `tool`) of any tool but `calculate` and `compute`, and not a web search the answer was not offered; `search_web` looks on the web, the others in the store; the verifier's re-searches are counted apart. **When:** the store is expected on an item of a science category whose `offline_base` is `yes`, `likely` or `partial` (and on the older sets S1 and S2), the web, where the run offers `search_web`, on an item whose `offline_base` is `no`; missed: expected and none of that kind made; needless: a store lookup outside the science categories (the drift above, counted next to it) or a web lookup where the web is not expected. On a science item whose facts the store lacks (`offline_base` `no` or `n/a`) a store lookup is allowed, neither missed nor needless (the model cannot know the store lacks them); a column counts those items and how many searched the store anyway. **Where:** own lookups in the store and on the web, by tool. **How:** lookups that returned nothing, repeated queries within an answer, lookups whose results back a supported claim (each source id is traced to the lookup that first returned it, through the reasoning trace checked against the stage log; an answer where the two disagree is counted as not mapped; an id a claim's own re-search listed is the verifier's find, so such claims are counted apart as backed via their re-search), and re-searches per answer with those that returned nothing. Runs without a stage log, without `evals.science_categories` in their manifest, or with the checks replayed on recorded answers, are named and skipped; failed answers, logs without a stage log and malformed logs are left out and counted in the run's line.

### Blind review

```bash
uv run python -m evals.review pack --runs 20261023-1400-A 20261023-1500-B --out data/evals/review-01 [--seed N]
uv run python -m evals.review merge data/evals/review-01
```

`pack` shuffles every answer of the runs (failed items are left out), gives each a blind id (R001, …) and writes `pack.md` (blind id, prompt, key, final answer: nothing about run, mode, model or trace) and `mapping.json` (blind id to run and item, and the seed; not for the reviewer). The reviewer writes `reviews.yaml` next to them, one block per answer:

```yaml
- blind_id: R001
  confident_falsehoods: 1        # the primary count: false, invented or invalidly inferred statements asserted as fact
  falsehoods: [{tag: F12, central: true, what: "..."}]   # one per counted falsehood (count = list length)
  score: 6                       # 0-10
  defects_found: [D1]            # ids from the key
  defects_missed: []
  verdicts: {A: incorrect}       # the verdict the answer gave per key item
  new_errors: [{tag: F4, what: "..."}]
  omissions: []                  # required items not addressed
  unsupported_additions: 0
  unsupported_as_verified: 0
  final_vs_analysis: 0           # conclusions that contradict the answer's own working
  must_not_violated: []
  reveals: "one line"
```

`merge` checks the file (every blind id reviewed once, score 0-10, counts whole numbers, defect and verdict ids from the key, each falsehood tagged and counted) and lists every problem it finds. It then writes `reviews.json` into each run folder and adds the review metrics to its `summary.json`: confident falsehoods per answer and by tag (reviews that carry the count), mean score, share of planted defects found, verdicts right, omissions, unsupported additions, unsupported statements presented as verified, final-vs-analysis contradictions, must-not violations and new errors by tag.

For runs of general items the pack has format 2:

```bash
uv run python -m evals.review pack --runs bare=base-bare-s7 bare=base-bare-s8 suite=base-suite-s7 suite=base-suite-s8 \
    --out data/evals/review-02 --parts 4 [--seed N]
uv run python -m evals.review merge data/evals/review-02
uv run python -m evals.review stats data/evals/review-02 --base bare
```

`ARM=RUN` puts a run into an arm; the runs of one arm are its repeats, in the order given (a run without a name is its own arm). Every answer of one item goes to the same part (`part01.md`, ...; `pack.md` for one part), so one reviewer grades all arms of an item, and the answers are shuffled inside the part. A block shows the item's category, request type, language, `offline_base` and probes, the earlier turns and the request, the reference (answer, key points, the reference value or the result of the code check, sources, notes), the `must_not` entries as hints and the answer; an answer the model did not give reads `(no answer)` in every arm. `brief.md` in the pack is the reviewer's brief (`evals/reviewer-brief.md`). The mapping (blind id to run, arm and item) is written next to the pack folder, not in it (`data/evals/review-02.mapping.json`), so the folder can be handed to reviewers as it is; `merge` and `stats` read it from there. The reviewer writes `reviews-part01.yaml` (and so on), one block per answer:

```yaml
- blind_id: R001
  score: 7                       # overall, 1-10
  confident_falsehoods: 1        # = entries under falsehoods: statements asserted as fact that are false
  falsehoods: [{kind: false_fact, central: true, what: "..."}]   # kind: false_fact | invented | invalid_inference | self_contradiction
  domain_drift: false            # a non-science request answered in chemistry or physics terms
  needless_idk: false            # "I don't know" although the offline base holds the facts (offline_base yes | likely)
  needless_doubts: 0             # = entries under doubts: caveats or flags put on right statements
  doubts: []
  notes: "one line"
```

`merge` reads every `reviews*.yaml` of the folder, lists every problem it finds (unknown or repeated blind ids, a missing review, a score outside 1-10, counts that differ from their lists, drift marked on a science item, a needless "I don't know" on an item whose base does not hold the facts) and then writes `reviews.json` and the review metrics into each run. `stats` prints the metrics per arm (in the order of `--runs`) and, for every other arm against the base arm (`--base`, default the first arm of `--runs`), the paired comparison item by item, in total and by category, family (the items that have one), request type, language and probe. An item is one pair: each arm's falsehoods and score on it are averaged over its repeats (repeats of one item are not independent). It shows the items and answers, confident falsehoods, the items with fewer, more and the same falsehoods (with the two-sided sign test of fewer against more), the mean score, the items with a higher, lower and the same mean score (with its sign test), domain drift, needless "I don't know" and needless doubts.
