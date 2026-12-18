# agent-toolkit

A small, tested toolkit for building LLM agents from scratch: the ReAct
plan/act/observe loop and a minimal tool interface, with no agent framework
underneath. Every piece here - the prompt format, the parser, the loop, the
one tool - is plain Python you can read end to end in a few minutes.

## Why from scratch

Frameworks like LangChain or AutoGPT hide the agent loop behind a chain of
abstractions. That's convenient once you trust it, but it also hides exactly
the mechanics worth understanding first: how a model's free-text reply gets
turned into a tool call, how the result gets fed back in, and what happens
when the model asks for a tool that doesn't exist or returns something that
doesn't parse. This project builds those pieces directly so the mechanics
stay visible.

## The ReAct loop

[ReAct](https://arxiv.org/abs/2210.03629) interleaves reasoning and acting:
on each step the model writes a `Thought` (why it's doing what it's about to
do), an `Action` (which tool, or `Finish`), and an `Action Input`. The agent
runs that action, appends the result as an `Observation`, and feeds the
whole transcript back in for the next step. `src/agent_toolkit/react.py`
defines the exact text format:

```
Thought: <reasoning about what to do next>
Action: <a tool name, or Finish>
Action Input: <the tool's input, or the final answer>
```

`build_react_prompt` assembles the instructions, the available tools (from
a `ToolRegistry.describe()`), the task, and the scratchpad of prior
steps/observations into one prompt. `parse_react_step` reads a model reply
back into a `ReActStep`, raising `ReActParseError` if any of the three
fields is missing.

**A deliberate simplification**: real ReAct implementations typically use a
raw completion endpoint and stop the model's generation right after
`Observation:`, so the model can't hallucinate its own fake observation.
That's a provider-specific mechanism (stop sequences behave differently
across APIs). Here, `llm_call` is treated as a black box that returns one
*complete* step (Thought/Action/Action Input) per call - the caller is
responsible for not letting the model run past that point, however it talks
to its underlying model. This keeps `agent.py` provider-agnostic at the cost
of leaving stop-sequence handling as the caller's problem.

## The agent loop

`src/agent_toolkit/agent.py`'s `Agent.run(task)` is the plan/act/observe
loop itself:

1. Build the prompt from the task and the scratchpad so far.
2. Call `llm_call` with it.
3. Parse the reply. A parse failure stops the loop immediately
   (`stopped_reason="parse_error"`) rather than retrying or guessing -
   there's no reliable way to recover a malformed step.
4. If the action is `Finish`, return the `Action Input` as the answer
   (`stopped_reason="finished"`).
5. Otherwise, run the named tool. An unknown tool name or a tool that
   raises an exception both become a plain-text `Observation` (`"Error:
   ..."`) fed back to the model, rather than crashing the loop - a
   malformed or hallucinated tool call from the model is an expected
   failure mode here, not a bug in the agent.
6. Append the step, extend the scratchpad, and go to 1.
7. After `max_steps` (default 6) with no `Finish`, stop
   (`stopped_reason="max_steps"`).

`AgentResult` carries the final answer, every `Step` taken, the
`stopped_reason`, and a `succeeded` property (`True` only when
`stopped_reason == "finished"`).

## Tools, kept deliberately minimal

`src/agent_toolkit/tools.py` defines a `Tool` as just a name, a one-line
description (spliced into the prompt so the model knows the tool exists),
and a `Callable[[str], str]`. A `ToolRegistry` is a read-only lookup from
name to `Tool`, built once, with duplicate names rejected at construction.

This is intentionally the smallest interface that lets the loop work. A
richer tool interface - structured, JSON-schema-validated arguments instead
of one free-text string, plus a calculator/web-search/file-tools set - is
separate, later work in this repo, not duplicated here. The one tool
included now (`calculator.py`) exists to exercise the loop end to end in
tests and the demo, nothing more.

### The calculator tool

`calculate(expression)` evaluates arithmetic (`+ - * / ** ()`, unary
`-`/`+`) and always returns a string, including on failure
(`"Error: ..."`), since every tool is expected to hand the agent text back
rather than raise.

It evaluates by walking a parsed `ast` tree and allowlisting only number
literals, binary ops, and unary ops with the arithmetic operators above -
deliberately not `eval()`. `eval()` executes arbitrary Python: attribute
access, function calls, `__import__`, anything the string contains. Since
the input here is an LLM's free-text `Action Input` - effectively
untrusted, prompt-injectable text - that's not a theoretical risk. Walking
the AST and only ever calling `ast.Add`/`ast.Sub`/etc.'s own operator
functions on numbers makes code execution structurally impossible rather
than filtered by pattern-matching. `tests/test_calculator.py` proves this
directly: expressions like `"__import__('os').system('echo pwned')"`,
`"open('/etc/passwd').read()"`, and `"[].__class__"` are not blocked by a
blocklist, they simply have no path through the allowed node types and
return an `"Error: ..."` string.

## Demo

Since no real LLM provider is wired up in this sandbox, `scripts/agent_loop_demo.py`
scripts a fake `llm_call` with four hand-written ReAct replies that solve
`"What is (12 * 7) plus 5, then divided by 2?"` using the calculator tool
step by step, then runs the real `Agent` against them:

```
$ python scripts/agent_loop_demo.py
Step 1:
  Thought:     I need 12 * 7 first.
  Action:      calculator
  Action Input:12 * 7
  Observation: 84

Step 2:
  Thought:     Now add 5 to that result.
  Action:      calculator
  Action Input:84 + 5
  Observation: 89

Step 3:
  Thought:     Now divide by 2.
  Action:      calculator
  Action Input:89 / 2
  Observation: 44.5

stopped_reason: finished
answer: 44.5
```

Everything from `build_react_prompt` through `Agent.run` to `_act` is the
real implementation; only the "model" is scripted. Swapping in a real LLM
call (e.g. an Anthropic or OpenAI completion, parsed the same way) is the
only change needed to run this against a live model.

## Running it

```
pip install -e ".[dev]"
pytest -q            # or: make test
ruff check .
mypy                  # strict mode, against src/
python scripts/agent_loop_demo.py   # or: make demo
```

CI (`.github/workflows/ci.yml`) runs all four on every push, plus the demo
script itself as a smoke test that the whole loop still produces the right
answer end to end.

## The fuller tool interface: JSON-schema-validated tool calling

`tools.py`'s `Tool`/`ToolRegistry` (above) passes `Action Input` through as
one opaque string - fine for a single-argument calculator, but it doesn't
scale to tools that take several named arguments, or let a model's
malformed call be caught before the tool body ever runs. `jsontools.py`
builds the richer interface that module's docstring deferred:

- **`schema.py`** is a small, dependency-free JSON Schema validator -
  `type`, `properties`, `required`, `enum`, `additionalProperties: false`,
  `minLength`/`maxLength` and `pattern` (string), `minimum`/`maximum`
  (number/integer), and `items` (array, validating every element against a
  nested schema) on an object schema - which is what a flat tool-arguments
  schema in practice needs. It's hand-rolled rather than pulling in the
  `jsonschema` package, in keeping with this repo's "no framework, read it
  end to end" approach, and doubles as documentation of exactly which
  subset of the spec is supported. A value whose top-level type doesn't
  match its schema skips the length/range/pattern checks for that value
  (there's no sound way to check `minLength` against a non-string) rather
  than raising from inside the validator itself.
- **`JsonTool`** pairs a name and description (as before) with a
  `parameters` JSON Schema - the same shape Anthropic's and OpenAI's
  tool-calling APIs use - and a `run: Callable[[dict], str]`.
- **`call_tool(registry, name, raw_arguments)`** parses `raw_arguments` as
  JSON, validates it against the named tool's schema, and only then calls
  `run`. An unknown tool name, invalid JSON, a non-object JSON value, or a
  schema violation all raise `ToolCallError` with a message meant to be fed
  straight back to the model as an `Observation` - by the time a tool's
  `run` is actually called, its arguments are guaranteed to match its
  schema, so the tool body itself never needs to re-check.
- **`agent.py`'s `Agent`** now accepts either a `ToolRegistry` (Action Input
  as free text, the original behaviour) or a `JsonToolRegistry` (Action
  Input as a JSON object, validated via `call_tool`), detected by type in
  `_act`. Both failure paths - a bad tool name, invalid JSON, a schema
  violation, a tool's own exception - become a plain-text `Observation`
  rather than crashing the loop, extending the same recovery philosophy
  `_act` already used for the simpler interface.

### Today's three tools

- **`calculator.py`'s `make_calculator_tool()`** wraps the same safe
  AST-based `calculate` from before behind a `{"expression": "..."}`
  schema.
- **`web_search.py`'s `make_web_search_tool()`** - **with an honest
  caveat**: this sandbox has no outbound access to a real search API, so
  it searches a small fixed in-memory corpus by lexical word-overlap, not
  the live web. The corpus is a stand-in (like the scripted `llm_call`
  everywhere else in this repo); the tool *interface* - a `{"query": "...",
  "max_results": ...}` schema in, ranked text results out - is what a real
  search API would sit behind with no change to the agent loop. `query` is
  bounded with `minLength`/`maxLength` and `max_results` with
  `minimum`/`maximum` (1-10), exercising `schema.py`'s range checks.
  `SearchCache` is a small `OrderedDict`-based LRU cache over
  `(query, max_results)` - the same pattern as the sibling
  rag-knowledge-assistant project's `CachedAnswerer` - so a repeated
  search doesn't re-score the (fixed, deterministic) corpus.
- **`file_tools.py`'s `make_file_tools(root)`** builds `read_file`,
  `write_file`, and `list_dir`, each sandboxed to a `root` directory chosen
  at construction time. Every path argument is resolved with
  `Path.resolve()` (following symlinks) and checked to still be inside the
  resolved root before any filesystem operation runs; a path that would
  escape via `..`, an absolute path, or a symlink raises
  `PathEscapesRootError` instead of touching the filesystem - the same
  "make the attack structurally impossible, not filtered" approach as the
  calculator's AST-walking. `tests/test_file_tools.py` proves the
  traversal rejection directly.

`scripts/json_tools_demo.py` runs all three tools through the real `Agent`
loop end to end with a scripted model: look up what ReAct is via
`web_search`, save a note about it via `write_file`, then confirm it via
`read_file`.

```
$ python scripts/json_tools_demo.py
Step 1:
  Thought:      I should look this up.
  Action:       web_search
  Action Input: {"query": "ReAct reasoning acting"}
  Observation:  1. ReAct: Synergizing Reasoning and Acting in Language Models - ...

Step 2:
  Thought:      Now I'll save a short note about it.
  Action:       write_file
  Action Input: {"path": "notes.txt", "content": "ReAct interleaves reasoning and acting in an LLM agent loop."}
  Observation:  Wrote 60 characters to 'notes.txt'.

Step 3:
  Thought:      Let me confirm it was written correctly.
  Action:       read_file
  Action Input: {"path": "notes.txt"}
  Observation:  ReAct interleaves reasoning and acting in an LLM agent loop.

stopped_reason: finished
answer: Saved a note on ReAct and verified it by reading it back.
```

## Memory: short-term and summary

Every `Agent.run(task)` call starts from a blank scratchpad - fine within
one task, but it means a second call has no idea what a first call was
asked or answered. `memory.py`'s `AgentMemory` fixes that across separate
`run()` calls (a multi-turn conversation with the agent), with two tiers:

- **Short-term**: the `max_recent` most recent `(task, answer)` exchanges
  are recalled *verbatim* - exact wording matters most for what was just
  discussed.
- **Summary**: once an exchange ages out of that window, it isn't dropped -
  it's folded into a running summary instead (one line per exchange: the
  task plus the first sentence of its answer). **Honestly labeled**: this
  is a plain extractive heuristic, not a real LLM-generated summary - there's
  no reachable model in this sandbox to call for that, consistent with
  every other lexical stand-in in this repo (`web_search`'s corpus search,
  the scripted `llm_call`s). Swapping `_summarize` for a real summarization
  call is the only change a production version would need.

Pass an `AgentMemory` to `Agent(..., memory=memory)` and it's used
automatically: `run()` prepends `memory.context()` (summary, then recent
exchanges) to the task before building the first prompt, and records the
exchange once the run finishes - but only on `"finished"`, not on
`"max_steps"` or `"parse_error"`, since there's no real answer to remember
from a run that didn't produce one.

`scripts/memory_demo.py` proves this isn't cosmetic: a 3-turn scripted
conversation ("What is the capital of France?" / "what language do they
speak there?" / "summarize what we've discussed so far") where turns 2 and
3 are *only* answerable because `Agent` actually prepended the right prior
context - with `max_recent=1`, turn 1 has aged into the summary by turn 3,
and the demo asserts it's still visible there.

## Calculator safety limits

A model can hand the calculator tool an expression that's syntactically
valid arithmetic and still a denial-of-service against the process running
it: `9 ** 9 ** 9` is a handful of characters and a number with roughly 370
million digits, which can take a very long time (and a lot of memory) for
Python's arbitrary-precision integers to even compute, let alone format as
a string. `calculator.py` now enforces three limits, each checked *before*
the expensive part runs rather than after:

- `MAX_EXPRESSION_LENGTH` (200 chars) rejects an absurdly long expression
  outright, both in `calculate()` and via the JSON tool's schema
  (`maxLength`).
- `MAX_AST_DEPTH` (50) rejects a pathologically deeply nested expression
  (`((((...))))`) before recursing into it.
- `MAX_EXPONENT_MAGNITUDE` (1,000) is checked on an `ast.Pow` node's
  exponent *before* `**` is evaluated, so `9 ** 9 ** 9` is rejected for its
  outer exponent being far too large, rather than computed and then
  rejected for taking too long.

## A RAG capability, exposed as a tool

`rag_tool.py` wraps a small retrieve-then-answer pipeline as a `rag_query` `JsonTool`, so the agent
can ground an answer in a document store mid-ReAct-loop like any other tool call. It's a
from-scratch, small-scale implementation built for this repo - a `DocStore` of a handful of short
documents, lexical-overlap retrieval (the same scoring approach as `web_search.py`), extractive
sentence-level answering, and a refusal gate (`DEFAULT_MIN_SCORE = 0.2`) that returns an honest "I
don't know" rather than a confident wrong answer when nothing retrieved is a close enough match -
**not** an import of the separate `rag-knowledge-assistant` project. The two repos are kept
independently installable; `rag-knowledge-assistant` is where the full versions of these same ideas
(hybrid search, rerankers, MMR diversity, a measured refusal threshold) actually live. The point
here is the *agent integration* - wrapping retrieve-then-answer as one tool call - not re-deriving
that project's depth.

`memory.py`'s `make_memory_summarizer_tool(memory)` exposes `AgentMemory`'s running summary as a
tool too (`summarize_memory`, no arguments) - for when a task explicitly asks the agent to report on
the earlier conversation, rather than only ever having that context silently prepended to its task.

`scripts/rag_agent_demo.py` runs both together with `AgentMemory` across three turns: two grounded
`rag_query` lookups about this toolkit itself, then a third turn that calls `summarize_memory` to
report back on what was discussed - proving the tool, not just the prompt context, can see the live
memory state.

## Plan-and-execute: a layer on top of the ReAct loop

`planner.py` adds a plan-and-execute pattern, built *on top of* the existing `Agent` rather than as
a separate implementation. `PlanningAgent` takes a planner call and an executor call: the planner
call produces a numbered plan (`parse_plan` reads lines like `1. ...` or `1) ...` into a `Plan`,
raising `PlanParseError` if it can't find any), and each step is then run as its own fresh
`Agent.run()` call against the executor - so every sub-task still gets the full ReAct loop (reason,
act, observe) rather than a single shot.

Each step's sub-task string carries forward the previous step's answer as prior context, so later
steps can build on earlier results. If any sub-task doesn't finish successfully, `PlanningAgent`
stops immediately rather than pressing on with a broken chain - `PlanAndExecuteResult.succeeded` is
`False` and there's no fabricated final answer.

`scripts/plan_and_execute_demo.py` runs this for real against the calculator tool: a two-step plan
("15% of 240", then "add the square of 3") executed step by step to a final answer of `45.0`, with a
scripted LLM call standing in for a real provider (documented honestly, same as every other demo
script here).

## Error handling and tool retries

`resilience.py` wraps a `JsonTool` with two independent guards, without touching `agent.py` or
`jsontools.py` - the same "layer on top, don't reimplement" approach as `planner.py`:

- **Retries**: `RetryPolicy` + `call_with_retries` retry a bounded number of times on a configurable
  set of exception types, with exponential backoff (capped, and injectable so tests don't actually
  sleep). A non-retryable exception is raised immediately rather than consuming attempts.
- **Timeouts**: `call_with_timeout` runs the call in a worker thread and gives up after a time
  budget, raising `ToolTimeoutError` rather than letting one slow or hung tool call stall the whole
  agent loop indefinitely. (Python can't force-kill a thread, so this bounds how long the *caller*
  waits, not the underlying work itself - documented honestly in the module, same as every other
  limitation note in this project.)

`make_resilient_tool(tool, ...)` composes both around an existing `JsonTool`'s `run` function and
returns a new `JsonTool` with the same name, description, and parameters schema - a drop-in
replacement in any `JsonToolRegistry`. Both failure modes become plain-text `"Error: ..."`
Observations fed back to the model, matching `agent.py`'s existing philosophy that a tool failure
is a recoverable event for the model to react to, not a crash.

`scripts/resilience_demo.py` runs this inside a real `Agent` loop: a deliberately flaky tool that
fails twice before succeeding (recovered via retries inside a single ReAct step), and a
deliberately slow tool that exceeds its timeout budget (reported as an Observation, with the agent
recovering on its next step by calling a different tool).

## What's next

The tool interface built so far is deliberately still synchronous,
single-call-per-step, and has no retry or timeout handling around a tool's
`run` - a production agent would want all three.
