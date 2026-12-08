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

## What's next

Tomorrow's piece in this toolkit is the fuller tool interface this one
deliberately leaves out: structured, JSON-schema-validated tool arguments,
and a calculator/web-search/file-tools set built on it.
