"""Demo: the agent loop driving the JSON-schema-validated tool interface (`jsontools.py`) across
all three tools built today - calculator, web_search, and the sandboxed file tools - rather than
the single string-input calculator from `agent_loop_demo.py`.

As in that script, no real LLM provider is reachable from this sandbox, so `llm_call` is a scripted
stand-in: it plays out a fixed sequence of ReAct steps that (1) looks up a fact via `web_search`,
(2) writes that fact to a file via `write_file`, (3) reads it back via `read_file` to double check,
then finishes. Swapping in a real LLM call is the only change needed to run this against a live
model and a live search API.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path

from agent_toolkit.agent import Agent
from agent_toolkit.calculator import make_calculator_tool
from agent_toolkit.file_tools import make_file_tools
from agent_toolkit.jsontools import JsonToolRegistry
from agent_toolkit.web_search import make_web_search_tool

TASK = "Look up what ReAct is, save a one-line note about it to notes.txt, then read the note back."


def _scripted_replies() -> Iterator[str]:
    yield 'Thought: I should look this up.\nAction: web_search\nAction Input: {"query": "ReAct reasoning acting"}'
    yield (
        "Thought: Now I'll save a short note about it.\n"
        "Action: write_file\n"
        'Action Input: {"path": "notes.txt", "content": "ReAct interleaves reasoning and acting in an LLM agent loop."}'
    )
    yield 'Thought: Let me confirm it was written correctly.\nAction: read_file\nAction Input: {"path": "notes.txt"}'
    yield "Thought: Confirmed.\nAction: Finish\nAction Input: Saved a note on ReAct and verified it by reading it back."


def run(root: Path) -> None:
    script = _scripted_replies()
    llm_call = lambda prompt: next(script)

    registry = JsonToolRegistry([make_calculator_tool(), make_web_search_tool(), *make_file_tools(root)])
    agent = Agent(llm_call, registry)
    result = agent.run(TASK)

    print(f"Task: {TASK}\n")
    for i, step in enumerate(result.steps, start=1):
        print(f"Step {i}:")
        print(f"  Thought:      {step.thought}")
        print(f"  Action:       {step.action}")
        print(f"  Action Input: {step.action_input}")
        print(f"  Observation:  {step.observation}")
        print()
    print(f"stopped_reason: {result.stopped_reason}")
    print(f"answer: {result.answer}")

    assert result.succeeded
    assert (root / "notes.txt").read_text().startswith("ReAct interleaves")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
