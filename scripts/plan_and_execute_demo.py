"""Demo: `PlanningAgent` breaking "What is 15% of 240, plus the square of 3?" into a plan up front,
then executing each sub-task with the real `Agent`/calculator tool - showing the plan itself (what a
plan-and-execute agent produces that a pure ReAct agent never does: a visible, inspectable list of
sub-tasks before any tool runs), and the second sub-task actually using the first sub-task's result,
proving the forward-context-passing described in `planner.py` isn't just prompt decoration.

As with the other demos, both `llm_call`s are scripted - no reachable LLM provider in this sandbox.
"""

from __future__ import annotations

from collections.abc import Iterator

from agent_toolkit.calculator import make_calculator_tool
from agent_toolkit.jsontools import JsonToolRegistry
from agent_toolkit.planner import PlanningAgent

TASK = "What is 15% of 240, plus the square of 3?"


def _planner_llm_call(prompt: str) -> str:
    return "1. Compute 15% of 240\n2. Add the square of 3 to the previous sub-task's result"


def _executor_replies() -> Iterator[str]:
    yield 'Thought: 15% of 240 is 240 * 0.15.\nAction: calculator\nAction Input: {"expression": "240 * 0.15"}'
    yield "Thought: that's the answer to this sub-task.\nAction: Finish\nAction Input: 36.0"
    yield 'Thought: square of 3 is 3**2, then add the prior result 36.0.\nAction: calculator\nAction Input: {"expression": "3 ** 2 + 36.0"}'
    yield "Thought: done.\nAction: Finish\nAction Input: 45.0"


def run() -> None:
    script = _executor_replies()
    executor_llm_call = lambda prompt: next(script)

    registry = JsonToolRegistry([make_calculator_tool()])
    agent = PlanningAgent(_planner_llm_call, executor_llm_call, registry)
    result = agent.run(TASK)

    print(f"Task: {TASK}\n")
    print("Plan:")
    for i, step in enumerate(result.plan.steps, start=1):
        print(f"  {i}. {step}")
    print()

    for i, (step_text, step_result) in enumerate(zip(result.plan.steps, result.step_results), start=1):
        print(f"Sub-task {i} ({step_text!r}) -> {step_result.answer}")
    print()
    print(f"succeeded: {result.succeeded}")
    print(f"final answer: {result.answer}")

    assert result.succeeded
    assert result.answer == "45.0"


if __name__ == "__main__":
    run()
