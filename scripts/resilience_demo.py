"""Demo: `resilience.py`'s retry and timeout wrappers running inside a real `Agent` loop, not just
unit-tested in isolation.

Two scenarios, each proving the agent loop survives a tool-level failure that would otherwise have
either returned a wrong answer or hung indefinitely:

1. A deliberately flaky tool (fails with a `ConnectionError` the first two times, succeeds the
   third) wrapped with `make_resilient_tool`'s retry policy - the agent gets the right answer on
   its first and only ReAct step, because the retries happen *inside* that one tool call.
2. A deliberately slow tool (sleeps past its timeout budget) wrapped with the same helper -
   the agent's first step gets back a plain "Error: ... timeout" Observation instead of hanging,
   and recovers on its next step by using a different tool to finish the task anyway, the same way
   `agent.py` already recovers from "no such tool" or invalid-JSON errors.

As with the other demos, the executor `llm_call` is scripted - no reachable LLM provider in this
sandbox - but `Agent`, `JsonToolRegistry`, and every wrapper in `resilience.py` are the real,
non-scripted library code.
"""

from __future__ import annotations

import time

from agent_toolkit.agent import Agent
from agent_toolkit.calculator import make_calculator_tool
from agent_toolkit.jsontools import JsonToolRegistry
from agent_toolkit.resilience import RetryPolicy, make_resilient_tool

_FLAKY_FAILURES_BEFORE_SUCCESS = 2


def _make_flaky_calculator():
    base = make_calculator_tool()
    attempts = {"count": 0}

    def flaky_run(arguments: dict) -> str:
        attempts["count"] += 1
        if attempts["count"] <= _FLAKY_FAILURES_BEFORE_SUCCESS:
            raise ConnectionError(f"simulated transient failure #{attempts['count']}")
        return base.run(arguments)

    flaky = base.__class__(name=base.name, description=base.description, parameters=base.parameters, run=flaky_run)
    return make_resilient_tool(flaky, retry_policy=RetryPolicy(max_attempts=3), sleep=lambda _: None), attempts


def _make_hanging_calculator():
    base = make_calculator_tool()

    def hanging_run(_arguments: dict) -> str:
        time.sleep(0.3)
        return "too late"

    hanging = base.__class__(name=base.name, description=base.description, parameters=base.parameters, run=hanging_run)
    return make_resilient_tool(hanging, timeout_seconds=0.05, retry_policy=RetryPolicy(max_attempts=1))


def _retry_recovery_scenario() -> None:
    resilient_calculator, attempts = _make_flaky_calculator()
    registry = JsonToolRegistry([resilient_calculator])

    def executor_llm_call(_prompt: str) -> str:
        return 'Thought: compute it.\nAction: calculator\nAction Input: {"expression": "6 * 7"}'

    # After the tool call succeeds (on its 3rd internal attempt), send Finish next.
    replies = iter(
        [
            'Thought: compute it.\nAction: calculator\nAction Input: {"expression": "6 * 7"}',
            "Thought: got it.\nAction: Finish\nAction Input: 42",
        ]
    )
    agent = Agent(lambda _prompt: next(replies), registry)
    result = agent.run("What is 6 times 7?")

    print("Scenario 1: flaky tool recovers via retries")
    print(f"  internal tool attempts made: {attempts['count']}")
    print(f"  agent steps taken: {len(result.steps)}")
    print(f"  final answer: {result.answer}")
    assert attempts["count"] == _FLAKY_FAILURES_BEFORE_SUCCESS + 1
    assert result.succeeded
    assert result.answer == "42"


def _timeout_recovery_scenario() -> None:
    hanging_calculator = _make_hanging_calculator()
    backup_calculator = make_calculator_tool()
    backup_calculator = backup_calculator.__class__(
        name="backup_calculator",
        description="A second, reliable calculator tool.",
        parameters=backup_calculator.parameters,
        run=backup_calculator.run,
    )
    registry = JsonToolRegistry([hanging_calculator, backup_calculator])

    replies = iter(
        [
            'Thought: try the primary calculator.\nAction: calculator\nAction Input: {"expression": "6 * 7"}',
            (
                "Thought: that timed out - fall back to the backup tool.\n"
                'Action: backup_calculator\nAction Input: {"expression": "6 * 7"}'
            ),
            "Thought: got it.\nAction: Finish\nAction Input: 42",
        ]
    )
    agent = Agent(lambda _prompt: next(replies), registry, max_steps=3)
    result = agent.run("What is 6 times 7?")

    print("\nScenario 2: hung tool reported as a timeout Observation, agent recovers")
    print(f"  step 1 observation: {result.steps[0].observation}")
    print(f"  agent steps taken: {len(result.steps)}")
    print(f"  final answer: {result.answer}")
    assert "timeout" in result.steps[0].observation
    assert result.succeeded
    assert result.answer == "42"


def run() -> None:
    _retry_recovery_scenario()
    _timeout_recovery_scenario()


if __name__ == "__main__":
    run()
