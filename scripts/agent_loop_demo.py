"""Demonstrates the agent loop end to end against a real multi-step arithmetic question, printing
the full ReAct transcript - Thought, Action, Action Input, Observation at every step.

There's no reachable LLM provider in this environment (no API key, no model to call), so the "model"
here is a small scripted stand-in: a fixed sequence of ReAct-formatted replies, written by hand to
solve this specific question step by step. This is named plainly as a stand-in, not passed off as a
real model - what it demonstrates is that the loop (`agent.py`), the prompt format and parser
(`react.py`), and the calculator tool (`calculator.py`) all work together correctly end to end;
substituting a real LLM call for `scripted_llm` here is the only change needed to use a real model,
since `Agent.llm_call` is just `str -> str`.
"""

from __future__ import annotations

from agent_toolkit.agent import Agent
from agent_toolkit.calculator import calculate
from agent_toolkit.tools import Tool, ToolRegistry

QUESTION = "What is (12 * 7) plus 5, then divided by 2?"

# Each reply corresponds to one call to Agent.run's llm_call - the first on an empty scratchpad, the
# rest on a scratchpad containing every prior step's Observation.
SCRIPTED_REPLIES = [
    "Thought: I need 12 * 7 first.\nAction: calculator\nAction Input: 12 * 7",
    "Thought: Now add 5 to that result.\nAction: calculator\nAction Input: 84 + 5",
    "Thought: Now divide by 2.\nAction: calculator\nAction Input: 89 / 2",
    "Thought: I have the final answer.\nAction: Finish\nAction Input: 44.5",
]


def run() -> None:
    replies = iter(SCRIPTED_REPLIES)

    def scripted_llm(prompt: str) -> str:
        return next(replies)

    tools = ToolRegistry([Tool("calculator", "evaluates an arithmetic expression", calculate)])
    agent = Agent(scripted_llm, tools)

    print(f"Question: {QUESTION}\n")
    result = agent.run(QUESTION)

    for i, step in enumerate(result.steps, start=1):
        print(f"Step {i}:")
        print(f"  Thought:     {step.thought}")
        print(f"  Action:      {step.action}")
        print(f"  Action Input:{step.action_input}")
        print(f"  Observation: {step.observation}\n")

    print(f"stopped_reason: {result.stopped_reason}")
    print(f"answer: {result.answer}")
    assert result.succeeded and result.answer == "44.5"


if __name__ == "__main__":
    run()
