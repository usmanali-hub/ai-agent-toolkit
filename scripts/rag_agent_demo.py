"""Demo: the agent loop calling `rag_query` to answer grounded questions about this toolkit itself,
across two turns, then calling `summarize_memory` on a third turn to report back what was
discussed - all three tools (rag_query, summarize_memory, calculator, for completeness) registered
together, and `AgentMemory` carrying context between turns as in `memory_demo.py`.

As with every other demo script here, `llm_call` is scripted (no reachable LLM provider in this
sandbox): each turn's reply is hand-written to call the right tool with the right arguments, then
finish once the observation comes back.
"""

from __future__ import annotations

from collections.abc import Iterator

from agent_toolkit.agent import Agent
from agent_toolkit.calculator import make_calculator_tool
from agent_toolkit.jsontools import JsonToolRegistry
from agent_toolkit.memory import AgentMemory, make_memory_summarizer_tool
from agent_toolkit.rag_tool import make_rag_tool


def _turn_1_replies() -> Iterator[str]:
    yield (
        'Thought: Let me look this up.\nAction: rag_query\n'
        'Action Input: {"question": "How does the agent loop work?"}'
    )
    yield "Thought: Got a grounded answer.\nAction: Finish\nAction Input: It follows the ReAct Thought/Action/Observation loop."


def _turn_2_replies() -> Iterator[str]:
    yield (
        'Thought: Another lookup.\nAction: rag_query\n'
        'Action Input: {"question": "How are tool calls validated?"}'
    )
    yield "Thought: Got it.\nAction: Finish\nAction Input: Tool calls are validated against a JSON Schema before the tool runs."


def _turn_3_replies() -> Iterator[str]:
    yield "Thought: Let me check what's been discussed.\nAction: summarize_memory\nAction Input: {}"
    yield "Thought: I have the summary.\nAction: Finish\nAction Input: We covered the agent loop and tool validation."


def run() -> None:
    memory = AgentMemory(max_recent=1)  # tiny window so turn 1 ages into the summary by turn 3
    registry = JsonToolRegistry(
        [make_rag_tool(), make_memory_summarizer_tool(memory), make_calculator_tool()]
    )

    turn_scripts = [_turn_1_replies(), _turn_2_replies(), _turn_3_replies()]
    tasks = [
        "How does the agent loop work?",
        "How are tool calls validated?",
        "summarize what we've discussed so far",
    ]

    for i, (task, script) in enumerate(zip(tasks, turn_scripts), start=1):

        def llm_call(prompt: str, _script: Iterator[str] = script) -> str:
            return next(_script)

        agent = Agent(llm_call, registry, memory=memory)
        result = agent.run(task)

        print(f"Turn {i}: {task}")
        for step in result.steps:
            print(f"  {step.action}({step.action_input}) -> {step.observation}")
        print(f"  -> {result.answer}")
        print()

    assert "ReAct" in memory.summary() or "agent loop" in memory.summary().lower()


if __name__ == "__main__":
    run()
