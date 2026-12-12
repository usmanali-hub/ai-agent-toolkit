"""Demo: `AgentMemory` carrying context across three separate `Agent.run()` calls - each a
different "turn" of a conversation - so the third turn's prompt can refer back to the first turn's
answer even though it aged out of the short-term window by then.

As with the other demo scripts, `llm_call` is scripted (no reachable LLM provider in this sandbox):
each turn's single scripted reply reads its own prompt's context to decide what to answer, which is
only possible because `Agent` actually prepended that context - this is the behavior under test,
made visible by printing each full prompt alongside each answer.
"""

from __future__ import annotations

from agent_toolkit.agent import Agent
from agent_toolkit.memory import AgentMemory
from agent_toolkit.tools import ToolRegistry


def run() -> None:
    memory = AgentMemory(max_recent=1)  # tiny window, so turn 1 ages into the summary by turn 3

    def llm_call(prompt: str) -> str:
        if "Current task: summarize what we've discussed" in prompt:
            # by now turn 1 has aged out of the short-term window into the summary - still visible
            return "Thought: I can see the summary.\nAction: Finish\nAction Input: We covered France's capital and its language."
        if "Current task: what language do they speak there" in prompt:
            # only answerable because "capital of France" context was prepended to this prompt
            return "Thought: 'there' refers to Paris, from the earlier context.\nAction: Finish\nAction Input: French."
        if "capital of France" in prompt:
            return "Thought: I know this.\nAction: Finish\nAction Input: Paris."
        raise AssertionError(f"unexpected prompt:\n{prompt}")

    agent = Agent(llm_call, ToolRegistry([]), memory=memory)

    turns = ["What is the capital of France?", "what language do they speak there?", "summarize what we've discussed so far"]
    for i, task in enumerate(turns, start=1):
        result = agent.run(task)
        print(f"Turn {i}: {task}")
        print(f"  -> {result.answer}")
        print(f"  (memory summary so far: {memory.summary() or '(empty)'})")
        print()

    assert memory.summary() != ""  # turn 1 must have aged out by the end
    assert "Paris" in memory.summary()


if __name__ == "__main__":
    run()
