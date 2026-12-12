"""Integration tests proving `Agent` actually uses an `AgentMemory` when given one: earlier
exchanges show up in later prompts, and every finished run gets recorded."""

from agent_toolkit.agent import Agent
from agent_toolkit.memory import AgentMemory
from agent_toolkit.tools import ToolRegistry


def _no_tool_registry() -> ToolRegistry:
    return ToolRegistry([])


def test_agent_without_memory_sends_the_bare_task_with_no_prior_context():
    prompts = []

    def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return "Thought: done.\nAction: Finish\nAction Input: answer"

    agent = Agent(llm_call, _no_tool_registry())
    agent.run("first question")
    assert "first question" in prompts[0]
    assert "Current task:" not in prompts[0]


def test_agent_with_memory_prepends_prior_context_on_a_later_run():
    prompts = []

    def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return "Thought: done.\nAction: Finish\nAction Input: 4"

    memory = AgentMemory(max_recent=3)
    agent = Agent(llm_call, _no_tool_registry(), memory=memory)

    agent.run("What is 2+2?")
    agent.run("And what about 3+3?")

    # the second call's prompt must carry the first exchange forward
    assert "What is 2+2?" in prompts[1]
    assert "Current task: And what about 3+3?" in prompts[1]
    # but the first call had no prior context to prepend
    assert "Current task:" not in prompts[0]


def test_agent_only_records_a_finished_run_not_a_max_steps_or_parse_error_run():
    memory = AgentMemory()

    def never_finishes(prompt: str) -> str:
        return "Thought: still going.\nAction: nonexistent\nAction Input: x"

    agent = Agent(never_finishes, _no_tool_registry(), max_steps=2, memory=memory)
    agent.run("a task that never finishes")

    assert memory.recent() == []
    assert memory.summary() == ""


def test_agent_records_the_original_task_not_the_memory_augmented_one():
    memory = AgentMemory(max_recent=3)

    def llm_call(prompt: str) -> str:
        return "Thought: done.\nAction: Finish\nAction Input: ok"

    agent = Agent(llm_call, _no_tool_registry(), memory=memory)
    agent.run("task one")
    agent.run("task two")

    assert [e.task for e in memory.recent()] == ["task one", "task two"]
