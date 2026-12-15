from agent_toolkit.jsontools import JsonToolRegistry, call_tool
from agent_toolkit.memory import AgentMemory, make_memory_summarizer_tool


def test_summarizer_tool_reports_no_summary_yet_when_empty():
    memory = AgentMemory(max_recent=1)
    registry = JsonToolRegistry([make_memory_summarizer_tool(memory)])
    result = call_tool(registry, "summarize_memory", "{}")
    assert "No summary yet" in result


def test_summarizer_tool_reflects_the_live_memory_after_exchanges_age_out():
    memory = AgentMemory(max_recent=1)
    registry = JsonToolRegistry([make_memory_summarizer_tool(memory)])

    memory.record("What is the capital of France?", "Paris.")
    memory.record("What is 2+2?", "4.")

    result = call_tool(registry, "summarize_memory", "{}")
    assert "What is the capital of France?" in result
    assert "Paris." in result


def test_summarizer_tool_takes_no_arguments():
    memory = AgentMemory()
    tool = make_memory_summarizer_tool(memory)
    assert tool.parameters["required"] == []
    assert tool.parameters["properties"] == {}
