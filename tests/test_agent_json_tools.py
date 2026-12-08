"""Integration tests proving `Agent` drives a `JsonToolRegistry` correctly: Action Input is parsed
and schema-validated as JSON, not passed through as a free-text string - see agent.py's `_act`."""

from agent_toolkit.agent import Agent
from agent_toolkit.calculator import make_calculator_tool
from agent_toolkit.jsontools import JsonToolRegistry


def _json_calculator_registry() -> JsonToolRegistry:
    return JsonToolRegistry([make_calculator_tool()])


def test_agent_calls_a_json_tool_with_structured_arguments():
    script = iter(
        [
            'Thought: compute it.\nAction: calculator\nAction Input: {"expression": "6 * 7"}',
            "Thought: done.\nAction: Finish\nAction Input: 42",
        ]
    )

    def llm_call(prompt: str) -> str:
        return next(script)

    agent = Agent(llm_call, _json_calculator_registry())
    result = agent.run("What is 6 times 7?")

    assert result.succeeded
    assert result.answer == "42"
    assert result.steps[0].observation == "42"


def test_agent_feeds_invalid_json_action_input_back_as_an_observation():
    script = iter(
        [
            "Thought: oops.\nAction: calculator\nAction Input: not json at all",
            "Thought: that failed.\nAction: Finish\nAction Input: gave up",
        ]
    )

    def llm_call(prompt: str) -> str:
        return next(script)

    agent = Agent(llm_call, _json_calculator_registry())
    result = agent.run("some question")

    assert result.succeeded
    assert "invalid JSON" in result.steps[0].observation


def test_agent_feeds_schema_validation_failure_back_as_an_observation():
    script = iter(
        [
            "Thought: oops.\nAction: calculator\nAction Input: {}",
            "Thought: that failed.\nAction: Finish\nAction Input: gave up",
        ]
    )

    def llm_call(prompt: str) -> str:
        return next(script)

    agent = Agent(llm_call, _json_calculator_registry())
    result = agent.run("some question")

    assert result.succeeded
    assert "missing required argument" in result.steps[0].observation
