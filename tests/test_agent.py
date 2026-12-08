from agent_toolkit.agent import Agent, AgentResult
from agent_toolkit.calculator import calculate
from agent_toolkit.tools import Tool, ToolRegistry


def _calculator_registry() -> ToolRegistry:
    return ToolRegistry([Tool("calculator", "evaluates an arithmetic expression", calculate)])


def test_agent_finishes_immediately_when_the_model_already_knows_the_answer():
    def llm_call(prompt: str) -> str:
        return "Thought: I already know this.\nAction: Finish\nAction Input: 4"

    agent = Agent(llm_call, _calculator_registry())
    result = agent.run("What is 2+2?")

    assert result.succeeded
    assert result.answer == "4"
    assert result.steps == []


def test_agent_calls_a_tool_then_finishes_using_its_observation():
    calls = []

    def llm_call(prompt: str) -> str:
        calls.append(prompt)
        if "Observation:" not in prompt:
            return "Thought: I should calculate this.\nAction: calculator\nAction Input: 6 * 7"
        return "Thought: Now I know.\nAction: Finish\nAction Input: 42"

    agent = Agent(llm_call, _calculator_registry())
    result = agent.run("What is 6 times 7?")

    assert result.succeeded
    assert result.answer == "42"
    assert len(result.steps) == 1
    assert result.steps[0].action == "calculator"
    assert result.steps[0].observation == "42"
    # the second prompt must have carried the first step's observation forward
    assert "Observation: 42" in calls[1]


def test_agent_can_take_several_tool_steps_before_finishing():
    script = iter(
        [
            "Thought: first part.\nAction: calculator\nAction Input: 2 + 2",
            "Thought: second part.\nAction: calculator\nAction Input: 4 * 10",
            "Thought: done.\nAction: Finish\nAction Input: 40",
        ]
    )

    def llm_call(prompt: str) -> str:
        return next(script)

    agent = Agent(llm_call, _calculator_registry())
    result = agent.run("What is (2+2) times 10?")

    assert result.succeeded
    assert result.answer == "40"
    assert [s.action_input for s in result.steps] == ["2 + 2", "4 * 10"]


def test_agent_feeds_an_unknown_tool_name_back_as_an_observation_instead_of_crashing():
    script = iter(
        [
            "Thought: let me search.\nAction: web_search\nAction Input: anything",
            "Thought: no such tool, I'll just answer.\nAction: Finish\nAction Input: gave up",
        ]
    )

    def llm_call(prompt: str) -> str:
        return next(script)

    agent = Agent(llm_call, _calculator_registry())
    result = agent.run("some question")

    assert result.succeeded
    assert "no such tool" in result.steps[0].observation


def test_agent_stops_at_max_steps_without_crashing_on_a_model_that_never_finishes():
    def llm_call(prompt: str) -> str:
        return "Thought: still working.\nAction: calculator\nAction Input: 1 + 1"

    agent = Agent(llm_call, _calculator_registry(), max_steps=3)
    result = agent.run("never-ending question")

    assert result.stopped_reason == "max_steps"
    assert not result.succeeded
    assert len(result.steps) == 3


def test_agent_reports_a_parse_error_instead_of_raising_on_a_malformed_reply():
    def llm_call(prompt: str) -> str:
        return "I forgot the format entirely."

    agent = Agent(llm_call, _calculator_registry())
    result = agent.run("some question")

    assert result.stopped_reason == "parse_error"
    assert not result.succeeded


def test_agent_recovers_from_a_tool_exception_via_the_observation():
    def always_raises(_: str) -> str:
        raise RuntimeError("boom")

    registry = ToolRegistry([Tool("broken", "always fails", always_raises)])
    script = iter(
        [
            "Thought: try it.\nAction: broken\nAction Input: x",
            "Thought: that failed, I'll finish anyway.\nAction: Finish\nAction Input: gave up",
        ]
    )

    def llm_call(prompt: str) -> str:
        return next(script)

    agent = Agent(llm_call, registry)
    result = agent.run("some question")

    assert result.succeeded
    assert "boom" in result.steps[0].observation


def test_agent_result_succeeded_property_matches_stopped_reason():
    assert AgentResult("x", [], "finished").succeeded
    assert not AgentResult("", [], "max_steps").succeeded
    assert not AgentResult("", [], "parse_error").succeeded
