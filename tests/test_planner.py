import pytest

from agent_toolkit.jsontools import JsonToolRegistry
from agent_toolkit.planner import (
    Plan,
    PlanningAgent,
    PlanParseError,
    build_planning_prompt,
    parse_plan,
)


def test_parse_plan_extracts_numbered_steps_with_dot_style():
    plan = parse_plan("1. First step\n2. Second step\n3. Third step")
    assert plan == Plan(["First step", "Second step", "Third step"])


def test_parse_plan_extracts_numbered_steps_with_paren_style():
    plan = parse_plan("1) do this\n2) then that")
    assert plan == Plan(["do this", "then that"])


def test_parse_plan_ignores_non_numbered_surrounding_text():
    plan = parse_plan("Here is my plan:\n1. do a thing\n2. do another thing\nHope that helps!")
    assert plan == Plan(["do a thing", "do another thing"])


def test_parse_plan_raises_when_no_numbered_steps_found():
    with pytest.raises(PlanParseError):
        parse_plan("I don't think this task needs a plan.")


def test_build_planning_prompt_includes_task_and_tools():
    prompt = build_planning_prompt("find the answer", "- calculator: does math")
    assert "find the answer" in prompt
    assert "- calculator: does math" in prompt


def _calculator_registry() -> JsonToolRegistry:
    from agent_toolkit.calculator import make_calculator_tool

    return JsonToolRegistry([make_calculator_tool()])


def test_planning_agent_executes_a_multi_step_plan_in_order():
    def planner_llm_call(prompt: str) -> str:
        return "1. Compute 2 + 2\n2. Compute 3 times the previous result"

    executor_script = iter(
        [
            'Thought: add.\nAction: calculator\nAction Input: {"expression": "2 + 2"}',
            "Thought: done.\nAction: Finish\nAction Input: 4",
            'Thought: multiply.\nAction: calculator\nAction Input: {"expression": "3 * 4"}',
            "Thought: done.\nAction: Finish\nAction Input: 12",
        ]
    )

    def executor_llm_call(prompt: str) -> str:
        return next(executor_script)

    agent = PlanningAgent(planner_llm_call, executor_llm_call, _calculator_registry())
    result = agent.run("Compute 2+2, then multiply by 3")

    assert result.succeeded
    assert result.answer == "12"
    assert len(result.plan.steps) == 2
    assert len(result.step_results) == 2


def test_planning_agent_passes_prior_step_results_forward_as_context():
    prompts_seen = []

    def planner_llm_call(prompt: str) -> str:
        return "1. First sub-task\n2. Second sub-task"

    executor_script = iter(
        [
            "Thought: done.\nAction: Finish\nAction Input: result-one",
            "Thought: done.\nAction: Finish\nAction Input: result-two",
        ]
    )

    def executor_llm_call(prompt: str) -> str:
        prompts_seen.append(prompt)
        return next(executor_script)

    agent = PlanningAgent(planner_llm_call, executor_llm_call, _calculator_registry())
    agent.run("some task")

    assert "result-one" not in prompts_seen[0]
    assert "result-one" in prompts_seen[1]
    assert "Second sub-task" in prompts_seen[1]


def test_planning_agent_stops_early_if_a_subtask_fails():
    def planner_llm_call(prompt: str) -> str:
        return "1. A step that never finishes\n2. A step that would otherwise run"

    def executor_llm_call(prompt: str) -> str:
        return "Thought: still working.\nAction: calculator\nAction Input: {\"expression\": \"1\"}"

    agent = PlanningAgent(planner_llm_call, executor_llm_call, _calculator_registry(), max_steps_per_subtask=2)
    result = agent.run("a task whose first sub-task never completes")

    assert not result.succeeded
    assert len(result.step_results) == 1  # never reached the second sub-task
    assert result.answer == ""


def test_planning_agent_raises_when_planner_reply_has_no_plan():
    def planner_llm_call(prompt: str) -> str:
        return "I refuse to make a plan."

    def executor_llm_call(prompt: str) -> str:
        raise AssertionError("executor should never be called if planning fails")

    agent = PlanningAgent(planner_llm_call, executor_llm_call, _calculator_registry())
    with pytest.raises(PlanParseError):
        agent.run("some task")
