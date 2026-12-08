import pytest

from agent_toolkit.react import (
    ReActParseError,
    build_react_prompt,
    format_observation,
    parse_react_step,
)


def test_build_react_prompt_includes_the_question_and_tool_list():
    prompt = build_react_prompt("What is 2+2?", "- calculator: does arithmetic", "")
    assert "Question: What is 2+2?" in prompt
    assert "- calculator: does arithmetic" in prompt
    assert prompt.rstrip().endswith("Thought:")


def test_build_react_prompt_includes_the_scratchpad_when_present():
    scratchpad = "Thought: I should add\nAction: calculator\nAction Input: 2+2\nObservation: 4\n"
    prompt = build_react_prompt("What is 2+2 plus 1?", "- calculator: does arithmetic", scratchpad)
    assert "Observation: 4" in prompt
    assert prompt.index("Observation: 4") < prompt.rindex("Thought:")


def test_build_react_prompt_omits_an_empty_scratchpad_block():
    prompt = build_react_prompt("q", "- t: desc", "")
    # No stray blank paragraph where the scratchpad would have gone.
    assert "\n\n\n" not in prompt


def test_parse_react_step_extracts_all_three_fields():
    reply = "I should use the calculator.\nAction: calculator\nAction Input: 2 + 2"
    step = parse_react_step(f"Thought: {reply}")
    assert step.thought == "I should use the calculator."
    assert step.action == "calculator"
    assert step.action_input == "2 + 2"


def test_parse_react_step_recognizes_finish():
    step = parse_react_step("Thought: I know the answer.\nAction: Finish\nAction Input: 42")
    assert step.is_finish is True
    assert step.action_input == "42"


def test_parse_react_step_is_not_finish_for_a_real_tool_call():
    step = parse_react_step("Thought: t\nAction: calculator\nAction Input: 1+1")
    assert step.is_finish is False


def test_parse_react_step_action_input_can_span_to_the_end_of_text():
    step = parse_react_step("Thought: t\nAction: Finish\nAction Input: line one\nline two")
    assert step.action_input == "line one\nline two"


def test_parse_react_step_raises_on_missing_action():
    with pytest.raises(ReActParseError):
        parse_react_step("Thought: I am thinking but forgot the format")


def test_parse_react_step_raises_on_missing_thought():
    with pytest.raises(ReActParseError):
        parse_react_step("Action: calculator\nAction Input: 1+1")


def test_parse_react_step_raises_on_empty_reply():
    with pytest.raises(ReActParseError):
        parse_react_step("")


def test_format_observation_round_trips_into_a_usable_scratchpad_line():
    step = parse_react_step("Thought: t\nAction: calculator\nAction Input: 1+1")
    formatted = format_observation(step, "2")
    assert formatted == "Thought: t\nAction: calculator\nAction Input: 1+1\nObservation: 2\n"
    # What format_observation produces is exactly what build_react_prompt expects as a scratchpad.
    reparsed_prompt = build_react_prompt("q", "- calculator: desc", formatted)
    assert "Observation: 2" in reparsed_prompt
