import pytest

from agent_toolkit.jsontools import JsonTool, JsonToolRegistry, ToolCallError, call_tool

ECHO_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}


def _registry():
    return JsonToolRegistry([JsonTool("echo", "echoes text back", ECHO_SCHEMA, lambda args: args["text"])])


def test_call_tool_runs_the_tool_with_parsed_arguments():
    assert call_tool(_registry(), "echo", '{"text": "hi"}') == "hi"


def test_call_tool_rejects_unknown_tool_name():
    with pytest.raises(ToolCallError, match="no such tool 'nope'"):
        call_tool(_registry(), "nope", "{}")


def test_call_tool_rejects_invalid_json():
    with pytest.raises(ToolCallError, match="invalid JSON"):
        call_tool(_registry(), "echo", "{not json}")


def test_call_tool_rejects_a_json_value_that_isnt_an_object():
    with pytest.raises(ToolCallError, match="got list"):
        call_tool(_registry(), "echo", "[1, 2, 3]")


def test_call_tool_rejects_arguments_failing_schema_validation():
    with pytest.raises(ToolCallError, match="invalid arguments for 'echo'"):
        call_tool(_registry(), "echo", "{}")


def test_registry_rejects_duplicate_tool_names():
    tool = JsonTool("dup", "d", ECHO_SCHEMA, lambda args: "")
    with pytest.raises(ValueError, match="duplicate"):
        JsonToolRegistry([tool, tool])


def test_registry_describe_includes_name_description_and_schema():
    description = _registry().describe()
    assert "echo" in description
    assert "echoes text back" in description
    assert '"text"' in description


def test_registry_contains_and_names():
    registry = _registry()
    assert "echo" in registry
    assert "missing" not in registry
    assert registry.names() == ["echo"]
