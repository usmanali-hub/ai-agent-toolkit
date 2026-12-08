import pytest

from agent_toolkit.tools import Tool, ToolRegistry


def test_registry_looks_up_a_tool_by_name():
    echo = Tool("echo", "repeats its input", lambda x: x)
    registry = ToolRegistry([echo])
    assert "echo" in registry
    assert registry["echo"] is echo


def test_registry_reports_unknown_tool_names():
    registry = ToolRegistry([Tool("echo", "repeats its input", lambda x: x)])
    assert "search" not in registry


def test_registry_names_lists_every_tool():
    registry = ToolRegistry(
        [Tool("a", "does a", lambda x: x), Tool("b", "does b", lambda x: x)]
    )
    assert registry.names() == ["a", "b"]


def test_registry_rejects_duplicate_tool_names():
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([Tool("a", "one", lambda x: x), Tool("a", "two", lambda x: x)])


def test_describe_lists_every_tool_with_its_description():
    registry = ToolRegistry(
        [Tool("calculator", "evaluates arithmetic", lambda x: x), Tool("echo", "repeats input", lambda x: x)]
    )
    description = registry.describe()
    assert "- calculator: evaluates arithmetic" in description
    assert "- echo: repeats input" in description


def test_tool_run_is_just_the_underlying_callable():
    doubling = Tool("double", "doubles a number", lambda x: str(int(x) * 2))
    assert doubling.run("21") == "42"
