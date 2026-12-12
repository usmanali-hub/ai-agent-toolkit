from agent_toolkit.calculator import calculate, make_calculator_tool
from agent_toolkit.jsontools import JsonToolRegistry, call_tool


def test_calculate_basic_arithmetic():
    assert calculate("2 + 2") == "4"
    assert calculate("10 - 3") == "7"
    assert calculate("6 * 7") == "42"


def test_calculate_division_returns_a_float():
    assert calculate("7 / 2") == "3.5"


def test_calculate_respects_operator_precedence_and_parentheses():
    assert calculate("2 + 3 * 4") == "14"
    assert calculate("(2 + 3) * 4") == "20"


def test_calculate_supports_exponentiation_and_unary_minus():
    assert calculate("2 ** 10") == "1024"
    assert calculate("-5 + 3") == "-2"


def test_calculate_rejects_division_by_zero_without_raising():
    result = calculate("1 / 0")
    assert result.startswith("Error:")


def test_calculate_rejects_non_arithmetic_syntax_without_raising():
    result = calculate("not valid python at all (((")
    assert result.startswith("Error:")


def test_calculate_cannot_be_used_to_run_arbitrary_code():
    # The point of walking the AST instead of calling eval(): a function call, attribute access, or
    # name lookup in the input must be rejected, not executed.
    for malicious in ["__import__('os').system('echo pwned')", "open('/etc/passwd').read()", "[].__class__"]:
        result = calculate(malicious)
        assert result.startswith("Error:")


def test_calculator_json_tool_integrates_with_call_tool():
    registry = JsonToolRegistry([make_calculator_tool()])
    assert call_tool(registry, "calculator", '{"expression": "6 * 7"}') == "42"


def test_calculator_json_tool_rejects_missing_expression_argument():
    import pytest

    from agent_toolkit.jsontools import ToolCallError

    registry = JsonToolRegistry([make_calculator_tool()])
    with pytest.raises(ToolCallError, match="missing required argument"):
        call_tool(registry, "calculator", "{}")


def test_calculate_rejects_an_expression_over_the_length_limit():
    result = calculate("1+" * 150 + "1")
    assert result.startswith("Error:")
    assert "safety limit" in result


def test_calculate_rejects_an_exponent_too_large_to_compute_safely():
    # Without a limit this would try to compute a number with ~370 million digits.
    result = calculate("9 ** 9 ** 9")
    assert result.startswith("Error:")
    assert "exceeds the safety limit" in result


def test_calculate_allows_an_exponent_within_the_safety_limit():
    assert calculate("2 ** 100") == str(2**100)


def test_calculate_rejects_a_pathologically_deeply_nested_expression():
    expression = "(" * 1000 + "1" + ")" * 1000
    result = calculate(expression)
    assert result.startswith("Error:")


def test_calculator_json_tool_rejects_an_expression_over_the_length_limit_via_schema():
    import pytest

    from agent_toolkit.jsontools import ToolCallError

    registry = JsonToolRegistry([make_calculator_tool()])
    with pytest.raises(ToolCallError, match="maxLength"):
        call_tool(registry, "calculator", '{"expression": "' + "1+" * 150 + '1"}')

