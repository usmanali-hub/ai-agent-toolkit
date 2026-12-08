"""A safe arithmetic evaluator, exposed two ways: `calculate` (a plain string-in/string-out
function, used by `tools.py`'s minimal `Tool` interface to exercise the original agent loop
end to end) and `make_calculator_tool` (the same evaluator wrapped as a `JsonTool` with a
JSON-schema-validated `{"expression": "..."}` argument, for the fuller tool interface in
`jsontools.py`).

Evaluates arithmetic with Python's `ast` module rather than `eval()`: `eval()` runs arbitrary Python
(attribute access, function calls, imports via `__import__`), which would hand a prompt-injected
"Action Input" a way to execute code - not a theoretical concern for a tool whose input comes
straight from a model's text output. Walking a parsed expression's AST and allowing only numbers and
the four arithmetic operators makes that whole class of attack impossible rather than filtered.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from agent_toolkit.jsontools import JsonTool

CALCULATOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"expression": {"type": "string"}},
    "required": ["expression"],
    "additionalProperties": False,
}

_OPS: dict[type, object] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


class CalculatorError(ValueError):
    """The input wasn't a valid arithmetic expression, or used something other than +, -, *, /, **."""


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        op = _OPS[type(node.op)]
        return float(op(_eval_node(node.left), _eval_node(node.right)))  # type: ignore[operator]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        op = _OPS[type(node.op)]
        return float(op(_eval_node(node.operand)))  # type: ignore[operator]
    raise CalculatorError(f"unsupported expression: {ast.dump(node)}")


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression (+, -, *, /, **, parentheses, unary -/+) and return the
    result as a string, or an error message - never raises, since this is called as a `Tool.run` and
    the agent loop expects every tool to hand back text, including on failure."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
    except (SyntaxError, CalculatorError, ZeroDivisionError, TypeError) as exc:
        return f"Error: could not evaluate '{expression}': {exc}"
    if result.is_integer():
        return str(int(result))
    return str(result)


def make_calculator_tool() -> JsonTool:
    return JsonTool(
        name="calculator",
        description="Evaluate an arithmetic expression (+, -, *, /, **, parentheses, unary -/+).",
        parameters=CALCULATOR_SCHEMA,
        run=lambda args: calculate(args["expression"]),
    )
