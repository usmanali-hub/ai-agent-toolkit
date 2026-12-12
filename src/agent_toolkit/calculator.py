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

Safety limits, beyond keeping the operator set small: a model can hand this tool an expression
that's syntactically valid arithmetic and still be a denial-of-service against the process running
it - `9**9**9` is a handful of characters and a number with millions of digits, which can take
a very long time (and a lot of memory) for Python's arbitrary-precision integers to even compute,
let alone format as a string. Three limits close this off, each checked *before* the expensive part
runs rather than after:

- `MAX_EXPRESSION_LENGTH` rejects an absurdly long expression (e.g. thousands of chained
  operations) outright.
- `MAX_AST_DEPTH` rejects a pathologically deeply nested expression (`((((...))))`) before
  recursing into it - deep enough nesting would otherwise risk Python's own recursion limit.
- `MAX_EXPONENT_MAGNITUDE` is checked on an `ast.Pow` node's two operands *before* `**` is ever
  evaluated, so `9**9**9` is rejected for its outer exponent being far too large, rather than
  being computed and then rejected for being too large a result.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from agent_toolkit.jsontools import JsonTool

CALCULATOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"expression": {"type": "string", "minLength": 1, "maxLength": 200}},
    "required": ["expression"],
    "additionalProperties": False,
}

MAX_EXPRESSION_LENGTH = 200
MAX_AST_DEPTH = 50
MAX_EXPONENT_MAGNITUDE = 1_000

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
    """The input wasn't a valid arithmetic expression, used something other than +, -, *, /, **,
    or tripped one of this module's safety limits (too long, too deeply nested, or an exponent too
    large to compute safely)."""


def _eval_node(node: ast.AST, depth: int = 0) -> float:
    if depth > MAX_AST_DEPTH:
        raise CalculatorError(f"expression is nested more than {MAX_AST_DEPTH} levels deep")
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        op = _OPS[type(node.op)]
        left = _eval_node(node.left, depth + 1)
        right = _eval_node(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT_MAGNITUDE:
            raise CalculatorError(
                f"exponent {right} exceeds the safety limit of {MAX_EXPONENT_MAGNITUDE} "
                "(computing it could take an unreasonable amount of time or memory)"
            )
        return float(op(left, right))  # type: ignore[operator]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        op = _OPS[type(node.op)]
        return float(op(_eval_node(node.operand, depth + 1)))  # type: ignore[operator]
    raise CalculatorError(f"unsupported expression: {ast.dump(node)}")


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression (+, -, *, /, **, parentheses, unary -/+) and return the
    result as a string, or an error message - never raises, since this is called as a `Tool.run` and
    the agent loop expects every tool to hand back text, including on failure."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        return f"Error: expression is {len(expression)} characters, exceeding the safety limit of {MAX_EXPRESSION_LENGTH}"
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
    except (SyntaxError, CalculatorError, ZeroDivisionError, TypeError, OverflowError, RecursionError) as exc:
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
