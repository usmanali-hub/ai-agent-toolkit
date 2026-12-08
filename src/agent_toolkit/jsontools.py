"""The fuller tool interface: structured, JSON-schema-validated arguments instead of
`tools.py`'s single free-text string. This is the richer interface that module's docstring
deliberately deferred ("a richer interface ... is a separate, later piece of work").

A `JsonTool` is a name, a description, a JSON Schema describing its arguments (the same shape
used by Anthropic's and OpenAI's tool-calling APIs), and a function from a parsed arguments dict
to a text observation. `JsonToolRegistry` validates arguments against the schema *before* calling
the tool, so a tool's own body never has to re-check that a required argument is present or the
right type - by the time `run` is called, the arguments are known to match the schema.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agent_toolkit.schema import SchemaValidationError, validate


@dataclass(frozen=True)
class JsonTool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any]], str]


class ToolCallError(ValueError):
    """The model's tool call couldn't be run: its Action Input wasn't valid JSON, named an
    unknown tool, or its arguments failed schema validation. Each of these is a plain-text
    Observation fed back to the model (see `call_tool`), not a crash - the same philosophy as
    `agent.py`'s `_act`, extended to argument validation."""


class JsonToolRegistry:
    """A lookup from tool name to `JsonTool`, built once and treated as read-only afterwards."""

    def __init__(self, tools: list[JsonTool]) -> None:
        self._tools = {t.name: t for t in tools}
        if len(self._tools) != len(tools):
            names = [t.name for t in tools]
            duplicates = {n for n in names if names.count(n) > 1}
            raise ValueError(f"tool names must be unique, got duplicates: {sorted(duplicates)}")

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __getitem__(self, name: str) -> JsonTool:
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> str:
        """One line per tool: name, description, and its JSON Schema - enough for a model to see
        both what a tool does and the exact shape of Action Input it expects (JSON, not free text)."""
        lines = []
        for tool in self._tools.values():
            lines.append(f"- {tool.name}: {tool.description}\n  parameters (JSON): {json.dumps(tool.parameters)}")
        return "\n".join(lines)


def call_tool(registry: JsonToolRegistry, name: str, raw_arguments: str) -> str:
    """Parse `raw_arguments` as a JSON object, validate it against `name`'s schema, and run the
    tool - or raise `ToolCallError` with a message suitable for feeding straight back to the model
    as an Observation. Never raises anything else: a tool that itself raises is left to the
    caller, matching `agent.py`'s existing convention of catching tool exceptions at the call site."""
    if name not in registry:
        raise ToolCallError(f"no such tool '{name}'. Available tools: {', '.join(registry.names())}")

    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        raise ToolCallError(f"Action Input must be a JSON object, got invalid JSON: {exc}") from exc
    if not isinstance(arguments, dict):
        raise ToolCallError(f"Action Input must be a JSON object, got {type(arguments).__name__}")

    tool = registry[name]
    try:
        validate(tool.parameters, arguments)
    except SchemaValidationError as exc:
        raise ToolCallError(f"invalid arguments for '{name}': {'; '.join(exc.errors)}") from exc

    return tool.run(arguments)
