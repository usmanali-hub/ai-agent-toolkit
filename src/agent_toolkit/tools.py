"""A minimal tool abstraction: a name, a one-line description (shown to the model so it knows the
tool exists and roughly what it's for), and a function from a string input to a string observation.

This is deliberately thin - just enough for the agent loop to call something by name and get text
back. A richer interface (structured JSON-schema-validated arguments instead of a single free-text
string, more tools) is a separate, later piece of work; keeping this one small means the agent loop
doesn't have to care how elaborate a given tool's input parsing is.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: Callable[[str], str]


class ToolRegistry:
    """A lookup from tool name to `Tool`, built once and treated as read-only afterwards."""

    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}
        if len(self._tools) != len(tools):
            names = [t.name for t in tools]
            duplicates = {n for n in names if names.count(n) > 1}
            raise ValueError(f"tool names must be unique, got duplicates: {sorted(duplicates)}")

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __getitem__(self, name: str) -> Tool:
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> str:
        """One line per tool, in the format spliced into the ReAct prompt's tool list."""
        return "\n".join(f"- {t.name}: {t.description}" for t in self._tools.values())
