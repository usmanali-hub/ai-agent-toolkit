"""Memory across separate `Agent.run()` calls - short-term (verbatim recent exchanges) and
summary (a condensed record of everything older) - so a multi-turn conversation with the agent
isn't limited to what fits in one run's scratchpad.

Without this, each `Agent.run(task)` call starts from a blank scratchpad: it has no idea what was
asked or answered in a previous call. `AgentMemory` fixes that by recording every `(task, answer)`
exchange and handing back a short block of prior context to prepend to the next task.

Two tiers, like the short-term/long-term split a real conversational agent needs:

- **Short-term**: the most recent `max_recent` exchanges are kept and recalled *verbatim* - exact
  wording matters most for what was just discussed.
- **Summary**: once an exchange ages out of the short-term window, it isn't discarded - it's
  folded into a running summary instead, so the agent doesn't lose all memory of an early exchange
  just because the conversation moved on. The summary is a plain extractive heuristic (the first
  sentence of each answer, concatenated), not a real LLM-generated summary - this project has no
  reachable model to call for that, so, consistent with every other lexical stand-in in this repo
  (`web_search`'s corpus search, the scripted `llm_call`s), it's labeled honestly as a heuristic
  rather than presented as something it isn't. A real deployment would replace `_summarize` with an
  actual summarization call; nothing else about `AgentMemory` would need to change.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from agent_toolkit.jsontools import JsonTool

DEFAULT_MAX_RECENT = 3

MEMORY_SUMMARY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}, "required": []}


@dataclass(frozen=True)
class Exchange:
    task: str
    answer: str


def _first_sentence(text: str) -> str:
    """The text up to (and including) its first '.', '!', or '?', or the whole text if it has
    none - a cheap stand-in for "the gist of this answer"."""
    match = re.search(r"[.!?]", text)
    return text[: match.end()].strip() if match else text.strip()


@dataclass
class AgentMemory:
    """Call `record(task, answer)` after every `Agent.run()`, and `context()` before building the
    next task's prompt to get a short block of prior conversation to prepend to it."""

    max_recent: int = DEFAULT_MAX_RECENT
    _recent: deque[Exchange] = field(init=False)
    _summary_lines: list[str] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._recent = deque(maxlen=self.max_recent)

    def record(self, task: str, answer: str) -> None:
        """Record a completed exchange. If the short-term window is already full, the exchange
        that falls out of it is folded into the running summary rather than simply dropped.
        With `max_recent=0`, every exchange goes straight to the summary - there's no window for
        a plain `deque(maxlen=0)` to hold it in."""
        if self.max_recent == 0:
            self._summary_lines.append(f"{task} -> {_first_sentence(answer)}")
            return
        if len(self._recent) == self.max_recent:
            aged_out = self._recent[0]
            self._summary_lines.append(f"{aged_out.task} -> {_first_sentence(aged_out.answer)}")
        self._recent.append(Exchange(task, answer))

    def summary(self) -> str:
        """The running heuristic summary of every exchange that has aged out of short-term memory,
        one line per exchange, oldest first. Empty until an exchange has actually aged out."""
        return "\n".join(self._summary_lines)

    def recent(self) -> list[Exchange]:
        """The short-term window's exchanges, oldest first."""
        return list(self._recent)

    def context(self) -> str:
        """A block of prior-conversation context to prepend to the next task, or an empty string
        if nothing has been recorded yet. Summary first (older, condensed), then recent exchanges
        verbatim (newer, exact) - the same oldest-to-newest ordering a real conversation reads in."""
        parts: list[str] = []
        if self._summary_lines:
            parts.append("Summary of earlier conversation:\n" + self.summary())
        if self._recent:
            recent_block = "\n".join(f"Q: {e.task}\nA: {e.answer}" for e in self._recent)
            parts.append("Recent conversation:\n" + recent_block)
        return "\n\n".join(parts)


def make_memory_summarizer_tool(memory: AgentMemory) -> JsonTool:
    """Expose `memory`'s running summary as a tool the agent can call *on itself*, mid-loop, rather
    than only ever having context silently prepended to its task. Useful when a task explicitly
    asks the agent to report on or reflect on the earlier conversation (e.g. "summarize what we've
    discussed so far") - see `scripts/memory_demo.py` for a task like that answered without this
    tool, from context alone; this tool is for when the agent needs to *fetch* the summary as a
    step, not just have it silently available. Takes no arguments."""
    return JsonTool(
        name="summarize_memory",
        description="Return a summary of the conversation so far (older exchanges only - see "
        "memory.py). Takes no arguments.",
        parameters=MEMORY_SUMMARY_SCHEMA,
        run=lambda args: memory.summary() or "No summary yet - nothing has aged out of short-term memory.",
    )
