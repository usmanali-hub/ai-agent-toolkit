"""The agent loop itself: plan (a Thought and a chosen Action), act (call the named tool), observe
(feed the tool's output back into the next prompt), repeat - until the model signals it's done
("Finish") or a step budget runs out. This is the part of ReAct that isn't the prompt format
(`react.py`): the control flow that actually drives a multi-step tool-using conversation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .jsontools import JsonToolRegistry, ToolCallError, call_tool
from .memory import AgentMemory
from .react import (
    ReActParseError,
    ReActStep,
    build_react_prompt,
    format_observation,
    parse_react_step,
)
from .tools import ToolRegistry

DEFAULT_MAX_STEPS = 6


@dataclass(frozen=True)
class Step:
    """One completed Thought/Action/Action Input/Observation round, kept for the transcript."""

    thought: str
    action: str
    action_input: str
    observation: str


@dataclass(frozen=True)
class AgentResult:
    answer: str
    steps: list[Step]
    stopped_reason: str  # "finished" | "max_steps" | "parse_error"

    @property
    def succeeded(self) -> bool:
        return self.stopped_reason == "finished"


class Agent:
    """Drives the plan/act/observe loop. `llm_call` is any `str -> str` callable - this project has
    no reachable LLM provider, so its tests and demo pass a scripted stand-in, but a real provider's
    completion (or chat) call fits the same signature without any change to this class.
    """

    def __init__(
        self,
        llm_call: Callable[[str], str],
        tools: ToolRegistry | JsonToolRegistry,
        max_steps: int = DEFAULT_MAX_STEPS,
        memory: AgentMemory | None = None,
    ) -> None:
        self.llm_call = llm_call
        self.tools = tools
        self.max_steps = max_steps
        self.memory = memory

    def run(self, task: str) -> AgentResult:
        """Run the loop for one task. If this `Agent` was built with `memory`, the prior
        conversation's context (see `AgentMemory.context`) is prepended to `task` before the first
        prompt is built, and this exchange is recorded into memory before returning - so a second
        `run()` call can refer back to what was asked and answered in an earlier one, without the
        scratchpad (which still resets every call) needing to carry it."""
        full_task = task
        if self.memory is not None:
            context = self.memory.context()
            if context:
                full_task = f"{context}\n\nCurrent task: {task}"

        scratchpad = ""
        steps: list[Step] = []
        for _ in range(self.max_steps):
            prompt = build_react_prompt(full_task, self.tools.describe(), scratchpad)
            reply = self.llm_call(prompt)
            try:
                parsed = parse_react_step(reply)
            except ReActParseError:
                return AgentResult("", steps, "parse_error")
            if parsed.is_finish:
                if self.memory is not None:
                    self.memory.record(task, parsed.action_input)
                return AgentResult(parsed.action_input, steps, "finished")
            observation = self._act(parsed)
            steps.append(Step(parsed.thought, parsed.action, parsed.action_input, observation))
            scratchpad += format_observation(parsed, observation)
        return AgentResult("", steps, "max_steps")

    def _act(self, step: ReActStep) -> str:
        """Run the named tool, turning "no such tool", invalid-JSON/invalid-arguments, and the
        tool's own exception all into a plain-text Observation rather than letting any of them
        crash the loop - a wrong or malformed action from the model is an expected failure mode
        here, not a bug in the agent itself, and feeding it back as an Observation gives the model
        a chance to recover on the next step.

        With a `JsonToolRegistry`, `action_input` is expected to be a JSON object matching the
        tool's schema (see `jsontools.call_tool`); with the plain `ToolRegistry`, it's passed
        straight through as free text, matching this class's original behaviour."""
        if isinstance(self.tools, JsonToolRegistry):
            try:
                return call_tool(self.tools, step.action, step.action_input)
            except ToolCallError as exc:
                return f"Error: {exc}"
        if step.action not in self.tools:
            return f"Error: no such tool '{step.action}'. Available tools: {', '.join(self.tools.names())}"
        try:
            return self.tools[step.action].run(step.action_input)
        except Exception as exc:  # noqa: BLE001 - a misbehaving tool must become an Observation, not a crash
            return f"Error: {exc}"
