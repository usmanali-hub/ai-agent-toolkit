"""Plan-and-execute: a different agent pattern from `agent.py`'s ReAct loop, where reasoning and
acting are interleaved one step at a time. Here, the agent first writes out a complete multi-step
plan *before* doing any work, then executes each plan step in turn - handing each one off to a
regular ReAct `Agent` as its own sub-task, with the results of earlier steps available as context to
later ones.

The two patterns complement each other rather than compete: ReAct is good when the next action
genuinely depends on what the previous one observed (you can't know the right tool call until you
see the last result). Plan-and-execute is good when the overall shape of the work is knowable up
front (e.g. "look X up, then compute Y from it, then combine them into an answer") - committing to
a plan first makes the work's structure visible and auditable (the plan itself is data you can log,
inspect, or show the user before any tool runs), at the cost of being less able to react mid-task if
an early step's result changes what the rest of the plan should be.

`PlanningAgent` is deliberately built *on top of* `Agent`, not as a separate implementation: each
plan step becomes one `Agent.run(step_text)` call. This keeps `agent.py`'s loop as the single place
that actually calls tools and handles malformed output, with this module responsible only for the
planning layer above it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from .agent import Agent, AgentResult
from .jsontools import JsonToolRegistry
from .tools import ToolRegistry

PLANNING_INSTRUCTIONS = """You are planning how to accomplish a task by breaking it into a short
sequence of concrete sub-tasks. Each sub-task will later be carried out on its own by an agent that
has access to the tools listed below, so phrase each one as something that agent could act on
directly - not as a restatement of the whole task.

Available tools:
{tools_description}

Task: {task}

Respond with a numbered list of sub-tasks, one per line, like:
1. <first sub-task>
2. <second sub-task>
...
Keep the plan to the minimum number of steps that actually accomplish the task - do not pad it with
unnecessary sub-tasks."""


class PlanParseError(ValueError):
    """The planner's reply didn't contain at least one numbered plan step."""


_PLAN_LINE = re.compile(r"^\s*\d+[.)]\s*(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Plan:
    steps: list[str]


def build_planning_prompt(task: str, tools_description: str) -> str:
    return PLANNING_INSTRUCTIONS.format(tools_description=tools_description, task=task)


def parse_plan(reply: str) -> Plan:
    """Parse a numbered list ("1. ...", "2. ...", or "1) ...") out of a planner reply. Raises
    `PlanParseError` if no numbered line is found, rather than silently treating the whole reply
    as a single one-step plan - a plan with zero recognizable steps means the planner's output
    format broke, which should surface as an error, not execute something unintended."""
    steps = [line.strip() for line in _PLAN_LINE.findall(reply) if line.strip()]
    if not steps:
        raise PlanParseError(f"no numbered plan steps found in reply: {reply!r}")
    return Plan(steps)


@dataclass(frozen=True)
class PlanAndExecuteResult:
    plan: Plan
    step_results: list[AgentResult]
    answer: str
    succeeded: bool


class PlanningAgent:
    """Plans a task into sub-tasks, then executes each sub-task with its own `Agent.run()` call,
    passing prior sub-tasks' answers forward as context so later steps can build on earlier
    results. The final answer is the last sub-task's answer, on the (deliberately simple) premise
    that a well-formed plan's last step produces the overall result - a more sophisticated version
    might instead have a separate "synthesize" step, but that's additional complexity this toolkit
    doesn't need yet."""

    def __init__(
        self,
        planner_llm_call: Callable[[str], str],
        executor_llm_call: Callable[[str], str],
        tools: ToolRegistry | JsonToolRegistry,
        max_steps_per_subtask: int = 6,
    ) -> None:
        self.planner_llm_call = planner_llm_call
        self.executor_llm_call = executor_llm_call
        self.tools = tools
        self.max_steps_per_subtask = max_steps_per_subtask

    def run(self, task: str) -> PlanAndExecuteResult:
        prompt = build_planning_prompt(task, self.tools.describe())
        plan = parse_plan(self.planner_llm_call(prompt))

        step_results: list[AgentResult] = []
        prior_context = ""
        for step_text in plan.steps:
            sub_task = f"{prior_context}\n\nCurrent sub-task: {step_text}" if prior_context else step_text
            executor = Agent(self.executor_llm_call, self.tools, max_steps=self.max_steps_per_subtask)
            result = executor.run(sub_task)
            step_results.append(result)
            if not result.succeeded:
                return PlanAndExecuteResult(plan, step_results, "", succeeded=False)
            prior_context += f"\nSub-task '{step_text}' was answered: {result.answer}"

        final_answer = step_results[-1].answer if step_results else ""
        return PlanAndExecuteResult(plan, step_results, final_answer, succeeded=True)
