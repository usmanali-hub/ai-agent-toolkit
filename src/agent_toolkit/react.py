"""The ReAct prompt format, built from scratch (no framework): a template that asks a model to
interleave reasoning and tool calls as Thought / Action / Action Input, and a parser that reads one
such step back out of a reply.

The idea, from the original "ReAct: Synergizing Reasoning and Acting in Language Models" paper, is
that making the model write down *why* it's about to act (the Thought), not just the action itself,
measurably improves tool-use decisions over acting directly - and the structured format is what
makes the Thought/Action/Action Input separable afterwards by code rather than by another model call.

Simplification made here, stated plainly: `Agent.run` (in `agent.py`) treats one call to its
`llm_call` as returning one *complete* Thought/Action/Action Input block, rather than a raw text
completion that the agent then has to stop at the right point (some real deployments keep the
underlying call in raw-completion mode and halt generation at "Observation:" so the model can't
hallucinate its own tool output). Doing it this way sidesteps provider-specific completion-stopping
conventions entirely - any callable that returns text fits `llm_call`'s type, whether it wraps a
raw-completion API, a chat API, or - as in this project's tests and demo, since no real provider is
reachable here - a scripted stand-in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

INSTRUCTIONS = """Answer the question using the tools available. At each step, respond with exactly:

Thought: <your reasoning about what to do next>
Action: <one tool name from the list below, or "Finish">
Action Input: <the input to the tool, or the final answer if Action is Finish>

Only one Thought/Action/Action Input block per reply - stop right after Action Input and wait for
an Observation before continuing.

Tools:
{tools}"""


def build_react_prompt(task: str, tools_description: str, scratchpad: str) -> str:
    """The full prompt for one step: instructions + tool list, the question, every prior
    Thought/Action/Action Input/Observation so far (the "scratchpad"), and a trailing cue."""
    parts = [INSTRUCTIONS.format(tools=tools_description), f"Question: {task}"]
    if scratchpad:
        parts.append(scratchpad.rstrip("\n"))
    parts.append("Thought:")
    return "\n\n".join(parts)


@dataclass(frozen=True)
class ReActStep:
    thought: str
    action: str
    action_input: str

    @property
    def is_finish(self) -> bool:
        return self.action.strip().lower() == "finish"


class ReActParseError(ValueError):
    """A reply didn't contain a well-formed Thought/Action/Action Input block."""


# Each field runs up to the next field's label, or to the end of the text for the last field -
# re.S so a field's content (a Thought explaining multi-step reasoning, say) can itself span lines.
_THOUGHT = re.compile(r"Thought:\s*(.*?)\s*(?=Action:)", re.DOTALL)
_ACTION = re.compile(r"Action:\s*(.*?)\s*(?=Action Input:)", re.DOTALL)
_ACTION_INPUT = re.compile(r"Action Input:\s*(.*?)\s*\Z", re.DOTALL)


def parse_react_step(reply: str) -> ReActStep:
    """Extract one `ReActStep` from a model's reply.

    Raises `ReActParseError` if any of the three labelled fields is missing - a model (or, in
    tests, a hand-written stand-in) that doesn't follow the format is a real failure mode this
    project measured for other components too (see rag-knowledge-assistant's FAILURE_MODES.md), not
    something to silently paper over with a best-effort guess at what it "probably" meant.
    """
    thought_m = _THOUGHT.search(reply)
    action_m = _ACTION.search(reply)
    input_m = _ACTION_INPUT.search(reply)
    if not (thought_m and action_m and input_m):
        raise ReActParseError(f"could not find a complete Thought/Action/Action Input block in: {reply!r}")
    return ReActStep(thought_m.group(1).strip(), action_m.group(1).strip(), input_m.group(1).strip())


def format_observation(step: ReActStep, observation: str) -> str:
    """One step's worth of scratchpad text: the step that was taken plus what it observed, in the
    exact shape the next call's prompt expects to find it in."""
    return f"Thought: {step.thought}\nAction: {step.action}\nAction Input: {step.action_input}\nObservation: {observation}\n"
