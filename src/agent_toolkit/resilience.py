"""Error handling and tool retries, plus a timeout guard - a layer wrapped *around* a `JsonTool`,
the same way `planner.py` layers on top of `Agent` rather than reimplementing it. Nothing here
changes `agent.py` or `jsontools.py`: a resilient tool is still just a `JsonTool`, so it drops into
an existing `JsonToolRegistry` unchanged.

Two independent problems, two independent wrappers:

- A tool call can raise a *transient* error (think: a flaky network call, a lock contention
  error) that would likely succeed on a second try. `with_retries` retries those specific
  exceptions a bounded number of times, with exponential backoff, and gives up with a clear
  message rather than retrying forever.
- A tool call can also simply hang, or run far longer than is reasonable for one ReAct step. The
  existing `Agent.max_steps` bounds the number of *steps*, but nothing previously bounded how long
  a single step's tool call could take. `with_timeout` runs the tool's `run` function in a worker
  thread and gives up (while the thread keeps running in the background, since Python can't force-kill
  a thread) after `timeout_seconds`, turning a hang into a prompt, honest Observation instead of an
  indefinite stall.

Both wrappers turn their failure mode into a returned string, not a raised exception - matching
`agent.py`'s existing philosophy that a tool's failure is an expected, recoverable Observation for
the model to see and react to, never a crash of the agent loop itself.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from typing import Any

from .jsontools import JsonTool

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BASE_DELAY_SECONDS = 0.1
DEFAULT_MAX_DELAY_SECONDS = 2.0
DEFAULT_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class RetryPolicy:
    """How to retry a failing call. `retryable_exceptions` lists the exception types worth
    retrying - anything else is treated as permanent and raised straight through on the first
    attempt. Delay between attempts doubles each time (`base_delay * 2 ** attempt_index`), capped
    at `max_delay`, so a flaky dependency gets a few quick chances without the caller ever sleeping
    for an unbounded or surprising amount of time."""

    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    base_delay_seconds: float = DEFAULT_BASE_DELAY_SECONDS
    max_delay_seconds: float = DEFAULT_MAX_DELAY_SECONDS
    retryable_exceptions: Sequence[type[BaseException]] = field(default_factory=lambda: (Exception,))

    def delay_for_attempt(self, attempt_index: int) -> float:
        """`attempt_index` is 0 for the delay before the *second* attempt, 1 before the third, etc."""
        return float(min(self.base_delay_seconds * (2**attempt_index), self.max_delay_seconds))


def call_with_retries(
    func: Callable[[], str],
    policy: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Call `func` (a zero-argument callable - callers partially apply it with the real arguments
    already bound), retrying up to `policy.max_attempts` times on any exception matching
    `policy.retryable_exceptions`. `sleep` is injectable so tests don't have to actually wait
    through real backoff delays. Raises the last exception if every attempt fails; a non-retryable
    exception is raised immediately without consuming a retry."""
    last_exc: BaseException | None = None
    for attempt_index in range(policy.max_attempts):
        try:
            return func()
        except tuple(policy.retryable_exceptions) as exc:
            last_exc = exc
            if attempt_index < policy.max_attempts - 1:
                sleep(policy.delay_for_attempt(attempt_index))
    assert last_exc is not None  # max_attempts >= 1 guarantees at least one failing attempt reaches here
    raise last_exc


class ToolTimeoutError(TimeoutError):
    """A tool's `run` call didn't finish within its time budget."""


def call_with_timeout(func: Callable[[], str], timeout_seconds: float) -> str:
    """Run `func` in a worker thread and wait up to `timeout_seconds` for it to finish. Raises
    `ToolTimeoutError` if it doesn't. Note this can't actually stop the underlying call - CPython
    has no safe way to force-kill a running thread - so a timed-out call keeps running in the
    background; this bounds how long the *caller* waits, not the work itself. That's still the
    right trade-off for an agent loop: a hung tool call shouldn't be allowed to hang the whole
    agent, even if the orphaned thread eventually finishes or errors on its own."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func)
        try:
            return future.result(timeout=timeout_seconds)
        except FutureTimeoutError as exc:
            raise ToolTimeoutError(f"tool call exceeded {timeout_seconds}s timeout") from exc


def make_resilient_tool(
    tool: JsonTool,
    *,
    retry_policy: RetryPolicy = RetryPolicy(),
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> JsonTool:
    """Wrap `tool` so that its `run` call gets a timeout guard and retries, without changing its
    name, description, or parameters schema - so it's a drop-in replacement in any
    `JsonToolRegistry`. Both failure modes become plain-text Observations (`"Error: ..."` /
    `"Error: ... (gave up after N attempts)"`) rather than raised exceptions, matching
    `jsontools.call_tool`'s existing convention of turning tool failures into Observations the
    model can see and react to."""

    def resilient_run(arguments: dict[str, Any]) -> str:
        def attempt() -> str:
            return call_with_timeout(lambda: tool.run(arguments), timeout_seconds)

        try:
            return call_with_retries(attempt, retry_policy, sleep)
        except ToolTimeoutError as exc:
            return f"Error: {exc}"
        except Exception as exc:  # noqa: BLE001 - every remaining failure becomes an Observation, not a crash
            return f"Error: {exc} (gave up after {retry_policy.max_attempts} attempts)"

    return JsonTool(
        name=tool.name,
        description=tool.description,
        parameters=tool.parameters,
        run=resilient_run,
    )
