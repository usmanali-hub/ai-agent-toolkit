import time

import pytest

from agent_toolkit.calculator import make_calculator_tool
from agent_toolkit.jsontools import JsonToolRegistry, call_tool
from agent_toolkit.resilience import (
    RetryPolicy,
    ToolTimeoutError,
    call_with_retries,
    call_with_timeout,
    make_resilient_tool,
)


def test_call_with_retries_succeeds_first_try():
    assert call_with_retries(lambda: "ok", sleep=lambda _: None) == "ok"


def test_call_with_retries_succeeds_after_transient_failures():
    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise ConnectionError("transient")
        return "ok"

    result = call_with_retries(flaky, RetryPolicy(max_attempts=3), sleep=lambda _: None)
    assert result == "ok"
    assert attempts["count"] == 3


def test_call_with_retries_gives_up_after_max_attempts():
    attempts = {"count": 0}

    def always_fails() -> str:
        attempts["count"] += 1
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        call_with_retries(always_fails, RetryPolicy(max_attempts=3), sleep=lambda _: None)
    assert attempts["count"] == 3


def test_call_with_retries_records_backoff_delays():
    delays: list[float] = []

    def always_fails() -> str:
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        call_with_retries(always_fails, RetryPolicy(max_attempts=3, base_delay_seconds=0.1), sleep=delays.append)
    assert delays == [0.1, 0.2]


def test_call_with_retries_does_not_retry_non_matching_exceptions():
    attempts = {"count": 0}

    def fails_with_value_error() -> str:
        attempts["count"] += 1
        raise ValueError("permanent")

    policy = RetryPolicy(max_attempts=3, retryable_exceptions=(ConnectionError,))
    with pytest.raises(ValueError):
        call_with_retries(fails_with_value_error, policy, sleep=lambda _: None)
    assert attempts["count"] == 1


def test_call_with_timeout_returns_result_within_budget():
    assert call_with_timeout(lambda: "fast", timeout_seconds=1.0) == "fast"


def test_call_with_timeout_raises_on_slow_call():
    def slow() -> str:
        time.sleep(0.3)
        return "too late"

    with pytest.raises(ToolTimeoutError):
        call_with_timeout(slow, timeout_seconds=0.05)


def test_make_resilient_tool_preserves_name_description_and_parameters():
    base = make_calculator_tool()
    resilient = make_resilient_tool(base)
    assert resilient.name == base.name
    assert resilient.description == base.description
    assert resilient.parameters == base.parameters


def test_make_resilient_tool_runs_successful_calls_normally():
    resilient = make_resilient_tool(make_calculator_tool())
    assert resilient.run({"expression": "2 + 3"}) == "5"


def test_make_resilient_tool_retries_then_succeeds():
    attempts = {"count": 0}

    def flaky_run(_arguments: dict) -> str:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise ConnectionError("transient")
        return "recovered"

    base = make_calculator_tool()
    flaky_tool = base.__class__(
        name=base.name, description=base.description, parameters=base.parameters, run=flaky_run
    )
    resilient = make_resilient_tool(flaky_tool, retry_policy=RetryPolicy(max_attempts=3), sleep=lambda _: None)
    assert resilient.run({"expression": "1"}) == "recovered"
    assert attempts["count"] == 2


def test_make_resilient_tool_reports_timeout_as_observation_not_crash():
    def slow_run(_arguments: dict) -> str:
        time.sleep(0.3)
        return "too late"

    base = make_calculator_tool()
    slow_tool = base.__class__(name=base.name, description=base.description, parameters=base.parameters, run=slow_run)
    resilient = make_resilient_tool(
        slow_tool, timeout_seconds=0.05, retry_policy=RetryPolicy(max_attempts=1), sleep=lambda _: None
    )
    result = resilient.run({"expression": "1"})
    assert result.startswith("Error:")
    assert "timeout" in result


def test_make_resilient_tool_reports_exhausted_retries_as_observation():
    def always_fails(_arguments: dict) -> str:
        raise ConnectionError("down")

    base = make_calculator_tool()
    failing_tool = base.__class__(
        name=base.name, description=base.description, parameters=base.parameters, run=always_fails
    )
    resilient = make_resilient_tool(
        failing_tool, retry_policy=RetryPolicy(max_attempts=2), sleep=lambda _: None
    )
    result = resilient.run({"expression": "1"})
    assert result.startswith("Error:")
    assert "gave up after 2 attempts" in result


def test_resilient_tool_integrates_with_json_tool_registry():
    resilient = make_resilient_tool(make_calculator_tool())
    registry = JsonToolRegistry([resilient])
    assert call_tool(registry, "calculator", '{"expression": "6 * 7"}') == "42"
