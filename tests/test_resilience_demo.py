import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "resilience_demo", Path(__file__).resolve().parents[1] / "scripts" / "resilience_demo.py"
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_shows_retry_recovery_and_timeout_recovery(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "Scenario 1: flaky tool recovers via retries" in out
    assert "internal tool attempts made: 3" in out
    assert "Scenario 2: hung tool reported as a timeout Observation" in out
    assert "exceeded 0.05s timeout" in out
    assert out.count("final answer: 42") == 2
