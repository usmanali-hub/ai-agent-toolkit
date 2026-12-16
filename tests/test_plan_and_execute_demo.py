import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "plan_and_execute_demo", Path(__file__).resolve().parents[1] / "scripts" / "plan_and_execute_demo.py"
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_shows_the_plan_and_reaches_the_right_final_answer(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "1. Compute 15% of 240" in out
    assert "Sub-task 1" in out and "36.0" in out
    assert "succeeded: True" in out
    assert "final answer: 45.0" in out
