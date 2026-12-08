import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "agent_loop_demo", Path(__file__).resolve().parents[1] / "scripts" / "agent_loop_demo.py"
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_executes_and_prints_every_step_and_the_right_answer(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "Step 1:" in out and "Step 2:" in out and "Step 3:" in out
    assert "stopped_reason: finished" in out
    assert "answer: 44.5" in out
