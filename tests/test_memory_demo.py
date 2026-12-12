import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "memory_demo", Path(__file__).resolve().parents[1] / "scripts" / "memory_demo.py"
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_executes_all_three_turns_and_the_summary_carries_turn_one_forward(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "Turn 1:" in out and "Turn 2:" in out and "Turn 3:" in out
    assert "-> Paris." in out
    assert "-> French." in out
    assert "We covered France's capital" in out
