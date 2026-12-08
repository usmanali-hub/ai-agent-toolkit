import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "json_tools_demo", Path(__file__).resolve().parents[1] / "scripts" / "json_tools_demo.py"
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_executes_all_three_tools_and_writes_the_expected_file(tmp_path: Path, capsys):
    demo.run(tmp_path)
    out = capsys.readouterr().out
    assert "Step 1:" in out and "Step 2:" in out and "Step 3:" in out
    assert "stopped_reason: finished" in out
    assert (tmp_path / "notes.txt").exists()
    assert "ReAct interleaves" in (tmp_path / "notes.txt").read_text()
