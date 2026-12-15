import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "rag_agent_demo", Path(__file__).resolve().parents[1] / "scripts" / "rag_agent_demo.py"
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_executes_all_three_turns_with_grounded_tool_calls(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "Turn 1:" in out and "Turn 2:" in out and "Turn 3:" in out
    assert "rag_query(" in out
    assert "summarize_memory(" in out
    assert "[source: agent_loop]" in out
    assert "We covered the agent loop and tool validation." in out
