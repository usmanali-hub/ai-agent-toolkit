from pathlib import Path

from agent_toolkit.file_tools import list_dir, make_file_tools, read_file, write_file
from agent_toolkit.jsontools import JsonToolRegistry, call_tool


def test_write_then_read_round_trips(tmp_path: Path):
    assert "Wrote" in write_file(tmp_path, "notes.txt", "hello")
    assert read_file(tmp_path, "notes.txt") == "hello"


def test_write_creates_parent_directories(tmp_path: Path):
    write_file(tmp_path, "a/b/c.txt", "nested")
    assert read_file(tmp_path, "a/b/c.txt") == "nested"


def test_read_missing_file_returns_error_text(tmp_path: Path):
    assert "Error" in read_file(tmp_path, "missing.txt")


def test_read_rejects_parent_directory_traversal(tmp_path: Path):
    (tmp_path / "secret.txt").write_text("top secret")
    outside = tmp_path / "sandbox"
    outside.mkdir()
    result = read_file(outside, "../secret.txt")
    assert "Error" in result and "outside the sandboxed root" in result


def test_read_rejects_absolute_path_escape(tmp_path: Path):
    (tmp_path / "sandbox").mkdir()
    other = tmp_path / "elsewhere.txt"
    other.write_text("nope")
    result = read_file(tmp_path / "sandbox", str(other))
    assert "Error" in result


def test_list_dir_lists_files_and_marks_directories(tmp_path: Path):
    (tmp_path / "file.txt").write_text("x")
    (tmp_path / "subdir").mkdir()
    listing = list_dir(tmp_path, ".")
    assert "file.txt" in listing
    assert "subdir/" in listing


def test_list_dir_on_empty_directory_says_so(tmp_path: Path):
    assert "empty" in list_dir(tmp_path, ".")


def test_list_dir_on_missing_directory_returns_error_text(tmp_path: Path):
    assert "Error" in list_dir(tmp_path, "nope")


def test_make_file_tools_integrates_with_call_tool(tmp_path: Path):
    registry = JsonToolRegistry(make_file_tools(tmp_path))
    write_result = call_tool(registry, "write_file", '{"path": "a.txt", "content": "hi"}')
    assert "Wrote" in write_result
    read_result = call_tool(registry, "read_file", '{"path": "a.txt"}')
    assert read_result == "hi"
    listing = call_tool(registry, "list_dir", "{}")
    assert "a.txt" in listing
