"""File tools (`read_file`, `write_file`, `list_dir`) scoped to a single root directory, chosen
at construction time (`make_file_tools(root)`), rather than giving an agent the run of the whole
filesystem.

An agent's "Action Input" ultimately traces back to a model's text output, so the same caution
applied to `calculator.py` (no `eval()`) applies here: a path argument is untrusted input and must
not be able to escape the sandboxed root via `..`, an absolute path, or a symlink. Every path is
resolved with `Path.resolve()` (which follows symlinks) and checked to still be inside the
resolved root before any filesystem operation runs; a path that resolves outside the root raises
`PathEscapesRootError` instead of touching the filesystem at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_toolkit.jsontools import JsonTool

_PATH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "additionalProperties": False,
}
_WRITE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
    "required": ["path", "content"],
    "additionalProperties": False,
}


class PathEscapesRootError(ValueError):
    """A requested path resolved to somewhere outside the sandboxed root directory."""


def _resolve_within(root: Path, relative_path: str) -> Path:
    resolved_root = root.resolve()
    candidate = (root / relative_path).resolve()
    if candidate != resolved_root and resolved_root not in candidate.parents:
        raise PathEscapesRootError(f"'{relative_path}' resolves outside the sandboxed root")
    return candidate


def read_file(root: Path, path: str) -> str:
    try:
        target = _resolve_within(root, path)
    except PathEscapesRootError as exc:
        return f"Error: {exc}"
    if not target.is_file():
        return f"Error: no such file '{path}'"
    try:
        return target.read_text()
    except OSError as exc:
        return f"Error: could not read '{path}': {exc}"


def write_file(root: Path, path: str, content: str) -> str:
    try:
        target = _resolve_within(root, path)
    except PathEscapesRootError as exc:
        return f"Error: {exc}"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    except OSError as exc:
        return f"Error: could not write '{path}': {exc}"
    return f"Wrote {len(content)} characters to '{path}'."


def list_dir(root: Path, path: str = ".") -> str:
    try:
        target = _resolve_within(root, path)
    except PathEscapesRootError as exc:
        return f"Error: {exc}"
    if not target.is_dir():
        return f"Error: no such directory '{path}'"
    entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
    if not entries:
        return f"'{path}' is empty."
    return "\n".join(entries)


def make_file_tools(root: Path) -> list[JsonTool]:
    """Build the three file tools, each sandboxed to `root`."""
    return [
        JsonTool(
            name="read_file",
            description="Read a text file's contents, given a path relative to the sandboxed root.",
            parameters=_PATH_SCHEMA,
            run=lambda args: read_file(root, args["path"]),
        ),
        JsonTool(
            name="write_file",
            description="Write text content to a file, given a path relative to the sandboxed root. "
            "Creates parent directories as needed; overwrites an existing file.",
            parameters=_WRITE_SCHEMA,
            run=lambda args: write_file(root, args["path"], args["content"]),
        ),
        JsonTool(
            name="list_dir",
            description="List the entries of a directory relative to the sandboxed root "
            "(directories shown with a trailing '/'). Defaults to the root itself.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": [],
                "additionalProperties": False,
            },
            run=lambda args: list_dir(root, args.get("path", ".")),
        ),
    ]
