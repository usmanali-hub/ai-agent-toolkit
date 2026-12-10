"""A `web_search` tool - with an honest caveat up front: this sandbox has no outbound access to a
real search API, so `make_web_search_tool` searches a small fixed, in-memory corpus rather than
the live web. The point of including it here isn't the corpus (which is a stand-in, like the
scripted `llm_call` in `scripts/agent_loop_demo.py`), it's the *tool interface* - JSON-schema
arguments in, ranked text results out - which is exactly what swapping in a real search API (Bing,
Brave, Tavily, etc.) behind the same `run` signature would need, with no change to the agent loop
or to how the tool is described to the model.

Ranking is deliberately simple: score each document by how many of the query's (lowercased,
whitespace-split) words it contains, and return the top `max_results` non-zero-scoring documents
in descending score order, ties broken by original corpus order. This is a lexical overlap score,
not semantic search - the same honestly-labeled-as-a-stand-in approach the sibling
rag-knowledge-assistant project uses for its own lexical heuristics (`OverlapReranker`, etc.).

The tool's schema bounds `query`'s length (a model-provided query shouldn't be empty or
unreasonably long) and `max_results` to the range [1, 10] via `minLength`/`maxLength` and
`minimum`/`maximum` - exercising the schema features `schema.py` added today beyond the plain
`type`/`required` checks used by yesterday's tools. A small LRU result cache (the same
`OrderedDict`-based pattern as the sibling rag-knowledge-assistant project's `CachedAnswerer`)
avoids re-scoring the corpus for a query (and `max_results`) repeated within a single tool's
lifetime - a cheap win since the corpus is fixed and the scoring is deterministic.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from agent_toolkit.jsontools import JsonTool

WEB_SEARCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 200},
        "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
    },
    "required": ["query"],
    "additionalProperties": False,
}

# A small fixed corpus standing in for a real search index. Each entry is (title, snippet).
_DEFAULT_CORPUS: list[tuple[str, str]] = [
    ("ReAct: Synergizing Reasoning and Acting in Language Models",
     ("ReAct interleaves reasoning traces and task-specific actions, letting a language model "
     "generate a Thought, take an Action, and observe its result in a single loop.")),
    ("JSON Schema", ("JSON Schema is a vocabulary for annotating and validating JSON documents, "
     "describing the expected type, required fields, and allowed values of each property.")),
    ("Abstract Syntax Trees in Python", ("The ast module helps Python applications process trees "
     "of the Python abstract syntax grammar, useful for safely evaluating untrusted expressions.")),
    ("Tool use in large language models", ("Tool-calling lets a model request a function be run "
     "with structured, schema-validated arguments rather than free text, and read back its result.")),
    ("Sandboxing file access", ("Scoping file operations to a fixed root directory and rejecting "
     "any resolved path outside it prevents path traversal into the rest of the filesystem.")),
]


def _score(query_words: set[str], text: str) -> int:
    text_words = set(text.lower().split())
    return len(query_words & text_words)


def _search_uncached(query: str, corpus: list[tuple[str, str]], max_results: int) -> str:
    query_words = set(query.lower().split())
    if not query_words:
        return "No results: empty query."

    scored = [
        (_score(query_words, f"{title} {snippet}"), title, snippet)
        for title, snippet in corpus
    ]
    scored = [entry for entry in scored if entry[0] > 0]
    scored.sort(key=lambda entry: entry[0], reverse=True)

    if not scored:
        return f"No results found for '{query}'."

    lines = [f"{i}. {title} - {snippet}" for i, (_, title, snippet) in enumerate(scored[:max_results], start=1)]
    return "\n".join(lines)


def search_web(query: str, corpus: list[tuple[str, str]] | None = None, max_results: int = 3) -> str:
    """Return up to `max_results` corpus entries whose title+snippet share the most words with
    `query`, formatted as plain text, or a plain "no results" message when nothing scores above
    zero. Never raises - a tool's `run` is expected to always return text, including on a miss."""
    corpus = corpus if corpus is not None else _DEFAULT_CORPUS
    return _search_uncached(query, corpus, max_results)


class SearchCache:
    """An LRU cache over `(query, max_results)` -> formatted result string, so a repeated search
    within one cache's lifetime doesn't re-score the whole corpus. Same `OrderedDict` + `move_to_end`
    + `popitem(last=False)` eviction pattern as the sibling rag-knowledge-assistant project's
    `CachedAnswerer`."""

    def __init__(self, corpus: list[tuple[str, str]] | None = None, maxsize: int = 64) -> None:
        self._corpus = corpus if corpus is not None else _DEFAULT_CORPUS
        self._maxsize = maxsize
        self._cache: OrderedDict[tuple[str, int], str] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def search(self, query: str, max_results: int = 3) -> str:
        key = (query, max_results)
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]

        self.misses += 1
        result = _search_uncached(query, self._corpus, max_results)
        self._cache[key] = result
        self._cache.move_to_end(key)
        if len(self._cache) > self._maxsize:
            self._cache.popitem(last=False)
        return result


def make_web_search_tool(corpus: list[tuple[str, str]] | None = None, cache: SearchCache | None = None) -> JsonTool:
    cache = cache if cache is not None else SearchCache(corpus)
    return JsonTool(
        name="web_search",
        description=(
            "Search the web for a query and return the top matching results (title and snippet "
            "each). Takes an optional max_results (1-10, default 3). NOTE: in this environment "
            "this is backed by a small fixed demo corpus, not a live search engine - see "
            "web_search.py's module docstring."
        ),
        parameters=WEB_SEARCH_SCHEMA,
        run=lambda args: cache.search(args["query"], args.get("max_results", 3)),
    )
