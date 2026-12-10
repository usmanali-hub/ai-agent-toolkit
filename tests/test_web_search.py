import pytest

from agent_toolkit.jsontools import JsonToolRegistry, ToolCallError, call_tool
from agent_toolkit.web_search import SearchCache, make_web_search_tool, search_web

_CORPUS = [
    ("Cats", "Cats are small domesticated carnivorous mammals."),
    ("Dogs", "Dogs are domesticated mammals, not natural wild animals."),
    ("Rockets", "A rocket engine produces thrust by expelling propellant mass."),
]


def test_search_returns_best_matching_results_first():
    result = search_web("domesticated mammals", corpus=_CORPUS)
    lines = result.splitlines()
    assert lines[0].startswith("1. Dogs") or lines[0].startswith("1. Cats")
    assert "Rockets" not in result


def test_search_with_no_matches_says_so():
    assert "No results" in search_web("quantum entanglement", corpus=_CORPUS)


def test_search_with_empty_query_says_so():
    assert "No results" in search_web("", corpus=_CORPUS)


def test_search_respects_max_results():
    result = search_web("domesticated mammals animals", corpus=_CORPUS, max_results=1)
    assert len(result.splitlines()) == 1


def test_make_web_search_tool_integrates_with_call_tool():
    registry = JsonToolRegistry([make_web_search_tool(corpus=_CORPUS)])
    result = call_tool(registry, "web_search", '{"query": "rocket thrust"}')
    assert "Rockets" in result


def test_web_search_tool_rejects_empty_query_via_schema():
    registry = JsonToolRegistry([make_web_search_tool(corpus=_CORPUS)])
    with pytest.raises(ToolCallError, match="minLength"):
        call_tool(registry, "web_search", '{"query": ""}')


def test_web_search_tool_rejects_max_results_out_of_bounds():
    registry = JsonToolRegistry([make_web_search_tool(corpus=_CORPUS)])
    with pytest.raises(ToolCallError, match="maximum"):
        call_tool(registry, "web_search", '{"query": "cats", "max_results": 20}')


def test_web_search_tool_accepts_explicit_max_results_within_bounds():
    registry = JsonToolRegistry([make_web_search_tool(corpus=_CORPUS)])
    result = call_tool(registry, "web_search", '{"query": "domesticated mammals", "max_results": 1}')
    assert len(result.splitlines()) == 1


def test_search_cache_reports_a_hit_on_a_repeated_identical_query():
    cache = SearchCache(corpus=_CORPUS)
    first = cache.search("rocket thrust")
    second = cache.search("rocket thrust")
    assert first == second
    assert cache.hits == 1
    assert cache.misses == 1


def test_search_cache_treats_different_max_results_as_different_cache_keys():
    cache = SearchCache(corpus=_CORPUS)
    cache.search("domesticated mammals", max_results=1)
    cache.search("domesticated mammals", max_results=2)
    assert cache.misses == 2
    assert cache.hits == 0


def test_search_cache_evicts_the_least_recently_used_entry_past_maxsize():
    cache = SearchCache(corpus=_CORPUS, maxsize=2)
    cache.search("cats")
    cache.search("dogs")
    cache.search("rockets")  # evicts "cats", the least recently used
    cache.search("cats")
    assert cache.misses == 4  # "cats" had to be recomputed after eviction
    assert cache.hits == 0
