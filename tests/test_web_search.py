from agent_toolkit.jsontools import call_tool
from agent_toolkit.web_search import make_web_search_tool, search_web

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
    from agent_toolkit.jsontools import JsonToolRegistry

    registry = JsonToolRegistry([make_web_search_tool(corpus=_CORPUS)])
    result = call_tool(registry, "web_search", '{"query": "rocket thrust"}')
    assert "Rockets" in result
