import pytest

from agent_toolkit.jsontools import JsonToolRegistry, ToolCallError, call_tool
from agent_toolkit.rag_tool import Document, answer_question, make_rag_tool

_DOCS = [
    Document("fruit", "Apples and bananas are common fruits. Bananas are a good source of potassium."),
    Document("space", "Mars is the fourth planet from the Sun. It has two small moons, Phobos and Deimos."),
]


def test_answer_question_retrieves_the_right_document_and_cites_it():
    result = answer_question("What are Phobos and Deimos?", docs=_DOCS)
    assert "[source: space]" in result
    assert "Phobos and Deimos" in result


def test_answer_question_picks_the_most_relevant_sentence_not_just_the_first():
    result = answer_question("What is bananas a source of?", docs=_DOCS)
    assert "potassium" in result
    assert "[source: fruit]" in result


def test_answer_question_refuses_when_nothing_matches_well_enough():
    result = answer_question("semiconductor wafer fabrication yield", docs=_DOCS)
    assert result.startswith("I don't know")


def test_answer_question_refuses_on_empty_question():
    assert answer_question("", docs=_DOCS).startswith("I don't know")


def test_make_rag_tool_integrates_with_call_tool():
    registry = JsonToolRegistry([make_rag_tool(docs=_DOCS)])
    result = call_tool(registry, "rag_query", '{"question": "What planet is fourth from the Sun?"}')
    assert "Mars" in result
    assert "[source: space]" in result


def test_rag_tool_rejects_empty_question_via_schema():
    registry = JsonToolRegistry([make_rag_tool(docs=_DOCS)])
    with pytest.raises(ToolCallError, match="minLength"):
        call_tool(registry, "rag_query", '{"question": ""}')


def test_default_corpus_answers_a_question_about_this_toolkit_itself():
    result = answer_question("How does the calculator tool stay safe?")
    assert "[source: calculator_safety]" in result
