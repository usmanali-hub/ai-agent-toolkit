"""A small retrieval-augmented-generation (RAG) capability, exposed as an agent tool: given a
question, retrieve the most relevant chunks from a document store and extract a grounded,
citation-backed answer from them - or refuse rather than guess when nothing retrieved is a good
enough match.

**Honest scope note**: this is a self-contained, from-scratch implementation built for this
toolkit, not an import of the separate `rag-knowledge-assistant` project. The two repos are kept
independently installable (no cross-repo dependency to keep CI simple and each repo buildable on
its own), so this module re-implements the same *ideas* at a much smaller scale: a `DocStore` of a
few short documents, lexical-overlap retrieval (the same scoring approach as `web_search.py`, not a
real embedding-based or BM25 retriever), extractive sentence-level answering (pick the retrieved
sentence most relevant to the question, not model-generated text), and a refusal gate (don't answer
below a score threshold). Every one of these pieces is a smaller version of a documented pattern
that `rag-knowledge-assistant` already explores in depth - see that repo for the full version
(hybrid search, rerankers, MMR diversity, a measured refusal threshold, etc.).

The point of this module, in the context of *this* repo, is the agent integration: wrapping
retrieve-then-answer as a single `JsonTool` so an `Agent` can call it mid-ReAct-loop like any other
tool, exactly as `jsontools.py`'s interface is meant to support.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agent_toolkit.jsontools import JsonTool

RAG_QUERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"question": {"type": "string", "minLength": 1, "maxLength": 300}},
    "required": ["question"],
    "additionalProperties": False,
}

# A refusal threshold, in the same spirit as rag-knowledge-assistant's measured 0.3839 dense-cosine
# cutoff - here it's a plain word-overlap fraction rather than a cosine score, so the right number is
# different, but the idea (don't answer when nothing retrieved is a good enough match) is the same.
DEFAULT_MIN_SCORE = 0.2


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


_DEFAULT_DOCS: list[Document] = [
    Document(
        "agent_loop",
        "The agent loop in this toolkit follows the ReAct pattern: on each step the model writes "
        "a Thought, an Action, and an Action Input, the agent runs the named tool, and the result "
        "is fed back as an Observation for the next step.",
    ),
    Document(
        "tool_interface",
        "Tools in this toolkit are described by a JSON Schema and validated before they run. The "
        "JsonToolRegistry parses an Action Input as JSON, checks it against the tool's schema, and "
        "only then calls the tool, so a malformed call never reaches the tool's own code.",
    ),
    Document(
        "memory",
        "Agent memory has two tiers: a short-term window of the most recent exchanges kept "
        "verbatim, and a running summary of older exchanges built from a simple heuristic since no "
        "real language model is reachable in this environment to generate one.",
    ),
    Document(
        "calculator_safety",
        "The calculator tool evaluates arithmetic by walking a parsed AST rather than calling "
        "eval, and enforces limits on expression length, nesting depth, and exponent size so a "
        "model cannot request a computation large enough to exhaust memory or time.",
    ),
]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _overlap_score(query_words: set[str], text: str) -> float:
    text_words = set(re.findall(r"\w+", text.lower()))
    if not text_words:
        return 0.0
    return len(query_words & text_words) / len(query_words) if query_words else 0.0


def answer_question(
    question: str,
    docs: list[Document] | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
) -> str:
    """Retrieve the best-matching document, extract its most relevant sentence, and return a
    citation-backed answer - or an honest refusal if nothing clears `min_score`. Never raises."""
    docs = docs if docs is not None else _DEFAULT_DOCS
    query_words = set(re.findall(r"\w+", question.lower()))
    if not query_words:
        return "I don't know: the question was empty."

    best_doc: Document | None = None
    best_doc_score = -1.0
    for doc in docs:
        score = _overlap_score(query_words, doc.text)
        if score > best_doc_score:
            best_doc_score, best_doc = score, doc

    if best_doc is None or best_doc_score < min_score:
        return "I don't know: nothing in the available documents is a close enough match."

    best_sentence = ""
    best_sentence_score = -1.0
    for sentence in _sentences(best_doc.text):
        score = _overlap_score(query_words, sentence)
        if score > best_sentence_score:
            best_sentence_score, best_sentence = score, sentence

    return f"{best_sentence} [source: {best_doc.doc_id}]"


def make_rag_tool(docs: list[Document] | None = None, min_score: float = DEFAULT_MIN_SCORE) -> JsonTool:
    return JsonTool(
        name="rag_query",
        description=(
            "Answer a question by retrieving and citing the most relevant document from a small "
            "knowledge base, refusing if nothing matches well enough. NOTE: a from-scratch, "
            "small-scale stand-in for this toolkit's own knowledge - see rag_tool.py's module "
            "docstring for how this relates to the separate rag-knowledge-assistant project."
        ),
        parameters=RAG_QUERY_SCHEMA,
        run=lambda args: answer_question(args["question"], docs=docs, min_score=min_score),
    )
