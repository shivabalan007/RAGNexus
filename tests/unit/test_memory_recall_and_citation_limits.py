from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

from ragnexus.rag.orchestration.citations import validate_citations
from ragnexus.rag.routing.intent_router import IntentRouter
from ragnexus.retrieval.result import RetrievalResult, RetrievedChunk


def _chunk(text: str, filename: str):
    chunk = SimpleNamespace(
        id=uuid4(), document_id=uuid4(), chunk_index=0, content=text,
        chunk_metadata={}, document=SimpleNamespace(filename=filename, document_metadata={}),
    )
    return RetrievedChunk(chunk=chunk)


def test_ordinal_recall_questions_use_the_memory_path():
    router = IntentRouter()
    for query in (
        "what did i ask you first",
        "What did I ask you first?",
        "what was my first question",
        "which question did i ask first",
        "what were we talking about",
    ):
        assert router.classify(query) == IntentRouter.MEMORY, query
    assert router.recall_target("what did i ask you first") == IntentRouter.RECALL_FIRST
    assert router.recall_target("what was my last message") == IntentRouter.RECALL_PREVIOUS


def test_topic_questions_that_mention_first_or_last_stay_on_the_knowledge_path():
    router = IntentRouter()
    for query in (
        "what is the first step of ingestion?",
        "what was the last release of ROS 2",
        "what is amazon S3",
        "who is CEO of Amazon",
    ):
        assert router.classify(query) == IntentRouter.KNOWLEDGE, query
        assert router.recall_target(query) is None


def test_citations_are_limited_to_three_and_renumbered():
    names = ["alpha", "bravo", "charlie", "delta", "echo"]
    # Multi-digit identifiers: single-digit numbers are ignored by the token filter.
    chunks = [_chunk(f"The {name} subsystem handles request number {100 + index}.", f"{name}.pdf")
              for index, name in enumerate(names, start=1)]
    retrieval = RetrievalResult(query="q", chunks=chunks)
    answer = " ".join(
        f"The {name} subsystem handles request number {100 + index} [{index}]."
        for index, name in enumerate(names, start=1)
    )
    text, citations = validate_citations(answer, retrieval, [], max_citations=3)

    assert len(citations) == 3
    assert [item["source_number"] for item in citations] == [1, 2, 3]
    # No dangling marker may point beyond the retained sources.
    import re
    assert {int(n) for n in re.findall(r"\[(\d+)\]", text)} <= {1, 2, 3}


def test_web_sources_win_over_keyword_matching_documents():
    doc = _chunk("Amazon S3 is an object storage service used by the platform.", "s3-notes.pdf")
    retrieval = RetrievalResult(query="q", chunks=[doc])
    web_sources = [{
        "title": "Amazon leadership",
        "url": "https://example.com/amazon-ceo",
        "content": "Amazon S3 object storage service: Andy Jassy is the CEO of Amazon.",
    }]
    _, citations = validate_citations(
        "Andy Jassy is the CEO of Amazon.", retrieval, web_sources, prefer_web=True
    )
    assert citations and all(item["source_type"] == "web" for item in citations)
