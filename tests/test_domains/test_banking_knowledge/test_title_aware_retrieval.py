"""Offline regression tests for title-aware retrieval."""

from collections import Counter

import pytest

from tau2.knowledge.pipeline import RetrievalPipeline


@pytest.fixture(params=["bm25", "grep"])
def pipeline(request):
    backend = request.param
    config = {"retriever": {"type": backend}}
    if backend == "bm25":
        config["document_preprocessors"] = [{"type": "bm25_indexer"}]
    return RetrievalPipeline(config)


@pytest.fixture
def documents():
    return [
        {"id": "body", "text": "See exceptions and exclusions", "title": "Overview"},
        {
            "id": "title",
            "text": "Certain purchases are ineligible",
            "title": "Exclusive Exceptions and Exclusions",
        },
        {"id": "other", "text": "Monthly account fees", "title": ""},
        {"id": "missing", "text": "Wire transfer charges"},
        {"id": "none", "text": "Savings interest rates", "title": None},
    ]


@pytest.mark.parametrize("query", ["exclusive", "exceptions and exclusions"])
def test_title_ranks_first(pipeline, documents, query):
    pipeline.index_documents(documents)
    results = pipeline.retrieve(query)
    assert results[0][0] == "title"
    assert results[0][1] > 0
    assert pipeline.retrieve_batch([query]) == [results]
    if pipeline.doc_preprocessors:
        assert pipeline.state["bm25"].doc_freqs[2:] == [
            Counter(doc["text"].lower().split()) for doc in documents[2:]
        ]


def test_zero_boost_preserves_content_only(pipeline, documents):
    component = (pipeline.doc_preprocessors or pipeline.retrievers)[0]
    component.title_boost = 0
    pipeline.index_documents(documents)
    assert pipeline.retrieve("exceptions and exclusions")[0][0] == "body"
    assert all(score == 0 for _, score in pipeline.retrieve("exclusive"))
    if pipeline.doc_preprocessors:
        assert pipeline.state["bm25"].doc_freqs == [
            Counter(doc["text"].lower().split()) for doc in documents
        ]
    else:
        expected = [("body", 1.0)]
        assert pipeline.retrieve("exceptions and exclusions") == expected
        del pipeline.state["doc_title_map"]
        component.title_boost = 2
        assert pipeline.retrieve_batch(["exceptions and exclusions"]) == [expected]
