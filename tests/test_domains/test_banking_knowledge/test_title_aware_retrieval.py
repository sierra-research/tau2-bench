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


def test_untitled_document_id_is_not_searchable_as_a_title():
    """Only explicit titles are searchable; document IDs remain display fallbacks."""
    pipeline = RetrievalPipeline({"retriever": {"type": "grep"}})
    docs = [
        {"id": "INTERNAL-123", "text": "plain body without the token"},
        {
            "id": "guide",
            "title": "Guide INTERNAL-123",
            "text": "plain body without the token",
        },
    ]
    pipeline.index_documents(docs)

    results = pipeline.retrieve("INTERNAL-123")
    assert [doc_id for doc_id, _ in results] == ["guide"]
    assert pipeline.retrieve_batch(["INTERNAL-123"]) == [results]

    # 无标题文档仍以 ID 作为展示名，但不能因此命中标题检索。
    assert pipeline.get_document_title("INTERNAL-123") == "INTERNAL-123"

    pipeline.retrievers[0].title_boost = 0
    assert pipeline.retrieve("INTERNAL-123") == []
    assert pipeline.retrieve_batch(["INTERNAL-123"]) == [[]]

    # 显式提供的标题即使恰好等于文档 ID，也必须可以检索。
    docs[0]["title"] = "INTERNAL-123"
    pipeline.index_documents(docs)
    pipeline.retrievers[0].title_boost = 2
    results = pipeline.retrieve("INTERNAL-123")
    assert [doc_id for doc_id, _ in results] == ["INTERNAL-123", "guide"]
    assert pipeline.retrieve_batch(["INTERNAL-123"]) == [results]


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
        del pipeline.state["doc_search_title_map"]
        component.title_boost = 2
        assert pipeline.retrieve_batch(["exceptions and exclusions"]) == [expected]
