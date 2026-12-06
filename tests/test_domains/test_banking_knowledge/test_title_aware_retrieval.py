"""Offline regression tests for title-aware retrieval."""

import re
from collections import Counter

import pytest
from rank_bm25 import BM25Okapi

from tau2.knowledge.pipeline import RetrievalPipeline

# ---------------------------------------------------------------------------
# 配置常量
# ---------------------------------------------------------------------------
# 显式打开标题检索时使用的 boost 值：语义对照组的参数。
#
# 它描述的是「配置里显式打开标题检索」时的行为，和「出厂默认值」是两件事：
# 即使将来把标题检索改成 opt-in，这里也仍然是 2，因为显式打开之后标题命中
# 依然应该排在正文命中之前。
TITLE_BOOST = 2

# 出厂默认值（语义决策点）：当前标题检索默认开启。
#
# 这是本文件里唯一需要随「默认开启 / 默认 opt-in」这一决定翻转的常量，
# 所有关于出厂 pipeline 行为的期望都由它推导，而不是各自硬编码。
# 完整翻转清单见 test_default_title_boost_is_shared_by_both_retrieval_paths。
SHIPPED_TITLE_BOOST = 2


@pytest.fixture(params=["bm25", "grep"])
def pipeline(request):
    """Pipeline with an explicit title boost.

    配置写死是故意的：这些用例锁定的是「标题检索开启时」的语义，而不是
    出厂默认值，所以它们不随「默认开启 / 默认 opt-in」的决定翻转。
    """
    backend = request.param
    config = {"retriever": {"type": backend}}
    if backend == "bm25":
        # BM25 的标题权重在建索引时生效，所以配在 indexer 上。
        config["document_preprocessors"] = [
            {"type": "bm25_indexer", "params": {"title_boost": TITLE_BOOST}}
        ]
    else:
        # grep 的标题权重在打分时生效，所以配在 retriever 上。
        config["retriever"]["params"] = {"title_boost": TITLE_BOOST}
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
    pipeline = RetrievalPipeline(
        {"retriever": {"type": "grep", "params": {"title_boost": TITLE_BOOST}}}
    )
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
    pipeline.retrievers[0].title_boost = TITLE_BOOST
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
        component.title_boost = TITLE_BOOST
        assert pipeline.retrieve_batch(["exceptions and exclusions"]) == [expected]


# ---------------------------------------------------------------------------
# Configuration contrast: legacy (title matching off) vs. title-aware
# ---------------------------------------------------------------------------
#
# 这一组测试锁定的是「语义不变量」，而不是「某个 query 的输出恰好变了」：
#
#   1. 旧配置（title_boost=0）下的检索结果与标题可检索之前完全一致；
#   2. 新配置（title_boost=2）下，仅标题命中的文档可被检索到，且排在仅正文命中的文档之前；
#   3. 打开标题匹配只会「新增」可检索文档，不会让原本可检索到的文档消失。
#
# BM25 与 grep 两条检索路径都要覆盖；全部使用内存构造的最小 state，
# 不跑 LLM / benchmark / 联网。

CONTRAST_DOCUMENTS = [
    {
        "id": "body_only",
        "title": "Fees Overview",
        "text": "Wire transfers to overseas accounts carry an extra charge.",
    },
    {
        "id": "title_only",
        "title": "Wire Transfer Policy",
        "text": "Domestic settlements settle on the next business day.",
    },
    {
        "id": "savings",
        "title": "Savings Account",
        "text": "Savings accounts earn a variable annual interest rate.",
    },
    {
        "id": "checking",
        "title": "Checking Account",
        "text": "Checking accounts allow unlimited debit card transactions.",
    },
    {
        "id": "rewards",
        "title": "Card Rewards",
        "text": "Rewards points expire after twenty four months of inactivity.",
    },
    {
        # 没有显式标题：文档 ID 只是展示用的兜底名，永远不应该被检索到，
        # 即使 ID 本身含有查询词（"wireless"）。
        "id": "wireless-card",
        "text": "Contactless transactions do not require a physical card.",
    },
]

# "wire" 同时命中一个文档的正文（body_only）和一个文档的标题（title_only）；
# "transfer policy" 只命中标题，用来把「仅标题可检索」和「正文可检索」分开验证。
# 注意查询词不能出现在所有文档里：rank_bm25 会把负 IDF 抬成正的 epsilon，
# 那样每个文档都会有非零分数，零分断言就失去意义了。
CONTRAST_QUERY = "wire"
TITLE_ONLY_QUERY = "transfer policy"

# 不同标题权重下「应当命中的文档序列」。
#
# 这是独立于生产代码的期望值表，不是从检索结果反推出来的，所以它仍然是一份
# oracle：生产代码改了打分方式，命中集合变了，这里就会失败。
LEGACY_MATCHED_IDS = ["body_only"]
TITLE_AWARE_MATCHED_IDS = ["title_only", "body_only"]


def _legacy_bm25_results(documents, query, top_k=10):
    """Reference BM25 retrieval as it behaved before titles were indexed.

    The production code path (BM25Indexer / BM25Retriever) is deliberately not
    reused here: this is an independent oracle for the pre-fix semantics, so a
    change in how the corpus is built or scored shows up as a failure instead
    of silently changing both sides of the comparison.
    """
    corpus = [doc["text"].lower().split() for doc in documents]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query.lower().split())
    doc_ids = [doc["id"] for doc in documents]
    limit = min(top_k, len(doc_ids))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:limit]
    return [(doc_ids[i], float(scores[i])) for i in ranked]


def _legacy_grep_results(documents, query, top_k=10):
    """Reference grep retrieval as it behaved before titles were searched.

    Unlike BM25, the legacy grep backend never returned zero-score documents,
    so only genuinely matched documents appear in the result.
    """
    pattern = re.compile(query, re.IGNORECASE)
    results = []
    for doc in documents:
        content = doc.get("text") or doc.get("content") or ""
        matches = pattern.findall(content)
        if matches:
            results.append((doc["id"], float(len(matches))))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def _legacy_results(backend, documents, query, top_k=10):
    """Retrieval output of the backend before titles became searchable."""
    if backend == "bm25":
        return _legacy_bm25_results(documents, query, top_k)
    return _legacy_grep_results(documents, query, top_k)


def _matched_ids(results):
    """Return the IDs of the documents that actually matched (score > 0).

    The BM25 retriever always returns top_k documents, including zero-score
    ones, while grep only returns matched documents. Normalising both to a
    "matched document sequence" is what allows the same assertions to be
    applied to the two retrieval paths.
    """
    return [doc_id for doc_id, score in results if score > 0]


def _expected_matched_ids(title_boost):
    """Return the document IDs that should match for a given title boost.

    规则只有一条：正文命中始终可见，标题命中需要标题权重为正。
    期望值由这条规则推导，而不是由检索结果反推，所以它仍然是一份独立的
    oracle，而不是「跟随输出所以永远通过」的自证。
    """
    if title_boost > 0:
        return TITLE_AWARE_MATCHED_IDS
    return LEGACY_MATCHED_IDS


def _assert_result_types(results):
    """Assert the retrieval contract: a list of ``(document_id, score)`` tuples.

    只断言数值相等抓不住类型回归——Python 里 ``1 == 1.0`` 成立——所以这里
    显式校验容器、元素、以及元素两个字段的类型。
    """
    assert isinstance(results, list)
    for item in results:
        assert isinstance(item, tuple)
        assert len(item) == 2
        doc_id, score = item
        assert isinstance(doc_id, str)
        assert isinstance(score, float)


def _assert_batch_result_types(batch_results):
    """Assert the batch retrieval contract: a list of result lists."""
    assert isinstance(batch_results, list)
    for results in batch_results:
        _assert_result_types(results)


def _make_pipeline(backend, title_boost):
    """Build an offline pipeline with an explicit title boost."""
    if backend == "bm25":
        config = {
            "document_preprocessors": [
                {
                    "type": "bm25_indexer",
                    "params": {"title_boost": title_boost},
                }
            ],
            "retriever": {"type": "bm25"},
        }
    else:
        config = {
            "retriever": {
                "type": "grep",
                "params": {"title_boost": title_boost},
            }
        }
    return RetrievalPipeline(config)


def _default_pipeline(backend):
    """Build an offline pipeline that inherits every component default.

    这个 helper 走的是「不传任何参数」的出厂路径，因此它解析到的标题权重
    就是组件默认值本身。
    """
    config = {"retriever": {"type": backend}}
    if backend == "bm25":
        config["document_preprocessors"] = [{"type": "bm25_indexer"}]
    return RetrievalPipeline(config)


@pytest.mark.parametrize("backend", ["bm25", "grep"])
def test_legacy_config_reproduces_pre_title_results(backend):
    """With title matching off, results are identical to the pre-fix backend."""
    pipeline = _make_pipeline(backend, title_boost=0)
    pipeline.index_documents(CONTRAST_DOCUMENTS)

    legacy = _legacy_results(backend, CONTRAST_DOCUMENTS, CONTRAST_QUERY)
    results = pipeline.retrieve(CONTRAST_QUERY)

    # 返回值的结构契约：list[(str, float)]，两条检索路径都要满足。
    _assert_result_types(results)
    _assert_result_types(legacy)

    # 顺序与分数都要和修复前的参考实现逐条相等。
    assert [doc_id for doc_id, _ in results] == [doc_id for doc_id, _ in legacy]
    for (_, score), (_, legacy_score) in zip(results, legacy):
        assert score == pytest.approx(legacy_score, rel=1e-12)

    # 旧配置下只有正文命中的文档可见：仅标题命中的文档不可达，
    # 文档 ID 也永远不会被当成标题检索。
    assert _matched_ids(results) == LEGACY_MATCHED_IDS

    if backend == "bm25":
        # 旧配置的 BM25 语料里只有正文 token，标题根本没有被索引。
        doc_freqs = pipeline.state["bm25"].doc_freqs
        assert doc_freqs[0]["wire"] == 1
        assert "wire" not in doc_freqs[1]
    else:
        # grep 的标题表仍然存在，但 title_boost=0 时不参与打分。
        assert pipeline.state["doc_search_title_map"]["title_only"] == (
            "Wire Transfer Policy"
        )

    batch = pipeline.retrieve_batch([CONTRAST_QUERY])
    _assert_batch_result_types(batch)
    assert batch == [results]


@pytest.mark.parametrize("backend", ["bm25", "grep"])
def test_title_boost_config_surfaces_title_only_documents(backend):
    """With the title boost on, title-only matches become searchable."""
    pipeline = _make_pipeline(backend, title_boost=TITLE_BOOST)
    pipeline.index_documents(CONTRAST_DOCUMENTS)

    results = pipeline.retrieve(CONTRAST_QUERY)
    scores = dict(results)

    _assert_result_types(results)

    # 两个命中文档的顺序是刻意的：标题命中的排在前，正文命中的排在后。
    assert _matched_ids(results) == TITLE_AWARE_MATCHED_IDS
    assert scores["title_only"] > scores["body_only"] > 0
    # 没有显式标题的文档不会因为 ID 含有查询词而被检索到。
    assert "wireless-card" not in _matched_ids(results)

    if backend == "bm25":
        # 标题 token 被重复 boost 次后前置进语料。
        assert pipeline.state["bm25"].doc_freqs[1]["wire"] == TITLE_BOOST
    else:
        # grep 按「正文命中数 + boost × 标题命中数」打分。
        assert scores["title_only"] == TITLE_BOOST
        assert scores["body_only"] == 1.0

    batch = pipeline.retrieve_batch([CONTRAST_QUERY])
    _assert_batch_result_types(batch)
    assert batch == [results]


@pytest.mark.parametrize("backend", ["bm25", "grep"])
def test_title_only_query_needs_title_matching(backend):
    """A query that only hits a title is unreachable without title matching."""
    legacy_pipeline = _make_pipeline(backend, title_boost=0)
    legacy_pipeline.index_documents(CONTRAST_DOCUMENTS)
    # 旧配置下没有任何文档命中（BM25 仍会返回零分文档，所以按正分过滤）。
    assert _matched_ids(legacy_pipeline.retrieve(TITLE_ONLY_QUERY)) == []

    pipeline = _make_pipeline(backend, title_boost=TITLE_BOOST)
    pipeline.index_documents(CONTRAST_DOCUMENTS)
    results = pipeline.retrieve(TITLE_ONLY_QUERY)
    _assert_result_types(results)
    # 新配置下仅标题命中的文档是唯一命中的文档，且分数为正。
    assert _matched_ids(results) == ["title_only"]
    assert dict(results)["title_only"] > 0


@pytest.mark.parametrize("backend", ["bm25", "grep"])
def test_legacy_and_title_aware_configurations_contrast(backend):
    """The two configurations differ in a deliberate, comparable way."""
    legacy_pipeline = _make_pipeline(backend, title_boost=0)
    legacy_pipeline.index_documents(CONTRAST_DOCUMENTS)
    legacy_results = legacy_pipeline.retrieve(CONTRAST_QUERY)
    legacy_matched = _matched_ids(legacy_results)

    aware_pipeline = _make_pipeline(backend, title_boost=TITLE_BOOST)
    aware_pipeline.index_documents(CONTRAST_DOCUMENTS)
    aware_results = aware_pipeline.retrieve(CONTRAST_QUERY)
    aware_matched = _matched_ids(aware_results)

    _assert_result_types(legacy_results)
    _assert_result_types(aware_results)

    # 打开标题匹配只会新增可检索文档，不会让原本能检索到的文档消失。
    assert set(legacy_matched) < set(aware_matched)
    assert set(aware_matched) - set(legacy_matched) == {"title_only"}
    # 排名变化同样是刻意的：旧配置下正文命中的排第一，新配置下标题命中的排第一。
    assert legacy_matched[0] == "body_only"
    assert aware_matched[0] == "title_only"


@pytest.mark.parametrize("backend", ["bm25", "grep"])
def test_default_pipeline_follows_shipped_title_boost(backend):
    """An unconfigured pipeline inherits the shipped title boost.

    出厂默认值不能只在组件属性上被断言，还要在「一个参数都不传」的 pipeline
    上真正生效：这条用例走的正是工厂默认路径。
    """
    pipeline = _default_pipeline(backend)
    pipeline.index_documents(CONTRAST_DOCUMENTS)

    results = pipeline.retrieve(CONTRAST_QUERY)
    _assert_result_types(results)

    assert _matched_ids(results) == _expected_matched_ids(SHIPPED_TITLE_BOOST)


@pytest.mark.parametrize("backend", ["bm25", "grep"])
def test_shipped_banking_knowledge_pipeline_follows_shipped_default(backend):
    """The shipped banking_knowledge pipelines follow the shipped default.

    出厂配置没有显式传 title_boost，因此它解析到的就是组件默认值，也就是
    SHIPPED_TITLE_BOOST。这条断言有两个作用：

    1. 命中集合由出厂默认值 + 语义规则推导，而不是另一份独立硬编码，所以
       「默认开启 / 默认 opt-in」的决定只需要翻转一个常量；
    2. 出厂 pipeline 的实际输出必须和显式指定同一权重的对照组逐条相等，
       因此它仍然在验证真实行为，而不是「跟随常量所以永远通过」。
    """
    from tau2.domains.banking_knowledge.data_model import Document, KnowledgeBase
    from tau2.domains.banking_knowledge.retrieval import (
        create_bm25_retrieval_pipeline,
        create_grep_retrieval_pipeline,
    )

    kb = KnowledgeBase(
        documents={
            doc["id"]: Document(
                id=doc["id"],
                title=doc.get("title", ""),
                content=doc["text"],
            )
            for doc in CONTRAST_DOCUMENTS
        }
    )
    top_k = len(CONTRAST_DOCUMENTS)
    if backend == "bm25":
        pipeline = create_bm25_retrieval_pipeline(kb, top_k=top_k)
    else:
        pipeline = create_grep_retrieval_pipeline(kb, top_k=top_k)

    results = pipeline.retrieve(CONTRAST_QUERY)
    _assert_result_types(results)

    # 期望的命中集合来自出厂默认值 + 语义规则，而不是另一份硬编码。
    assert _matched_ids(results) == _expected_matched_ids(SHIPPED_TITLE_BOOST)
    assert "wireless-card" not in _matched_ids(results)

    # 出厂配置没有显式传 title_boost，所以它必须和显式指定同一个权重的
    # 对照组逐条一致——这正是「默认开启」这一语义决策的可观测后果，也说明
    # 工厂函数没有偷偷覆盖组件的默认值。
    explicit = _make_pipeline(backend, title_boost=SHIPPED_TITLE_BOOST)
    explicit.index_documents(CONTRAST_DOCUMENTS)
    assert results == explicit.retrieve(CONTRAST_QUERY)


def test_default_title_boost_is_shared_by_both_retrieval_paths():
    """Title matching is currently on by default.

    Whether titles should be searched by default (on) or only when a config
    opts in (off) is a semantic decision, and no human maintainer has
    confirmed it yet. This test pins the *current* shipped default and
    requires BM25 and grep to agree on it, so the two retrieval paths cannot
    drift apart.

    If the project decides titles should be opt-in, the decision touches
    exactly three places, and nothing else in this file has to change:

    1. ``src/tau2/knowledge/document_preprocessors/bm25_indexer.py`` —
       ``title_boost: int = 2`` becomes ``0``;
    2. ``src/tau2/knowledge/retrievers/grep_retriever.py`` —
       ``title_boost: int = 2`` becomes ``0``;
    3. ``SHIPPED_TITLE_BOOST`` in this file — ``2`` becomes ``0``.

    Everything else in this file either pins an explicit configuration
    (``TITLE_BOOST``) or derives the shipped expectation from
    ``SHIPPED_TITLE_BOOST``, so the flip stays consistent.
    """
    from tau2.knowledge.document_preprocessors.bm25_indexer import BM25Indexer
    from tau2.knowledge.retrievers.grep_retriever import GrepRetriever

    assert BM25Indexer().title_boost == GrepRetriever().title_boost
    assert BM25Indexer().title_boost == SHIPPED_TITLE_BOOST

    # 不传任何参数时，pipeline 解析到的也必须是同一个出厂默认值。
    assert (
        _default_pipeline("bm25").doc_preprocessors[0].title_boost
        == SHIPPED_TITLE_BOOST
    )
    assert _default_pipeline("grep").retrievers[0].title_boost == SHIPPED_TITLE_BOOST
