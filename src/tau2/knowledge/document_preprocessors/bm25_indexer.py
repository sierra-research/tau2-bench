from typing import Any, Dict, List

from rank_bm25 import BM25Okapi

from tau2.knowledge.document_preprocessors.base import (
    BaseDocumentPreprocessor,
)
from tau2.knowledge.registry import register_document_preprocessor


@register_document_preprocessor("bm25_indexer")
class BM25Indexer(BaseDocumentPreprocessor):
    def __init__(
        self,
        state_key: str = "bm25",
        content_field: str = "text",
        title_field: str = "title",
        title_boost: int = 2,
        **kwargs,
    ):
        super().__init__(
            state_key=state_key,
            content_field=content_field,
            title_field=title_field,
            title_boost=title_boost,
            **kwargs,
        )
        self.state_key = state_key
        self.content_field = content_field
        self.title_field = title_field
        self.title_boost = title_boost

    def process(
        self, documents: List[Dict[str, Any]], state: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        tokenized_corpus = []
        for doc in documents:
            text = doc.get(self.content_field) or doc.get("content") or doc.get("text")
            if text is None:
                raise ValueError(
                    f"Document {doc.get('id', 'unknown')} missing content field"
                )
            tokens = text.lower().split()
            title = doc.get(self.title_field)
            if title and self.title_boost:
                tokens = title.lower().split() * self.title_boost + tokens
            tokenized_corpus.append(tokens)

        bm25 = BM25Okapi(tokenized_corpus)

        state[self.state_key] = bm25
        state[f"{self.state_key}_doc_ids"] = [doc["id"] for doc in documents]

        return documents
