import re
from typing import Any, Dict, List, Tuple

from tau2.knowledge.registry import register_retriever
from tau2.knowledge.retrievers.base import BaseRetriever


@register_retriever("grep")
class GrepRetriever(BaseRetriever):
    def __init__(
        self,
        query_key: str = "query",
        content_state_key: str = "doc_content_map",
        top_k: int = 10,
        case_sensitive: bool = False,
        title_state_key: str = "doc_search_title_map",
        title_boost: int = 2,
        **kwargs,
    ):
        super().__init__(
            query_key=query_key,
            content_state_key=content_state_key,
            top_k=top_k,
            case_sensitive=case_sensitive,
            title_state_key=title_state_key,
            title_boost=title_boost,
            **kwargs,
        )
        self.query_key = query_key
        self.content_state_key = content_state_key
        self.top_k = top_k
        self.case_sensitive = case_sensitive
        self.title_state_key = title_state_key
        self.title_boost = title_boost

    def retrieve(
        self, input_data: Dict[str, Any], state: Dict[str, Any]
    ) -> List[Tuple[str, float]]:
        query = input_data[self.query_key]
        doc_content_map = state[self.content_state_key]

        if not query.strip():
            return []

        flags = 0 if self.case_sensitive else re.IGNORECASE

        try:
            pattern = re.compile(query, flags)
        except re.error:
            pattern = re.compile(re.escape(query), flags)

        results = []
        doc_title_map = state.get(self.title_state_key, {}) if self.title_boost else {}
        for doc_id, content in doc_content_map.items():
            matches = len(pattern.findall(content))
            title = doc_title_map.get(doc_id)
            if title:
                matches += self.title_boost * len(pattern.findall(title))
            if matches:
                score = float(matches)
                results.append((doc_id, score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[: self.top_k]

    def retrieve_batch(
        self, input_data_list: List[Dict[str, Any]], state: Dict[str, Any]
    ) -> List[List[Tuple[str, float]]]:
        return [self.retrieve(input_data, state) for input_data in input_data_list]
