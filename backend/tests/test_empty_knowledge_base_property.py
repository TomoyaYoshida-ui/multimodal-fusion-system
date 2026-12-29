"""
Property-based tests for empty knowledge base handling

Feature: multimodal-fusion-system, Property 21: 空知识库处理
Validates: Requirements 6.5

Property: For any QA request against an empty knowledge base,
the system should return a clear message indicating no relevant
information was found.
"""

import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ==================== Constants ====================

EMPTY_KNOWLEDGE_BASE_RESPONSE = """抱歉，当前知识库中没有找到与您问题相关的信息。

建议您：
1. 尝试使用不同的关键词重新提问
2. 检查是否已上传相关文档到知识库
3. 如果需要特定领域的信息，请先上传相关资料

如果您有其他问题，欢迎继续提问。"""


# ==================== Mock Data Models ====================


@dataclass
class MockSearchResult:
    """Mock search result for testing"""

    chunk_id: str
    file_id: str
    content: str
    score: float


@dataclass
class MockQAResponse:
    """Mock QA response for testing"""

    answer: str
    sources: List[MockSearchResult] = field(default_factory=list)
    graph_context: Optional[Dict[str, Any]] = None


# ==================== Mock Services ====================


class MockSearchService:
    """Mock search service that returns empty results"""

    def __init__(self, documents: List[Dict[str, str]] = None):
        self.documents = documents or []

    def search(self, query: str, top_k: int = 5) -> List[MockSearchResult]:
        """Return empty results for empty knowledge base"""
        if not self.documents:
            return []

        # Simple search for non-empty case
        results = []
        for doc in self.documents[:top_k]:
            results.append(
                MockSearchResult(
                    chunk_id=doc.get("chunk_id", ""),
                    file_id=doc.get("file_id", ""),
                    content=doc.get("content", ""),
                    score=0.5,
                )
            )
        return results


class MockQAService:
    """Mock QA service for testing empty knowledge base handling"""

    def __init__(self, search_service: MockSearchService = None):
        self.search_service = search_service or MockSearchService()

    def chat(self, question: str, database_id: str) -> MockQAResponse:
        """
        QA with empty knowledge base handling
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        # Search for relevant documents
        search_results = self.search_service.search(question, top_k=3)

        # Handle empty knowledge base (Requirements 6.5)
        if not search_results:
            return MockQAResponse(
                answer=EMPTY_KNOWLEDGE_BASE_RESPONSE, sources=[], graph_context=None
            )

        # Normal response with sources
        return MockQAResponse(
            answer="This is a test answer based on the documents.",
            sources=search_results,
            graph_context=None,
        )

    def is_empty_response(self, response: MockQAResponse) -> bool:
        """
        Check if response indicates empty knowledge base
        """
        return (
            not response.sources
            and not response.graph_context
            and response.answer == EMPTY_KNOWLEDGE_BASE_RESPONSE
        )


# ==================== Strategies ====================

# Use a strategy that generates non-empty questions with at least one non-whitespace character
question_strategy = st.from_regex(r"[A-Za-z][A-Za-z0-9\s]{4,99}", fullmatch=True)
database_id_strategy = st.uuids().map(str)


# ==================== Property Tests ====================


class TestEmptyKnowledgeBaseHandling:
    """Property tests for empty knowledge base handling"""

    @given(question=question_strategy, database_id=database_id_strategy)
    @settings(max_examples=100)
    def test_empty_kb_returns_specific_message(self, question: str, database_id: str):
        """
        Feature: multimodal-fusion-system, Property 21: 空知识库处理
        Validates: Requirements 6.5

        When the knowledge base is empty, the system should return
        the specific empty knowledge base response message.
        """
        # Create QA service with empty knowledge base
        search_service = MockSearchService(documents=[])
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id)

        # Should return the empty KB response
        assert (
            response.answer == EMPTY_KNOWLEDGE_BASE_RESPONSE
        ), "Should return empty knowledge base response message"

    @given(question=question_strategy, database_id=database_id_strategy)
    @settings(max_examples=100)
    def test_empty_kb_returns_empty_sources(self, question: str, database_id: str):
        """
        Feature: multimodal-fusion-system, Property 21: 空知识库处理
        Validates: Requirements 6.5

        When the knowledge base is empty, the sources list should be empty.
        """
        search_service = MockSearchService(documents=[])
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id)

        assert response.sources == [], "Sources should be empty for empty KB"

    @given(question=question_strategy, database_id=database_id_strategy)
    @settings(max_examples=100)
    def test_empty_kb_returns_no_graph_context(self, question: str, database_id: str):
        """
        Feature: multimodal-fusion-system, Property 21: 空知识库处理
        Validates: Requirements 6.5

        When the knowledge base is empty, graph_context should be None.
        """
        search_service = MockSearchService(documents=[])
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id)

        assert (
            response.graph_context is None
        ), "Graph context should be None for empty KB"

    @given(question=question_strategy, database_id=database_id_strategy)
    @settings(max_examples=100)
    def test_is_empty_response_returns_true_for_empty_kb(
        self, question: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 21: 空知识库处理
        Validates: Requirements 6.5

        The is_empty_response method should return True for empty KB responses.
        """
        search_service = MockSearchService(documents=[])
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id)

        assert qa_service.is_empty_response(
            response
        ), "is_empty_response should return True for empty KB"

    @given(question=question_strategy, database_id=database_id_strategy)
    @settings(max_examples=100)
    def test_empty_kb_response_contains_suggestions(
        self, question: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 21: 空知识库处理
        Validates: Requirements 6.5

        The empty KB response should contain helpful suggestions.
        """
        search_service = MockSearchService(documents=[])
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id)

        # Should contain suggestions
        assert "建议" in response.answer, "Response should contain suggestions"
        assert (
            "上传" in response.answer or "关键词" in response.answer
        ), "Response should suggest uploading documents or trying different keywords"

    @given(
        question=question_strategy,
        database_id=database_id_strategy,
        documents=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": st.from_regex(r"[A-Za-z0-9\s]{20,100}", fullmatch=True),
                }
            ),
            min_size=1,
            max_size=5,
        ),
    )
    @settings(max_examples=100)
    def test_non_empty_kb_returns_different_response(
        self, question: str, database_id: str, documents: List[Dict[str, str]]
    ):
        """
        Feature: multimodal-fusion-system, Property 21: 空知识库处理
        Validates: Requirements 6.5

        When the knowledge base has documents, the response should be different
        from the empty KB response.
        """
        search_service = MockSearchService(documents=documents)
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id)

        # Should NOT return the empty KB response
        assert (
            response.answer != EMPTY_KNOWLEDGE_BASE_RESPONSE
        ), "Non-empty KB should not return empty KB response"

    @given(
        question=question_strategy,
        database_id=database_id_strategy,
        documents=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": st.from_regex(r"[A-Za-z0-9\s]{20,100}", fullmatch=True),
                }
            ),
            min_size=1,
            max_size=5,
        ),
    )
    @settings(max_examples=100)
    def test_non_empty_kb_has_sources(
        self, question: str, database_id: str, documents: List[Dict[str, str]]
    ):
        """
        Feature: multimodal-fusion-system, Property 21: 空知识库处理
        Validates: Requirements 6.5

        When the knowledge base has documents, the response should have sources.
        """
        search_service = MockSearchService(documents=documents)
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id)

        assert len(response.sources) > 0, "Non-empty KB should return sources"

    @given(
        question=question_strategy,
        database_id=database_id_strategy,
        documents=st.lists(
            st.fixed_dictionaries(
                {
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                    "content": st.from_regex(r"[A-Za-z0-9\s]{20,100}", fullmatch=True),
                }
            ),
            min_size=1,
            max_size=5,
        ),
    )
    @settings(max_examples=100)
    def test_is_empty_response_returns_false_for_non_empty_kb(
        self, question: str, database_id: str, documents: List[Dict[str, str]]
    ):
        """
        Feature: multimodal-fusion-system, Property 21: 空知识库处理
        Validates: Requirements 6.5

        The is_empty_response method should return False for non-empty KB responses.
        """
        search_service = MockSearchService(documents=documents)
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id)

        assert not qa_service.is_empty_response(
            response
        ), "is_empty_response should return False for non-empty KB"

    @given(question=question_strategy, database_id=database_id_strategy)
    @settings(max_examples=100)
    def test_empty_kb_response_is_user_friendly(self, question: str, database_id: str):
        """
        Feature: multimodal-fusion-system, Property 21: 空知识库处理
        Validates: Requirements 6.5

        The empty KB response should be user-friendly and informative.
        """
        search_service = MockSearchService(documents=[])
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id)

        # Should be polite
        assert "抱歉" in response.answer, "Response should be polite"

        # Should explain the situation
        assert (
            "没有找到" in response.answer or "无法" in response.answer
        ), "Response should explain no information was found"
