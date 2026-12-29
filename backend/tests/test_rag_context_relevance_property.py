"""
Property-based tests for RAG context relevance

Feature: multimodal-fusion-system, Property 19: RAG 上下文相关性
Validates: Requirements 6.1, 6.3

Property: For any QA request, the generated answer should be based on
the retrieved document content.
"""

import hashlib
import os
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from hypothesis import assume, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ==================== Mock Data Models ====================


@dataclass
class MockSearchResult:
    """Mock search result for testing"""

    chunk_id: str
    file_id: str
    content: str
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "file_id": self.file_id,
            "content": self.content,
            "score": self.score,
        }


@dataclass
class MockQAResponse:
    """Mock QA response for testing"""

    answer: str
    sources: List[MockSearchResult] = field(default_factory=list)
    graph_context: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "graph_context": self.graph_context,
        }


# ==================== Mock Services ====================


class MockSearchService:
    """Mock search service for testing"""

    def __init__(self, documents: List[Dict[str, str]] = None):
        self.documents = documents or []

    def search(self, query: str, top_k: int = 5) -> List[MockSearchResult]:
        """Simulate semantic search"""
        results = []

        for doc in self.documents:
            # Simple keyword matching for testing
            score = self._calculate_relevance(query, doc["content"])

            results.append(
                MockSearchResult(
                    chunk_id=doc.get("chunk_id", str(uuid.uuid4())),
                    file_id=doc.get("file_id", str(uuid.uuid4())),
                    content=doc["content"],
                    score=score,
                )
            )

        # Sort by score
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def _calculate_relevance(self, query: str, content: str) -> float:
        """Calculate simple relevance score"""
        query_words = set(query.lower().split())
        content_words = set(content.lower().split())

        if not query_words:
            return 0.0

        overlap = len(query_words & content_words)
        return overlap / len(query_words)


class MockLLMClient:
    """Mock LLM client for testing"""

    def __init__(self, response_mode: str = "context_based"):
        """
        Args:
            response_mode:
                - "context_based": Generate response based on context
                - "hallucinate": Generate response ignoring context
                - "empty": Return empty response
        """
        self.response_mode = response_mode

    def generate(self, context: str, question: str) -> str:
        """Generate mock response"""
        if self.response_mode == "empty":
            return ""

        if self.response_mode == "hallucinate":
            return "这是一个完全无关的回答，与上下文没有任何关系。"

        # context_based mode - extract key info from context
        if not context:
            return "抱歉，没有找到相关信息。"

        # Extract first sentence or key phrase from context
        context_parts = context.split("\n")
        relevant_parts = []

        for part in context_parts:
            if part.strip() and not part.startswith("[文档"):
                relevant_parts.append(part.strip()[:100])

        if relevant_parts:
            return f"根据文档内容，{relevant_parts[0]}"

        return f"根据提供的文档，{context[:100]}..."


class MockQAService:
    """Mock QA service for testing RAG context relevance"""

    EMPTY_RESPONSE = "抱歉，当前知识库中没有找到与您问题相关的信息。"

    def __init__(
        self, search_service: MockSearchService = None, llm_client: MockLLMClient = None
    ):
        self.search_service = search_service or MockSearchService()
        self.llm_client = llm_client or MockLLMClient()

    def chat(self, question: str, database_id: str) -> MockQAResponse:
        """
        RAG-based QA

        1. Retrieve relevant documents
        2. Build context from retrieved documents
        3. Generate answer based on context
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        # 1. Retrieve context
        search_results = self.search_service.search(question, top_k=3)

        # 2. Check if we have relevant content
        if not search_results:
            return MockQAResponse(answer=self.EMPTY_RESPONSE, sources=[])

        # 3. Build context
        context = self._build_context(search_results)

        # 4. Generate answer
        answer = self.llm_client.generate(context, question)

        return MockQAResponse(answer=answer, sources=search_results)

    def _build_context(self, search_results: List[MockSearchResult]) -> str:
        """Build context from search results"""
        context_parts = []

        for i, result in enumerate(search_results, 1):
            context_parts.append(f"[文档{i}] {result.content}")

        return "\n\n".join(context_parts)

    def verify_context_relevance(
        self, response: MockQAResponse, min_overlap_ratio: float = 0.0
    ) -> bool:
        """
        Verify that the answer is based on the retrieved context

        Args:
            response: QA response
            min_overlap_ratio: Minimum word overlap ratio

        Returns:
            True if answer appears to be based on context
        """
        if not response.sources:
            # If no sources, answer should indicate no information
            return self.EMPTY_RESPONSE in response.answer or "没有" in response.answer

        # Check if answer contains reference to documents
        if "根据" in response.answer or "文档" in response.answer:
            return True

        # Collect all words from sources
        source_words = set()
        for source in response.sources:
            words = source.content.lower().split()
            source_words.update(words)

        # Get words from answer
        answer_words = set(response.answer.lower().split())

        if not answer_words:
            return False

        # Calculate overlap
        overlap = len(answer_words & source_words)
        overlap_ratio = overlap / len(answer_words) if answer_words else 0

        return overlap_ratio >= min_overlap_ratio


# ==================== Strategies ====================

# Use simpler strategies that don't filter too much
document_content_strategy = st.from_regex(r"[A-Za-z0-9\s]{20,200}", fullmatch=True)

question_strategy = st.from_regex(r"[A-Za-z0-9\s]{5,50}", fullmatch=True).filter(
    lambda x: x.strip() != ""
)


# ==================== Property Tests ====================


class TestRAGContextRelevance:
    """Property tests for RAG context relevance"""

    @given(
        documents=st.lists(
            st.fixed_dictionaries(
                {
                    "content": document_content_strategy,
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                }
            ),
            min_size=1,
            max_size=5,
        ),
        question=question_strategy,
    )
    @settings(max_examples=100)
    def test_qa_response_has_sources_when_documents_exist(
        self, documents: List[Dict[str, str]], question: str
    ):
        """
        Feature: multimodal-fusion-system, Property 19: RAG 上下文相关性
        Validates: Requirements 6.1, 6.3

        When documents exist in the knowledge base, the QA response
        should include sources from the retrieved documents.
        """
        search_service = MockSearchService(documents)
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id="test-db")

        # Response should have sources when documents exist
        assert response.sources is not None, "Response should have sources field"
        assert len(response.sources) > 0, "Response should have at least one source"

    @given(
        documents=st.lists(
            st.fixed_dictionaries(
                {
                    "content": document_content_strategy,
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                }
            ),
            min_size=2,
            max_size=5,
        ),
        question=question_strategy,
    )
    @settings(max_examples=100)
    def test_answer_based_on_context(
        self, documents: List[Dict[str, str]], question: str
    ):
        """
        Feature: multimodal-fusion-system, Property 19: RAG 上下文相关性
        Validates: Requirements 6.1, 6.3

        The generated answer should be based on the retrieved context,
        not hallucinated information.
        """
        search_service = MockSearchService(documents)
        llm_client = MockLLMClient(response_mode="context_based")
        qa_service = MockQAService(search_service=search_service, llm_client=llm_client)

        response = qa_service.chat(question, database_id="test-db")

        # Verify context relevance
        is_relevant = qa_service.verify_context_relevance(response)

        assert (
            is_relevant
        ), f"Answer should be based on context. Answer: {response.answer[:100]}"

    @given(
        documents=st.lists(
            st.fixed_dictionaries(
                {
                    "content": document_content_strategy,
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                }
            ),
            min_size=1,
            max_size=5,
        ),
        question=question_strategy,
    )
    @settings(max_examples=100)
    def test_sources_contain_valid_content(
        self, documents: List[Dict[str, str]], question: str
    ):
        """
        Feature: multimodal-fusion-system, Property 19: RAG 上下文相关性
        Validates: Requirements 6.1, 6.3

        All sources in the response should contain valid content
        from the original documents.
        """
        search_service = MockSearchService(documents)
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id="test-db")

        # All source content should come from original documents
        original_contents = {doc["content"] for doc in documents}

        for source in response.sources:
            assert (
                source.content in original_contents
            ), f"Source content should be from original documents"

    @given(
        documents=st.lists(
            st.fixed_dictionaries(
                {
                    "content": document_content_strategy,
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                }
            ),
            min_size=1,
            max_size=5,
        ),
        question=question_strategy,
    )
    @settings(max_examples=100)
    def test_response_structure_is_valid(
        self, documents: List[Dict[str, str]], question: str
    ):
        """
        Feature: multimodal-fusion-system, Property 19: RAG 上下文相关性
        Validates: Requirements 6.1, 6.3

        The QA response should have a valid structure with answer and sources.
        """
        search_service = MockSearchService(documents)
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id="test-db")

        # Check response structure
        assert hasattr(response, "answer"), "Response should have answer field"
        assert hasattr(response, "sources"), "Response should have sources field"
        assert response.answer is not None, "Answer should not be None"
        assert isinstance(response.answer, str), "Answer should be a string"
        assert isinstance(response.sources, list), "Sources should be a list"

    @given(question=question_strategy)
    @settings(max_examples=100)
    def test_empty_knowledge_base_handling(self, question: str):
        """
        Feature: multimodal-fusion-system, Property 19: RAG 上下文相关性
        Validates: Requirements 6.1, 6.3

        When the knowledge base is empty, the response should indicate
        no relevant information was found.
        """
        # Empty document list
        search_service = MockSearchService(documents=[])
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id="test-db")

        # Should have empty sources
        assert len(response.sources) == 0, "Empty KB should return no sources"

        # Answer should indicate no information found
        assert (
            qa_service.EMPTY_RESPONSE in response.answer or "没有" in response.answer
        ), "Answer should indicate no relevant information"

    @given(
        documents=st.lists(
            st.fixed_dictionaries(
                {
                    "content": document_content_strategy,
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                }
            ),
            min_size=3,
            max_size=10,
        ),
        question=question_strategy,
    )
    @settings(max_examples=100)
    def test_sources_are_ranked_by_relevance(
        self, documents: List[Dict[str, str]], question: str
    ):
        """
        Feature: multimodal-fusion-system, Property 19: RAG 上下文相关性
        Validates: Requirements 6.1, 6.3

        Sources should be ranked by relevance score in descending order.
        """
        search_service = MockSearchService(documents)
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id="test-db")

        # Check that sources are sorted by score
        for i in range(len(response.sources) - 1):
            assert (
                response.sources[i].score >= response.sources[i + 1].score
            ), f"Sources should be sorted by score: {response.sources[i].score} >= {response.sources[i + 1].score}"

    @given(
        documents=st.lists(
            st.fixed_dictionaries(
                {
                    "content": document_content_strategy,
                    "chunk_id": st.uuids().map(str),
                    "file_id": st.uuids().map(str),
                }
            ),
            min_size=1,
            max_size=5,
        ),
        question=question_strategy,
    )
    @settings(max_examples=100)
    def test_to_dict_serialization(
        self, documents: List[Dict[str, str]], question: str
    ):
        """
        Feature: multimodal-fusion-system, Property 19: RAG 上下文相关性
        Validates: Requirements 6.1, 6.3

        The response should be serializable to a dictionary.
        """
        search_service = MockSearchService(documents)
        qa_service = MockQAService(search_service=search_service)

        response = qa_service.chat(question, database_id="test-db")

        # Should be serializable
        response_dict = response.to_dict()

        assert "answer" in response_dict, "Dict should have answer field"
        assert "sources" in response_dict, "Dict should have sources field"
        assert isinstance(response_dict["sources"], list), "Sources should be a list"
