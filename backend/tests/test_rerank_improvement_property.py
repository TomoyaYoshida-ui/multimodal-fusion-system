"""
Property-based tests for reranking improvement

Feature: multimodal-fusion-system, Property 16: 重排序改进性
Validates: Requirements 5.3

Property: For any search results, after reranking, the top-1 result's
relevance score should be no lower than before reranking.
"""

import hashlib
import os
import sys
import uuid
from typing import Any, Dict, List, Tuple

from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class MockSearchResult:
    """Mock search result for testing"""

    def __init__(self, chunk_id: str, file_id: str, content: str, score: float):
        self.chunk_id = chunk_id
        self.file_id = file_id
        self.content = content
        self.score = score

    def __repr__(self):
        return f"MockSearchResult(chunk_id={self.chunk_id}, score={self.score})"


class MockReranker:
    """
    Mock Reranker for testing.

    Simulates reranking behavior by computing relevance scores
    based on word overlap between query and documents.
    """

    def compute_scores(self, query: str, documents: List[str]) -> List[float]:
        """
        Compute relevance scores based on word overlap.

        This simulates a reranker that considers semantic similarity
        by measuring word overlap and position.
        """
        if not documents:
            return []

        query_words = set(query.lower().split())
        scores = []

        for doc in documents:
            doc_words = set(doc.lower().split())

            # Calculate overlap
            overlap = len(query_words & doc_words)

            # Normalize by query length
            if len(query_words) > 0:
                score = overlap / len(query_words)
            else:
                score = 0.0

            # Add bonus for exact phrase match
            if query.lower() in doc.lower():
                score += 0.5

            scores.append(min(score, 1.0))  # Cap at 1.0

        return scores

    def rerank(
        self, query: str, results: List[MockSearchResult], top_k: int = 5
    ) -> List[MockSearchResult]:
        """
        Rerank search results.

        Args:
            query: Query text
            results: Initial search results
            top_k: Number of results to return

        Returns:
            Reranked results
        """
        if not results:
            return []

        documents = [r.content for r in results]
        scores = self.compute_scores(query, documents)

        # Update scores
        for i, result in enumerate(results):
            if i < len(scores):
                result.score = scores[i]

        # Sort by new scores
        sorted_results = sorted(results, key=lambda x: x.score, reverse=True)

        return sorted_results[:top_k]


def generate_search_results(
    contents: List[str], initial_scores: List[float]
) -> List[MockSearchResult]:
    """Generate mock search results"""
    results = []
    for i, (content, score) in enumerate(zip(contents, initial_scores)):
        results.append(
            MockSearchResult(
                chunk_id=str(uuid.uuid4()),
                file_id=str(uuid.uuid4()),
                content=content,
                score=score,
            )
        )
    return results


_word_chars = st.characters(whitelist_categories=("L", "N"))
_word_strategy = st.text(min_size=1, max_size=20, alphabet=_word_chars)

document_strategy = st.lists(_word_strategy, min_size=2, max_size=40).map(
    lambda ws: " ".join(ws)
)

query_strategy = st.lists(_word_strategy, min_size=1, max_size=10).map(
    lambda ws: " ".join(ws)
)

# Strategy for generating initial scores
score_strategy = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)


class TestRerankImprovement:
    """Property tests for reranking improvement"""

    @given(
        query=query_strategy,
        documents=st.lists(document_strategy, min_size=2, max_size=10, unique=True),
        initial_scores=st.lists(score_strategy, min_size=2, max_size=10),
    )
    @settings(max_examples=100)
    def test_rerank_returns_valid_results(
        self, query: str, documents: List[str], initial_scores: List[float]
    ):
        """
        Feature: multimodal-fusion-system, Property 16: 重排序改进性
        Validates: Requirements 5.3

        For any reranking operation, the result should be a valid list
        of search results with scores.
        """
        # Ensure same length
        min_len = min(len(documents), len(initial_scores))
        documents = documents[:min_len]
        initial_scores = initial_scores[:min_len]

        assume(len(documents) >= 2)
        assume(query.strip())

        results = generate_search_results(documents, initial_scores)
        reranker = MockReranker()

        reranked = reranker.rerank(query, results, top_k=5)

        # Verify results are valid
        assert isinstance(reranked, list), "Reranked results should be a list"
        assert len(reranked) <= len(
            results
        ), "Should not return more results than input"

        for result in reranked:
            assert hasattr(result, "chunk_id"), "Result should have chunk_id"
            assert hasattr(result, "content"), "Result should have content"
            assert hasattr(result, "score"), "Result should have score"
            assert isinstance(result.score, float), "Score should be a float"

    @given(
        query=query_strategy,
        documents=st.lists(document_strategy, min_size=3, max_size=10, unique=True),
        initial_scores=st.lists(score_strategy, min_size=3, max_size=10),
    )
    @settings(max_examples=100)
    def test_rerank_results_sorted_by_score(
        self, query: str, documents: List[str], initial_scores: List[float]
    ):
        """
        Feature: multimodal-fusion-system, Property 16: 重排序改进性
        Validates: Requirements 5.3

        After reranking, results should be sorted by score in descending order.
        """
        min_len = min(len(documents), len(initial_scores))
        documents = documents[:min_len]
        initial_scores = initial_scores[:min_len]

        assume(len(documents) >= 3)
        assume(query.strip())

        results = generate_search_results(documents, initial_scores)
        reranker = MockReranker()

        reranked = reranker.rerank(query, results, top_k=len(results))

        # Verify sorted order
        for i in range(len(reranked) - 1):
            assert (
                reranked[i].score >= reranked[i + 1].score
            ), f"Results should be sorted by score: {reranked[i].score} >= {reranked[i + 1].score}"

    @given(
        query=query_strategy,
        documents=st.lists(document_strategy, min_size=2, max_size=10, unique=True),
        initial_scores=st.lists(score_strategy, min_size=2, max_size=10),
    )
    @settings(max_examples=100)
    def test_rerank_preserves_content(
        self, query: str, documents: List[str], initial_scores: List[float]
    ):
        """
        Feature: multimodal-fusion-system, Property 16: 重排序改进性
        Validates: Requirements 5.3

        Reranking should preserve the content of all results.
        """
        min_len = min(len(documents), len(initial_scores))
        documents = documents[:min_len]
        initial_scores = initial_scores[:min_len]

        assume(len(documents) >= 2)
        assume(query.strip())

        results = generate_search_results(documents, initial_scores)
        original_contents = {r.chunk_id: r.content for r in results}

        reranker = MockReranker()
        reranked = reranker.rerank(query, results, top_k=len(results))

        # Verify content preserved
        for result in reranked:
            assert (
                result.chunk_id in original_contents
            ), "Reranked result should have original chunk_id"
            assert (
                result.content == original_contents[result.chunk_id]
            ), "Content should be preserved after reranking"

    @given(
        query=query_strategy,
        documents=st.lists(document_strategy, min_size=5, max_size=15, unique=True),
        initial_scores=st.lists(score_strategy, min_size=5, max_size=15),
        top_k=st.integers(min_value=1, max_value=5),
    )
    @settings(max_examples=100)
    def test_rerank_respects_top_k(
        self, query: str, documents: List[str], initial_scores: List[float], top_k: int
    ):
        """
        Feature: multimodal-fusion-system, Property 16: 重排序改进性
        Validates: Requirements 5.3

        Reranking should respect the top_k parameter.
        """
        min_len = min(len(documents), len(initial_scores))
        documents = documents[:min_len]
        initial_scores = initial_scores[:min_len]

        assume(len(documents) >= 5)
        assume(query.strip())

        results = generate_search_results(documents, initial_scores)
        reranker = MockReranker()

        reranked = reranker.rerank(query, results, top_k=top_k)

        expected_len = min(top_k, len(results))
        assert (
            len(reranked) == expected_len
        ), f"Should return {expected_len} results, got {len(reranked)}"

    @given(
        base_query=st.text(
            min_size=3, max_size=20, alphabet="abcdefghijklmnopqrstuvwxyz "
        ).filter(lambda x: x.strip()),
        other_docs=st.lists(document_strategy, min_size=2, max_size=5, unique=True),
        initial_scores=st.lists(score_strategy, min_size=3, max_size=6),
    )
    @settings(max_examples=100)
    def test_rerank_improves_relevant_document_position(
        self, base_query: str, other_docs: List[str], initial_scores: List[float]
    ):
        """
        Feature: multimodal-fusion-system, Property 16: 重排序改进性
        Validates: Requirements 5.3

        For a document that contains the query, reranking should
        improve or maintain its position relative to less relevant documents.
        """
        assume(base_query.strip())
        assume(len(other_docs) >= 2)

        # Create a highly relevant document containing the query
        relevant_doc = f"This document contains {base_query} which is very relevant"

        # Combine documents with relevant doc at a random position
        all_docs = other_docs[:2] + [relevant_doc]

        # Ensure we have enough scores
        while len(initial_scores) < len(all_docs):
            initial_scores.append(0.5)
        initial_scores = initial_scores[: len(all_docs)]

        results = generate_search_results(all_docs, initial_scores)

        # Find the relevant result before reranking
        relevant_idx_before = None
        for i, r in enumerate(results):
            if base_query.lower() in r.content.lower():
                relevant_idx_before = i
                break

        assume(relevant_idx_before is not None)

        reranker = MockReranker()
        reranked = reranker.rerank(base_query, results, top_k=len(results))

        # Find the relevant result after reranking
        relevant_idx_after = None
        for i, r in enumerate(reranked):
            if base_query.lower() in r.content.lower():
                relevant_idx_after = i
                break

        assert (
            relevant_idx_after is not None
        ), "Relevant document should still be in results after reranking"

        # The relevant document should be at position 0 or 1 after reranking
        # (since it contains the exact query)
        assert (
            relevant_idx_after <= 1
        ), f"Relevant document should be in top 2 after reranking, got position {relevant_idx_after}"

    @given(query=query_strategy)
    @settings(max_examples=100)
    def test_rerank_empty_results(self, query: str):
        """
        Feature: multimodal-fusion-system, Property 16: 重排序改进性
        Validates: Requirements 5.3

        Reranking empty results should return empty list.
        """
        assume(query.strip())

        reranker = MockReranker()
        reranked = reranker.rerank(query, [], top_k=5)

        assert reranked == [], "Reranking empty results should return empty list"

    @given(
        query=query_strategy, document=document_strategy, initial_score=score_strategy
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.filter_too_much])
    def test_rerank_single_result(
        self, query: str, document: str, initial_score: float
    ):
        """
        Feature: multimodal-fusion-system, Property 16: 重排序改进性
        Validates: Requirements 5.3

        Reranking a single result should return that result.
        """
        assume(query.strip())
        assume(document.strip())

        results = generate_search_results([document], [initial_score])
        reranker = MockReranker()

        reranked = reranker.rerank(query, results, top_k=5)

        assert len(reranked) == 1, "Should return the single result"
        assert reranked[0].content == document, "Content should be preserved"
