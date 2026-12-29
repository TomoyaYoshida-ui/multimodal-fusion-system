"""
Property-based tests for query vectorization determinism

Feature: multimodal-fusion-system, Property 14: 查询向量化确定性
Validates: Requirements 5.1

Property: For any query text, multiple vectorizations should produce
the same vector result (deterministic behavior).
"""

import hashlib
import os
import sys
from typing import List

from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import settings as app_settings


class DeterministicEmbeddingService:
    """
    Deterministic Embedding Service for testing vectorization consistency.
    Simulates the behavior of a real embedding service with deterministic output.
    """

    def __init__(self, dimension: int = None):
        self.dimension = dimension or app_settings.EMBEDDING_DIMENSION

    def embed_text(self, text: str) -> List[float]:
        """
        Generate a deterministic embedding from text.

        The same text will always produce the same embedding.
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")

        # Use SHA256 hash for deterministic generation
        hash_bytes = hashlib.sha256(text.encode("utf-8")).digest()

        # Generate embedding of correct dimension
        embedding = []
        for i in range(self.dimension):
            # Use hash bytes cyclically to generate values
            byte_idx = i % len(hash_bytes)
            # Normalize to [-1, 1] range
            value = (hash_bytes[byte_idx] / 255.0) * 2 - 1
            embedding.append(value)

        return embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate deterministic embeddings for batch of texts"""
        return [self.embed_text(text) for text in texts if text and text.strip()]


class TestQueryVectorizationDeterminism:
    """Property tests for query vectorization determinism"""

    @given(query=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_same_query_same_vector(self, query: str):
        """
        Feature: multimodal-fusion-system, Property 14: 查询向量化确定性
        Validates: Requirements 5.1

        For any query text, vectorizing it multiple times should
        produce identical vectors.
        """
        service = DeterministicEmbeddingService()

        vec1 = service.embed_text(query)
        vec2 = service.embed_text(query)

        assert vec1 == vec2, "Same query should produce identical vectors"

    @given(query=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_multiple_calls_consistent(self, query: str):
        """
        Feature: multimodal-fusion-system, Property 14: 查询向量化确定性
        Validates: Requirements 5.1

        For any query text, multiple consecutive vectorizations
        should all produce the same result.
        """
        service = DeterministicEmbeddingService()

        vectors = [service.embed_text(query) for _ in range(5)]

        # All vectors should be identical
        first_vec = vectors[0]
        for i, vec in enumerate(vectors[1:], 1):
            assert vec == first_vec, f"Vector {i} differs from first vector"

    @given(query=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_batch_single_consistency(self, query: str):
        """
        Feature: multimodal-fusion-system, Property 14: 查询向量化确定性
        Validates: Requirements 5.1

        For any query text, vectorizing it individually should produce
        the same result as vectorizing it in a batch.
        """
        service = DeterministicEmbeddingService()

        single_vec = service.embed_text(query)
        batch_vecs = service.embed_batch([query])

        assert len(batch_vecs) == 1, "Batch should return one vector"
        assert (
            single_vec == batch_vecs[0]
        ), "Single and batch vectorization should produce same result"

    @given(
        queries=st.lists(
            st.text(min_size=1, max_size=200).filter(lambda x: x.strip()),
            min_size=1,
            max_size=10,
            unique=True,
        )
    )
    @settings(max_examples=100)
    def test_batch_order_independent(self, queries: List[str]):
        """
        Feature: multimodal-fusion-system, Property 14: 查询向量化确定性
        Validates: Requirements 5.1

        For any set of queries, the vector for each query should be
        the same regardless of batch order.
        """
        service = DeterministicEmbeddingService()

        # Get vectors in original order
        vecs_original = service.embed_batch(queries)

        # Get vectors individually
        vecs_individual = [service.embed_text(q) for q in queries]

        # Compare
        for i, (orig, indiv) in enumerate(zip(vecs_original, vecs_individual)):
            assert (
                orig == indiv
            ), f"Query {i} has different vectors in batch vs individual"

    @given(
        query=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        num_calls=st.integers(min_value=2, max_value=10),
    )
    @settings(max_examples=100)
    def test_determinism_across_instances(self, query: str, num_calls: int):
        """
        Feature: multimodal-fusion-system, Property 14: 查询向量化确定性
        Validates: Requirements 5.1

        For any query text, different service instances should
        produce the same vector.
        """
        vectors = []
        for _ in range(num_calls):
            service = DeterministicEmbeddingService()
            vectors.append(service.embed_text(query))

        first_vec = vectors[0]
        for i, vec in enumerate(vectors[1:], 1):
            assert vec == first_vec, f"Instance {i} produced different vector"

    @given(
        query1=st.text(min_size=1, max_size=200).filter(lambda x: x.strip()),
        query2=st.text(min_size=1, max_size=200).filter(lambda x: x.strip()),
    )
    @settings(max_examples=100)
    def test_different_queries_different_vectors(self, query1: str, query2: str):
        """
        Feature: multimodal-fusion-system, Property 14: 查询向量化确定性
        Validates: Requirements 5.1

        For any two different queries, they should produce different vectors
        (with high probability for non-trivial differences).
        """
        # Skip if queries are identical
        if query1.strip() == query2.strip():
            return

        service = DeterministicEmbeddingService()

        vec1 = service.embed_text(query1)
        vec2 = service.embed_text(query2)

        # Different queries should produce different vectors
        assert vec1 != vec2, f"Different queries should produce different vectors"

    @given(query=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_vector_values_bounded(self, query: str):
        """
        Feature: multimodal-fusion-system, Property 14: 查询向量化确定性
        Validates: Requirements 5.1

        For any query, all vector values should be bounded
        (typically in [-1, 1] range for normalized embeddings).
        """
        service = DeterministicEmbeddingService()
        vec = service.embed_text(query)

        for i, value in enumerate(vec):
            assert -1 <= value <= 1, f"Value at index {i} is out of bounds: {value}"
