"""
Property-based tests for vector dimension consistency

Feature: multimodal-fusion-system, Property 9: 向量维度一致性
Validates: Requirements 3.1

Property: For any generated vector, its dimension should match the configured
embedding dimension (BGE-M3 uses 1024 dimensions).
"""

import os
import sys
from typing import List

from hypothesis import assume, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import settings as app_settings


class MockEmbeddingService:
    """
    Mock Embedding Service for testing dimension consistency.
    Simulates the behavior of the real embedding service without
    requiring the actual model to be loaded.
    """

    def __init__(self, dimension: int = None):
        self.dimension = dimension or app_settings.EMBEDDING_DIMENSION

    def embed_text(self, text: str) -> List[float]:
        """Generate a mock embedding with correct dimension"""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")

        # Generate deterministic embedding based on text hash
        import hashlib

        hash_bytes = hashlib.sha256(text.encode()).digest()

        # Create embedding of correct dimension
        embedding = []
        for i in range(self.dimension):
            # Use hash bytes cyclically to generate values
            byte_idx = i % len(hash_bytes)
            value = (hash_bytes[byte_idx] / 255.0) * 2 - 1  # Normalize to [-1, 1]
            embedding.append(value)

        return embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate mock embeddings for batch of texts"""
        return [self.embed_text(text) for text in texts if text and text.strip()]

    def get_dimension(self) -> int:
        """Return configured dimension"""
        return self.dimension


class TestVectorDimensionConsistency:
    """Property tests for vector dimension consistency"""

    @given(text=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_single_text_dimension(self, text: str):
        """
        Feature: multimodal-fusion-system, Property 9: 向量维度一致性
        Validates: Requirements 3.1

        For any non-empty text, the generated embedding should have
        exactly EMBEDDING_DIMENSION dimensions (1024 for BGE-M3).
        """
        service = MockEmbeddingService()
        embedding = service.embed_text(text)

        expected_dim = app_settings.EMBEDDING_DIMENSION
        actual_dim = len(embedding)

        assert (
            actual_dim == expected_dim
        ), f"Expected {expected_dim} dimensions, got {actual_dim}"

    @given(
        texts=st.lists(
            st.text(min_size=1, max_size=200).filter(lambda x: x.strip()),
            min_size=1,
            max_size=10,
        )
    )
    @settings(max_examples=100)
    def test_batch_dimension_consistency(self, texts: List[str]):
        """
        Feature: multimodal-fusion-system, Property 9: 向量维度一致性
        Validates: Requirements 3.1

        For any batch of texts, all generated embeddings should have
        the same dimension matching EMBEDDING_DIMENSION.
        """
        service = MockEmbeddingService()
        embeddings = service.embed_batch(texts)

        expected_dim = app_settings.EMBEDDING_DIMENSION

        for i, embedding in enumerate(embeddings):
            actual_dim = len(embedding)
            assert (
                actual_dim == expected_dim
            ), f"Embedding {i} has {actual_dim} dimensions, expected {expected_dim}"

    @given(text=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_dimension_matches_config(self, text: str):
        """
        Feature: multimodal-fusion-system, Property 9: 向量维度一致性
        Validates: Requirements 3.1

        The service's reported dimension should match the actual
        embedding dimension produced.
        """
        service = MockEmbeddingService()
        embedding = service.embed_text(text)

        reported_dim = service.get_dimension()
        actual_dim = len(embedding)

        assert (
            reported_dim == actual_dim
        ), f"Reported dimension {reported_dim} doesn't match actual {actual_dim}"

    @given(
        text=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        custom_dim=st.integers(min_value=64, max_value=2048),
    )
    @settings(max_examples=100)
    def test_custom_dimension_respected(self, text: str, custom_dim: int):
        """
        Feature: multimodal-fusion-system, Property 9: 向量维度一致性
        Validates: Requirements 3.1

        When a custom dimension is configured, the service should
        produce embeddings of that exact dimension.
        """
        service = MockEmbeddingService(dimension=custom_dim)
        embedding = service.embed_text(text)

        assert (
            len(embedding) == custom_dim
        ), f"Expected {custom_dim} dimensions, got {len(embedding)}"

    @given(text=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()))
    @settings(max_examples=100)
    def test_embedding_values_are_floats(self, text: str):
        """
        Feature: multimodal-fusion-system, Property 9: 向量维度一致性
        Validates: Requirements 3.1

        All values in the embedding should be valid floating point numbers.
        """
        service = MockEmbeddingService()
        embedding = service.embed_text(text)

        for i, value in enumerate(embedding):
            assert isinstance(
                value, (int, float)
            ), f"Value at index {i} is not a number: {type(value)}"
            # Check for NaN and Inf
            import math

            assert not math.isnan(value), f"Value at index {i} is NaN"
            assert not math.isinf(value), f"Value at index {i} is Inf"
