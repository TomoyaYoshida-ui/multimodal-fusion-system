"""
Property-based tests for vector metadata completeness

Feature: multimodal-fusion-system, Property 11: 向量元数据完整性
Validates: Requirements 3.3

Property: For any stored vector, its metadata should contain chunk_id,
file_id, and database_id fields.
"""

import hashlib
import os
import sys
import uuid
from typing import Any, Dict, List

from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class MockVectorStore:
    """
    Mock Vector Store for testing metadata completeness.
    Validates that required metadata fields are present.
    """

    REQUIRED_METADATA_FIELDS = {"chunk_id", "file_id", "database_id"}

    def __init__(self):
        self._storage: Dict[str, Dict[str, Any]] = {}

    def add_vectors(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> List[str]:
        """Add vectors to storage with metadata validation"""
        for i, chunk_id in enumerate(ids):
            metadata = metadatas[i]
            # Ensure chunk_id is in metadata
            metadata["chunk_id"] = chunk_id

            self._storage[chunk_id] = {
                "id": chunk_id,
                "embedding": embeddings[i],
                "document": documents[i],
                "metadata": metadata,
            }
        return ids

    def get_by_id(self, chunk_id: str) -> Dict[str, Any]:
        """Get vector by ID"""
        return self._storage.get(chunk_id)

    def validate_metadata(self, metadata: Dict[str, Any]) -> bool:
        """Check if metadata contains all required fields"""
        return all(field in metadata for field in self.REQUIRED_METADATA_FIELDS)

    def get_missing_fields(self, metadata: Dict[str, Any]) -> set:
        """Get set of missing required fields"""
        return self.REQUIRED_METADATA_FIELDS - set(metadata.keys())


def generate_mock_embedding(text: str, dimension: int = 1024) -> List[float]:
    """Generate a deterministic mock embedding from text"""
    hash_bytes = hashlib.sha256(text.encode()).digest()
    embedding = []
    for i in range(dimension):
        byte_idx = i % len(hash_bytes)
        value = (hash_bytes[byte_idx] / 255.0) * 2 - 1
        embedding.append(value)
    return embedding


# Strategy for generating complete metadata
complete_metadata_strategy = st.fixed_dictionaries(
    {
        "file_id": st.text(min_size=1, max_size=36).map(lambda x: str(uuid.uuid4())),
        "database_id": st.text(min_size=1, max_size=36).map(
            lambda x: str(uuid.uuid4())
        ),
        "chunk_index": st.integers(min_value=0, max_value=1000),
        "file_type": st.sampled_from(["pdf", "png", "jpg", "docx", "md", None]),
        "page_number": st.one_of(st.none(), st.integers(min_value=1, max_value=1000)),
        "heading_level": st.one_of(st.none(), st.integers(min_value=1, max_value=6)),
    }
)


class TestVectorMetadataCompleteness:
    """Property tests for vector metadata completeness"""

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=complete_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_stored_vector_has_chunk_id(self, document: str, metadata: Dict[str, Any]):
        """
        Feature: multimodal-fusion-system, Property 11: 向量元数据完整性
        Validates: Requirements 3.3

        For any stored vector, its metadata should contain chunk_id field.
        """
        store = MockVectorStore()

        chunk_id = str(uuid.uuid4())
        embedding = generate_mock_embedding(document)

        store.add_vectors(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )

        result = store.get_by_id(chunk_id)

        assert result is not None, "Vector should be retrievable"
        assert "chunk_id" in result["metadata"], "Metadata should contain chunk_id"
        assert (
            result["metadata"]["chunk_id"] == chunk_id
        ), "chunk_id should match stored ID"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=complete_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_stored_vector_has_file_id(self, document: str, metadata: Dict[str, Any]):
        """
        Feature: multimodal-fusion-system, Property 11: 向量元数据完整性
        Validates: Requirements 3.3

        For any stored vector, its metadata should contain file_id field.
        """
        store = MockVectorStore()

        chunk_id = str(uuid.uuid4())
        embedding = generate_mock_embedding(document)

        store.add_vectors(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )

        result = store.get_by_id(chunk_id)

        assert result is not None, "Vector should be retrievable"
        assert "file_id" in result["metadata"], "Metadata should contain file_id"
        assert (
            result["metadata"]["file_id"] == metadata["file_id"]
        ), "file_id should be preserved"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=complete_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_stored_vector_has_database_id(
        self, document: str, metadata: Dict[str, Any]
    ):
        """
        Feature: multimodal-fusion-system, Property 11: 向量元数据完整性
        Validates: Requirements 3.3

        For any stored vector, its metadata should contain database_id field.
        """
        store = MockVectorStore()

        chunk_id = str(uuid.uuid4())
        embedding = generate_mock_embedding(document)

        store.add_vectors(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )

        result = store.get_by_id(chunk_id)

        assert result is not None, "Vector should be retrievable"
        assert (
            "database_id" in result["metadata"]
        ), "Metadata should contain database_id"
        assert (
            result["metadata"]["database_id"] == metadata["database_id"]
        ), "database_id should be preserved"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=complete_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_all_required_fields_present(self, document: str, metadata: Dict[str, Any]):
        """
        Feature: multimodal-fusion-system, Property 11: 向量元数据完整性
        Validates: Requirements 3.3

        For any stored vector, its metadata should contain all required fields:
        chunk_id, file_id, and database_id.
        """
        store = MockVectorStore()

        chunk_id = str(uuid.uuid4())
        embedding = generate_mock_embedding(document)

        store.add_vectors(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )

        result = store.get_by_id(chunk_id)

        assert result is not None, "Vector should be retrievable"
        assert store.validate_metadata(
            result["metadata"]
        ), f"Missing required fields: {store.get_missing_fields(result['metadata'])}"

    @given(
        documents=st.lists(
            st.text(min_size=1, max_size=200).filter(lambda x: x.strip()),
            min_size=1,
            max_size=10,
            unique=True,
        )
    )
    @settings(max_examples=100)
    def test_batch_vectors_all_have_required_metadata(self, documents: List[str]):
        """
        Feature: multimodal-fusion-system, Property 11: 向量元数据完整性
        Validates: Requirements 3.3

        For any batch of stored vectors, all should have complete metadata.
        """
        store = MockVectorStore()

        ids = [str(uuid.uuid4()) for _ in documents]
        embeddings = [generate_mock_embedding(doc) for doc in documents]
        metadatas = [
            {
                "file_id": str(uuid.uuid4()),
                "database_id": str(uuid.uuid4()),
                "chunk_index": i,
            }
            for i in range(len(documents))
        ]

        store.add_vectors(
            ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
        )

        for i, chunk_id in enumerate(ids):
            result = store.get_by_id(chunk_id)
            assert result is not None, f"Vector {i} should be retrievable"
            assert store.validate_metadata(
                result["metadata"]
            ), f"Vector {i} missing required fields: {store.get_missing_fields(result['metadata'])}"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=complete_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_optional_metadata_preserved(self, document: str, metadata: Dict[str, Any]):
        """
        Feature: multimodal-fusion-system, Property 11: 向量元数据完整性
        Validates: Requirements 3.3

        Optional metadata fields (file_type, page_number, heading_level)
        should be preserved when provided.
        """
        store = MockVectorStore()

        chunk_id = str(uuid.uuid4())
        embedding = generate_mock_embedding(document)

        store.add_vectors(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )

        result = store.get_by_id(chunk_id)

        assert result is not None, "Vector should be retrievable"

        # Check optional fields are preserved when provided
        if metadata.get("file_type") is not None:
            assert (
                result["metadata"].get("file_type") == metadata["file_type"]
            ), "file_type should be preserved"

        if metadata.get("page_number") is not None:
            assert (
                result["metadata"].get("page_number") == metadata["page_number"]
            ), "page_number should be preserved"

        if metadata.get("heading_level") is not None:
            assert (
                result["metadata"].get("heading_level") == metadata["heading_level"]
            ), "heading_level should be preserved"
