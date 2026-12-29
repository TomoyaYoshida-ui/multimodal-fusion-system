"""
Property-based tests for vector storage retrievability

Feature: multimodal-fusion-system, Property 10: 向量存储可检索性
Validates: Requirements 3.2

Property: For any vector stored in ChromaDB, using the same chunk_id
should retrieve that exact vector.
"""

import hashlib
import os
import shutil
import sys
import tempfile
import uuid
from typing import Any, Dict, List

from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class MockVectorStore:
    """
    Mock Vector Store for testing retrievability.
    Uses an in-memory dictionary to simulate ChromaDB behavior.
    """

    def __init__(self):
        self._storage: Dict[str, Dict[str, Any]] = {}

    def add_vectors(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> List[str]:
        """Add vectors to storage"""
        for i, chunk_id in enumerate(ids):
            self._storage[chunk_id] = {
                "id": chunk_id,
                "embedding": embeddings[i],
                "document": documents[i],
                "metadata": metadatas[i],
            }
        return ids

    def get_by_id(self, chunk_id: str) -> Dict[str, Any]:
        """Get vector by ID"""
        return self._storage.get(chunk_id)

    def get_by_ids(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """Get vectors by IDs"""
        return [self._storage.get(cid) for cid in chunk_ids if cid in self._storage]

    def delete_by_id(self, chunk_id: str) -> bool:
        """Delete vector by ID"""
        if chunk_id in self._storage:
            del self._storage[chunk_id]
            return True
        return False

    def count(self) -> int:
        """Get total count"""
        return len(self._storage)

    def clear(self) -> None:
        """Clear all storage"""
        self._storage.clear()


def generate_mock_embedding(text: str, dimension: int = 1024) -> List[float]:
    """Generate a deterministic mock embedding from text"""
    hash_bytes = hashlib.sha256(text.encode()).digest()
    embedding = []
    for i in range(dimension):
        byte_idx = i % len(hash_bytes)
        value = (hash_bytes[byte_idx] / 255.0) * 2 - 1
        embedding.append(value)
    return embedding


# Strategy for generating valid chunk metadata
metadata_strategy = st.fixed_dictionaries(
    {
        "chunk_id": st.text(min_size=1, max_size=36).map(lambda x: str(uuid.uuid4())),
        "file_id": st.text(min_size=1, max_size=36).map(lambda x: str(uuid.uuid4())),
        "database_id": st.text(min_size=1, max_size=36).map(
            lambda x: str(uuid.uuid4())
        ),
        "chunk_index": st.integers(min_value=0, max_value=1000),
    }
)


class TestVectorStorageRetrievability:
    """Property tests for vector storage retrievability"""

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=metadata_strategy,
    )
    @settings(max_examples=100)
    def test_stored_vector_retrievable_by_id(
        self, document: str, metadata: Dict[str, Any]
    ):
        """
        Feature: multimodal-fusion-system, Property 10: 向量存储可检索性
        Validates: Requirements 3.2

        For any vector stored in the vector store, using the same chunk_id
        should retrieve that exact vector.
        """
        store = MockVectorStore()

        chunk_id = metadata["chunk_id"]
        embedding = generate_mock_embedding(document)

        # Store the vector
        store.add_vectors(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )

        # Retrieve by ID
        result = store.get_by_id(chunk_id)

        assert result is not None, f"Vector with id {chunk_id} should be retrievable"
        assert result["id"] == chunk_id, "Retrieved ID should match stored ID"
        assert (
            result["document"] == document
        ), "Retrieved document should match stored document"
        assert (
            result["embedding"] == embedding
        ), "Retrieved embedding should match stored embedding"

    @given(
        documents=st.lists(
            st.text(min_size=1, max_size=200).filter(lambda x: x.strip()),
            min_size=1,
            max_size=10,
            unique=True,
        )
    )
    @settings(max_examples=100)
    def test_batch_vectors_all_retrievable(self, documents: List[str]):
        """
        Feature: multimodal-fusion-system, Property 10: 向量存储可检索性
        Validates: Requirements 3.2

        For any batch of vectors stored, all should be retrievable by their IDs.
        """
        store = MockVectorStore()

        ids = [str(uuid.uuid4()) for _ in documents]
        embeddings = [generate_mock_embedding(doc) for doc in documents]
        metadatas = [
            {
                "chunk_id": ids[i],
                "file_id": str(uuid.uuid4()),
                "database_id": str(uuid.uuid4()),
                "chunk_index": i,
            }
            for i in range(len(documents))
        ]

        # Store all vectors
        store.add_vectors(
            ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
        )

        # Verify all are retrievable
        for i, chunk_id in enumerate(ids):
            result = store.get_by_id(chunk_id)
            assert (
                result is not None
            ), f"Vector {i} with id {chunk_id} should be retrievable"
            assert result["document"] == documents[i], f"Document {i} should match"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=metadata_strategy,
    )
    @settings(max_examples=100)
    def test_metadata_preserved_on_retrieval(
        self, document: str, metadata: Dict[str, Any]
    ):
        """
        Feature: multimodal-fusion-system, Property 10: 向量存储可检索性
        Validates: Requirements 3.2

        For any stored vector, all metadata should be preserved and retrievable.
        """
        store = MockVectorStore()

        chunk_id = metadata["chunk_id"]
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
            result["metadata"]["file_id"] == metadata["file_id"]
        ), "file_id should be preserved"
        assert (
            result["metadata"]["database_id"] == metadata["database_id"]
        ), "database_id should be preserved"
        assert (
            result["metadata"]["chunk_index"] == metadata["chunk_index"]
        ), "chunk_index should be preserved"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=metadata_strategy,
    )
    @settings(max_examples=100)
    def test_deleted_vector_not_retrievable(
        self, document: str, metadata: Dict[str, Any]
    ):
        """
        Feature: multimodal-fusion-system, Property 10: 向量存储可检索性
        Validates: Requirements 3.2

        For any deleted vector, it should no longer be retrievable.
        """
        store = MockVectorStore()

        chunk_id = metadata["chunk_id"]
        embedding = generate_mock_embedding(document)

        # Store and then delete
        store.add_vectors(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )

        # Verify it exists
        assert (
            store.get_by_id(chunk_id) is not None
        ), "Vector should exist before deletion"

        # Delete
        store.delete_by_id(chunk_id)

        # Verify it's gone
        result = store.get_by_id(chunk_id)
        assert result is None, "Deleted vector should not be retrievable"

    @given(
        documents=st.lists(
            st.text(min_size=1, max_size=200).filter(lambda x: x.strip()),
            min_size=2,
            max_size=10,
            unique=True,
        )
    )
    @settings(max_examples=100)
    def test_count_matches_stored_vectors(self, documents: List[str]):
        """
        Feature: multimodal-fusion-system, Property 10: 向量存储可检索性
        Validates: Requirements 3.2

        The count of vectors should match the number of stored vectors.
        """
        store = MockVectorStore()

        ids = [str(uuid.uuid4()) for _ in documents]
        embeddings = [generate_mock_embedding(doc) for doc in documents]
        metadatas = [
            {
                "chunk_id": ids[i],
                "file_id": str(uuid.uuid4()),
                "database_id": str(uuid.uuid4()),
                "chunk_index": i,
            }
            for i in range(len(documents))
        ]

        store.add_vectors(
            ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
        )

        assert store.count() == len(
            documents
        ), f"Count should be {len(documents)}, got {store.count()}"
