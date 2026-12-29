"""
Integration test for vector store temporal metadata support
"""

import os
import sys
import uuid

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.vector.vector_store import VectorMetadata, VectorStoreService


@pytest.mark.asyncio
async def test_temporal_metadata_integration():
    """Test that temporal metadata is correctly stored and retrieved"""
    # Create a test vector store with a unique collection
    collection_name = f"test_temporal_{uuid.uuid4().hex[:8]}"
    vector_store = VectorStoreService(collection_name=collection_name)

    try:
        # Create test data with temporal metadata
        file_id = str(uuid.uuid4())
        database_id = str(uuid.uuid4())

        embeddings = [[0.1] * 1024, [0.2] * 1024, [0.3] * 1024]

        documents = ["Audio segment 1", "Video segment 1", "Audio segment 2"]

        metadatas = [
            VectorMetadata(
                chunk_id=str(uuid.uuid4()),
                file_id=file_id,
                database_id=database_id,
                chunk_index=0,
                modality="audio",
                start_time=0.0,
                end_time=5.0,
                speaker_id="speaker_01",
            ),
            VectorMetadata(
                chunk_id=str(uuid.uuid4()),
                file_id=file_id,
                database_id=database_id,
                chunk_index=1,
                modality="video",
                start_time=5.0,
                end_time=10.0,
                frame_index=150,
            ),
            VectorMetadata(
                chunk_id=str(uuid.uuid4()),
                file_id=file_id,
                database_id=database_id,
                chunk_index=2,
                modality="audio",
                start_time=10.0,
                end_time=15.0,
                speaker_id="speaker_02",
            ),
        ]

        # Add vectors
        chunk_ids = await vector_store.add_vectors(
            embeddings=embeddings, documents=documents, metadatas=metadatas
        )

        assert len(chunk_ids) == 3, "Should return 3 chunk IDs"

        # Test retrieval by ID
        result = await vector_store.get_by_id(chunk_ids[0])
        assert result is not None, "Should retrieve vector"
        assert result["metadata"]["modality"] == "audio"
        assert result["metadata"]["start_time"] == 0.0
        assert result["metadata"]["end_time"] == 5.0
        assert result["metadata"]["speaker_id"] == "speaker_01"

        # Test search with modality filter
        search_results = await vector_store.search(
            query_embedding=[0.15] * 1024, top_k=10, modality_filter=["audio"]
        )

        # Should only return audio results
        assert len(search_results) == 2, "Should return 2 audio results"
        for result in search_results:
            assert result.metadata.modality == "audio"
            assert result.metadata.start_time is not None
            assert result.metadata.end_time is not None

        # Test search with an already-built ChromaDB where clause (e.g. {"$and": [...]})
        chroma_where = {"$and": [{"database_id": database_id}, {"modality": "audio"}]}
        audio_where_results = await vector_store.search(
            query_embedding=[0.15] * 1024, top_k=10, filters=chroma_where
        )
        assert len(audio_where_results) == 2, "Should return 2 audio results"
        for result in audio_where_results:
            assert result.metadata.database_id == database_id
            assert result.metadata.modality == "audio"

        temporal_results = await vector_store.search_by_temporal_range(
            query_embedding=[0.15] * 1024,
            file_id=file_id,
            start_time=4.0,
            end_time=11.0,
            top_k=10,
        )

        # Should return segments that overlap with [4.0, 11.0]
        # Segment 1: [0.0, 5.0] - overlaps
        # Segment 2: [5.0, 10.0] - overlaps
        # Segment 3: [10.0, 15.0] - overlaps
        assert len(temporal_results) >= 2, "Should return overlapping segments"

        print("✓ All temporal metadata integration tests passed")

    finally:
        # Cleanup
        await vector_store.reset()


if __name__ == "__main__":
    import asyncio

    asyncio.run(test_temporal_metadata_integration())
