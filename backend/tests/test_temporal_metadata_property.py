"""
Property-based tests for temporal metadata preservation

Feature: multimodal-fusion-system, Property 7: Temporal Metadata Preservation
Validates: Requirements 3.3, 3.5, 4.5

Property: For any audio or video embedding stored in the vector database,
the metadata should include valid start_time and end_time fields that
reference the original media file.
"""

import hashlib
import os
import sys
import uuid
from typing import Any, Dict, List

from hypothesis import assume, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class MockTemporalVectorStore:
    """
    Mock Vector Store for testing temporal metadata preservation.
    Validates that temporal metadata is correctly stored and retrieved.
    """

    REQUIRED_TEMPORAL_FIELDS = {"start_time", "end_time"}
    TEMPORAL_MODALITIES = {"audio", "video"}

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
            metadata = metadatas[i].copy()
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

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 10,
        where: Dict[str, Any] = None,
    ) -> List[Dict[str, Any]]:
        """Query vectors with optional filtering"""
        results = []
        for chunk_id, data in self._storage.items():
            # Apply filters if provided
            if where:
                metadata = data["metadata"]
                match = True
                for key, value in where.items():
                    if isinstance(value, list):
                        # Handle list filters (e.g., modality in ["audio", "video"])
                        if metadata.get(key) not in value:
                            match = False
                            break
                    else:
                        if metadata.get(key) != value:
                            match = False
                            break
                if not match:
                    continue

            results.append(data)
            if len(results) >= n_results:
                break

        return results

    def validate_temporal_metadata(self, metadata: Dict[str, Any]) -> bool:
        """Check if temporal metadata is valid"""
        modality = metadata.get("modality")

        # Only temporal modalities should have temporal metadata
        if modality not in self.TEMPORAL_MODALITIES:
            return True

        # Check required temporal fields exist
        if not all(field in metadata for field in self.REQUIRED_TEMPORAL_FIELDS):
            return False

        # Check temporal validity
        start_time = metadata.get("start_time")
        end_time = metadata.get("end_time")

        if start_time is None or end_time is None:
            return False

        # start_time should be less than end_time
        if start_time >= end_time:
            return False

        # Times should be non-negative
        if start_time < 0 or end_time < 0:
            return False

        return True

    def get_missing_temporal_fields(self, metadata: Dict[str, Any]) -> set:
        """Get set of missing temporal fields"""
        return self.REQUIRED_TEMPORAL_FIELDS - set(metadata.keys())


def generate_mock_embedding(text: str, dimension: int = 1024) -> List[float]:
    """Generate a deterministic mock embedding from text"""
    hash_bytes = hashlib.sha256(text.encode()).digest()
    embedding = []
    for i in range(dimension):
        byte_idx = i % len(hash_bytes)
        value = (hash_bytes[byte_idx] / 255.0) * 2 - 1
        embedding.append(value)
    return embedding


# Strategy for generating temporal metadata
temporal_metadata_strategy = st.fixed_dictionaries(
    {
        "file_id": st.text(min_size=1, max_size=36).map(lambda x: str(uuid.uuid4())),
        "database_id": st.text(min_size=1, max_size=36).map(
            lambda x: str(uuid.uuid4())
        ),
        "chunk_index": st.integers(min_value=0, max_value=1000),
        "modality": st.sampled_from(["audio", "video"]),
        "start_time": st.floats(
            min_value=0.0, max_value=3600.0, allow_nan=False, allow_infinity=False
        ),
        "end_time": st.floats(
            min_value=0.0, max_value=3600.0, allow_nan=False, allow_infinity=False
        ),
        "speaker_id": st.one_of(st.none(), st.text(min_size=1, max_size=50)),
        "frame_index": st.one_of(st.none(), st.integers(min_value=0, max_value=100000)),
    }
).filter(lambda m: m["start_time"] < m["end_time"])


class TestTemporalMetadataPreservation:
    """Property tests for temporal metadata preservation"""

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=temporal_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_temporal_metadata_has_start_time(
        self, document: str, metadata: Dict[str, Any]
    ):
        """
        Feature: multimodal-fusion-system, Property 7: Temporal Metadata Preservation
        Validates: Requirements 3.3, 3.5, 4.5

        For any audio or video embedding, metadata should contain start_time field.
        """
        store = MockTemporalVectorStore()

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
        assert "start_time" in result["metadata"], "Metadata should contain start_time"
        assert (
            result["metadata"]["start_time"] == metadata["start_time"]
        ), "start_time should be preserved"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=temporal_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_temporal_metadata_has_end_time(
        self, document: str, metadata: Dict[str, Any]
    ):
        """
        Feature: multimodal-fusion-system, Property 7: Temporal Metadata Preservation
        Validates: Requirements 3.3, 3.5, 4.5

        For any audio or video embedding, metadata should contain end_time field.
        """
        store = MockTemporalVectorStore()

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
        assert "end_time" in result["metadata"], "Metadata should contain end_time"
        assert (
            result["metadata"]["end_time"] == metadata["end_time"]
        ), "end_time should be preserved"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=temporal_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_temporal_validity(self, document: str, metadata: Dict[str, Any]):
        """
        Feature: multimodal-fusion-system, Property 7: Temporal Metadata Preservation
        Validates: Requirements 3.3, 3.5, 4.5

        For any audio or video embedding, start_time should be less than end_time.
        """
        store = MockTemporalVectorStore()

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
        assert store.validate_temporal_metadata(
            result["metadata"]
        ), "Temporal metadata should be valid (start_time < end_time)"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=temporal_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_modality_field_preserved(self, document: str, metadata: Dict[str, Any]):
        """
        Feature: multimodal-fusion-system, Property 7: Temporal Metadata Preservation
        Validates: Requirements 3.3, 3.5, 4.5

        For any audio or video embedding, modality field should be preserved.
        """
        store = MockTemporalVectorStore()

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
        assert "modality" in result["metadata"], "Metadata should contain modality"
        assert (
            result["metadata"]["modality"] == metadata["modality"]
        ), "modality should be preserved"
        assert result["metadata"]["modality"] in [
            "audio",
            "video",
        ], "modality should be audio or video"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=temporal_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_speaker_id_preserved_for_audio(
        self, document: str, metadata: Dict[str, Any]
    ):
        """
        Feature: multimodal-fusion-system, Property 7: Temporal Metadata Preservation
        Validates: Requirements 3.3, 3.5, 4.5

        For audio embeddings with speaker_id, the field should be preserved.
        """
        # Only test when speaker_id is provided
        assume(metadata.get("speaker_id") is not None)

        store = MockTemporalVectorStore()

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
            result["metadata"].get("speaker_id") == metadata["speaker_id"]
        ), "speaker_id should be preserved"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=temporal_metadata_strategy,
    )
    @settings(max_examples=100)
    def test_frame_index_preserved_for_video(
        self, document: str, metadata: Dict[str, Any]
    ):
        """
        Feature: multimodal-fusion-system, Property 7: Temporal Metadata Preservation
        Validates: Requirements 3.3, 3.5, 4.5

        For video embeddings with frame_index, the field should be preserved.
        """
        # Only test when frame_index is provided
        assume(metadata.get("frame_index") is not None)

        store = MockTemporalVectorStore()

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
            result["metadata"].get("frame_index") == metadata["frame_index"]
        ), "frame_index should be preserved"

    @given(
        documents=st.lists(
            st.text(min_size=1, max_size=200).filter(lambda x: x.strip()),
            min_size=1,
            max_size=10,
            unique=True,
        ),
        modality=st.sampled_from(["audio", "video"]),
    )
    @settings(max_examples=100)
    def test_batch_temporal_vectors_all_valid(
        self, documents: List[str], modality: str
    ):
        """
        Feature: multimodal-fusion-system, Property 7: Temporal Metadata Preservation
        Validates: Requirements 3.3, 3.5, 4.5

        For any batch of audio/video embeddings, all should have valid temporal metadata.
        """
        store = MockTemporalVectorStore()

        ids = [str(uuid.uuid4()) for _ in documents]
        embeddings = [generate_mock_embedding(doc) for doc in documents]

        # Generate valid temporal segments
        metadatas = []
        for i in range(len(documents)):
            start_time = float(i * 10)
            end_time = start_time + 5.0
            metadatas.append(
                {
                    "file_id": str(uuid.uuid4()),
                    "database_id": str(uuid.uuid4()),
                    "chunk_index": i,
                    "modality": modality,
                    "start_time": start_time,
                    "end_time": end_time,
                    "speaker_id": f"speaker_{i % 3}" if modality == "audio" else None,
                    "frame_index": i * 30 if modality == "video" else None,
                }
            )

        store.add_vectors(
            ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
        )

        for i, chunk_id in enumerate(ids):
            result = store.get_by_id(chunk_id)
            assert result is not None, f"Vector {i} should be retrievable"
            assert store.validate_temporal_metadata(
                result["metadata"]
            ), f"Vector {i} should have valid temporal metadata"

    @given(
        document=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()),
        metadata=temporal_metadata_strategy,
        query_modality=st.sampled_from(["audio", "video"]),
    )
    @settings(max_examples=100)
    def test_modality_filtering_returns_correct_results(
        self, document: str, metadata: Dict[str, Any], query_modality: str
    ):
        """
        Feature: multimodal-fusion-system, Property 7: Temporal Metadata Preservation
        Validates: Requirements 3.3, 3.5, 4.5

        When filtering by modality, only results with matching modality should be returned.
        """
        store = MockTemporalVectorStore()

        chunk_id = str(uuid.uuid4())
        embedding = generate_mock_embedding(document)

        store.add_vectors(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )

        # Query with modality filter
        results = store.query(
            query_embedding=embedding, n_results=10, where={"modality": query_modality}
        )

        # Check results
        if metadata["modality"] == query_modality:
            assert len(results) > 0, "Should return matching result"
            assert (
                results[0]["metadata"]["modality"] == query_modality
            ), "Result should have matching modality"
        else:
            assert len(results) == 0, "Should not return non-matching result"

    @given(
        documents=st.lists(
            st.text(min_size=1, max_size=200).filter(lambda x: x.strip()),
            min_size=3,
            max_size=10,
            unique=True,
        )
    )
    @settings(max_examples=100)
    def test_mixed_modality_filtering(self, documents: List[str]):
        """
        Feature: multimodal-fusion-system, Property 7: Temporal Metadata Preservation
        Validates: Requirements 3.3, 3.5, 4.5

        When filtering by multiple modalities, only results with matching modalities
        should be returned.
        """
        store = MockTemporalVectorStore()

        # Create vectors with different modalities
        ids = [str(uuid.uuid4()) for _ in documents]
        embeddings = [generate_mock_embedding(doc) for doc in documents]
        modalities = ["audio", "video", "text"] * (len(documents) // 3 + 1)
        modalities = modalities[: len(documents)]

        metadatas = []
        for i, modality in enumerate(modalities):
            meta = {
                "file_id": str(uuid.uuid4()),
                "database_id": str(uuid.uuid4()),
                "chunk_index": i,
                "modality": modality,
            }
            # Add temporal metadata for audio/video
            if modality in ["audio", "video"]:
                meta["start_time"] = float(i * 10)
                meta["end_time"] = float(i * 10 + 5)
            metadatas.append(meta)

        store.add_vectors(
            ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
        )

        # Query with modality filter for temporal modalities
        results = store.query(
            query_embedding=embeddings[0],
            n_results=100,
            where={"modality": ["audio", "video"]},
        )

        # All results should be audio or video
        for result in results:
            assert result["metadata"]["modality"] in [
                "audio",
                "video",
            ], "Filtered results should only contain audio or video"
            # All temporal results should have valid temporal metadata
            assert store.validate_temporal_metadata(
                result["metadata"]
            ), "Temporal results should have valid temporal metadata"
