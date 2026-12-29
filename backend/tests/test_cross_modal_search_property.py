"""
Property-based tests for cross-modal search

Feature: multimodal-fusion-system
Property 8: Cross-Modal Search Completeness
Property 9: Search Result Metadata Completeness
Property 10: Modality Filter Correctness
Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5

Property 8: For any search query, if relevant content exists in multiple modalities
(text, audio, video), the search results should include results from all modalities
where matches are found.

Property 9: For any search result returned, the result should include modality type,
confidence score, and for audio/video results, valid timestamp information.

Property 10: For any search query with modality filter applied, all returned results
should match the specified modality type(s).
"""

import hashlib
import os
import sys
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from hypothesis import assume, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@dataclass
class VectorMetadata:
    """向量元数据"""

    chunk_id: str
    file_id: str
    database_id: str
    chunk_index: int
    file_type: Optional[str] = None
    modality: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    speaker_id: Optional[str] = None
    frame_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "chunk_id": self.chunk_id,
            "file_id": self.file_id,
            "database_id": self.database_id,
            "chunk_index": self.chunk_index,
        }
        if self.file_type:
            result["file_type"] = self.file_type
        if self.modality:
            result["modality"] = self.modality
        if self.start_time is not None:
            result["start_time"] = self.start_time
        if self.end_time is not None:
            result["end_time"] = self.end_time
        if self.speaker_id:
            result["speaker_id"] = self.speaker_id
        if self.frame_index is not None:
            result["frame_index"] = self.frame_index
        return result


@dataclass
class SearchResult:
    """检索结果"""

    chunk_id: str
    file_id: str
    content: str
    score: float
    modality: str = "text"
    metadata: Optional[VectorMetadata] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    speaker_id: Optional[str] = None
    frame_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "chunk_id": self.chunk_id,
            "file_id": self.file_id,
            "content": self.content,
            "score": self.score,
            "modality": self.modality,
            "metadata": self.metadata.to_dict() if self.metadata else None,
        }

        if self.modality in ["audio", "video"]:
            if self.start_time is not None:
                result["start_time"] = self.start_time
            if self.end_time is not None:
                result["end_time"] = self.end_time

        if self.modality == "audio" and self.speaker_id:
            result["speaker_id"] = self.speaker_id

        if self.modality == "video" and self.frame_index is not None:
            result["frame_index"] = self.frame_index

        return result


class MockMultimodalVectorStore:
    """Mock Vector Store for multimodal testing"""

    def __init__(self):
        self._storage: Dict[str, Dict[str, Any]] = {}

    def add_vectors(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> List[str]:
        for i, chunk_id in enumerate(ids):
            self._storage[chunk_id] = {
                "id": chunk_id,
                "embedding": embeddings[i],
                "document": documents[i],
                "metadata": metadatas[i],
            }
        return ids

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        modality_filter: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        """Simulate multimodal vector search"""
        results = []

        for chunk_id, data in self._storage.items():
            metadata = data.get("metadata", {})

            # Apply modality filter
            if modality_filter:
                chunk_modality = metadata.get("modality", "text")
                if chunk_modality not in modality_filter:
                    continue

            # Apply other filters
            if filters:
                match = True
                for key, value in filters.items():
                    if isinstance(value, dict) and "$in" in value:
                        if metadata.get(key) not in value["$in"]:
                            match = False
                            break
                    elif metadata.get(key) != value:
                        match = False
                        break
                if not match:
                    continue

            # Calculate mock similarity score
            score = self._calculate_similarity(query_embedding, data["embedding"])

            modality = metadata.get("modality", "text")
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    file_id=metadata.get("file_id", ""),
                    content=data["document"],
                    score=score,
                    modality=modality,
                    start_time=metadata.get("start_time"),
                    end_time=metadata.get("end_time"),
                    speaker_id=metadata.get("speaker_id"),
                    frame_index=metadata.get("frame_index"),
                    metadata=VectorMetadata(
                        chunk_id=chunk_id,
                        file_id=metadata.get("file_id", ""),
                        database_id=metadata.get("database_id", ""),
                        chunk_index=metadata.get("chunk_index", 0),
                        file_type=metadata.get("file_type"),
                        modality=modality,
                        start_time=metadata.get("start_time"),
                        end_time=metadata.get("end_time"),
                        speaker_id=metadata.get("speaker_id"),
                        frame_index=metadata.get("frame_index"),
                    ),
                )
            )

        # Sort by score and return top_k
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def _calculate_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity"""
        if not vec1 or not vec2:
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)


def generate_mock_embedding(text: str, dimension: int = 128) -> List[float]:
    """Generate a deterministic mock embedding from text"""
    hash_bytes = hashlib.sha256(text.encode()).digest()
    embedding = []
    for i in range(dimension):
        byte_idx = i % len(hash_bytes)
        value = (hash_bytes[byte_idx] / 255.0) * 2 - 1
        embedding.append(value)
    return embedding


# Strategies
document_strategy = st.text(
    min_size=10,
    max_size=500,
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")),
).filter(lambda x: len(x.strip()) >= 10)

modality_strategy = st.sampled_from(["text", "audio", "video", "image"])
timestamp_strategy = st.floats(
    min_value=0.0, max_value=3600.0, allow_nan=False, allow_infinity=False
)


class TestCrossModalSearchCompleteness:
    """Property 8: Cross-Modal Search Completeness"""

    @given(
        text_docs=st.lists(document_strategy, min_size=1, max_size=5, unique=True),
        audio_docs=st.lists(document_strategy, min_size=1, max_size=5, unique=True),
        video_docs=st.lists(document_strategy, min_size=1, max_size=5, unique=True),
        query=st.text(min_size=5, max_size=100).filter(lambda x: x.strip()),
    )
    @settings(max_examples=100)
    def test_search_returns_all_modalities(
        self,
        text_docs: List[str],
        audio_docs: List[str],
        video_docs: List[str],
        query: str,
    ):
        """
        Feature: multimodal-fusion-system, Property 8: Cross-Modal Search Completeness
        Validates: Requirements 5.1

        For any search query, if relevant content exists in multiple modalities,
        the search results should include results from all modalities.
        """
        assume(len(text_docs) >= 1)
        assume(len(audio_docs) >= 1)
        assume(len(video_docs) >= 1)
        assume(query.strip())

        store = MockMultimodalVectorStore()
        database_id = str(uuid.uuid4())

        # Add text documents
        for i, doc in enumerate(text_docs):
            chunk_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())
            store.add_vectors(
                [chunk_id],
                [generate_mock_embedding(doc)],
                [doc],
                [
                    {
                        "chunk_id": chunk_id,
                        "file_id": file_id,
                        "database_id": database_id,
                        "chunk_index": i,
                        "modality": "text",
                        "file_type": "pdf",
                    }
                ],
            )

        # Add audio documents
        for i, doc in enumerate(audio_docs):
            chunk_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())
            store.add_vectors(
                [chunk_id],
                [generate_mock_embedding(doc)],
                [doc],
                [
                    {
                        "chunk_id": chunk_id,
                        "file_id": file_id,
                        "database_id": database_id,
                        "chunk_index": i,
                        "modality": "audio",
                        "file_type": "mp3",
                        "start_time": float(i * 10),
                        "end_time": float((i + 1) * 10),
                    }
                ],
            )

        # Add video documents
        for i, doc in enumerate(video_docs):
            chunk_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())
            store.add_vectors(
                [chunk_id],
                [generate_mock_embedding(doc)],
                [doc],
                [
                    {
                        "chunk_id": chunk_id,
                        "file_id": file_id,
                        "database_id": database_id,
                        "chunk_index": i,
                        "modality": "video",
                        "file_type": "mp4",
                        "start_time": float(i * 15),
                        "end_time": float((i + 1) * 15),
                        "frame_index": i * 30,
                    }
                ],
            )

        # Search without modality filter
        query_embedding = generate_mock_embedding(query)
        results = store.search(
            query_embedding, top_k=20, filters={"database_id": database_id}
        )

        # Check that results include all modalities
        modalities_found = set(r.modality for r in results)

        # Should have results from all three modalities
        assert "text" in modalities_found, "Should have text results"
        assert "audio" in modalities_found, "Should have audio results"
        assert "video" in modalities_found, "Should have video results"


class TestSearchResultMetadataCompleteness:
    """Property 9: Search Result Metadata Completeness"""

    @given(
        audio_docs=st.lists(document_strategy, min_size=2, max_size=10, unique=True),
        query=st.text(min_size=5, max_size=100).filter(lambda x: x.strip()),
    )
    @settings(max_examples=100)
    def test_audio_results_have_timestamps(self, audio_docs: List[str], query: str):
        """
        Feature: multimodal-fusion-system, Property 9: Search Result Metadata Completeness
        Validates: Requirements 5.2, 5.3

        For any audio search result, it should include modality type, confidence score,
        and valid timestamp information.
        """
        assume(len(audio_docs) >= 2)
        assume(query.strip())

        store = MockMultimodalVectorStore()
        database_id = str(uuid.uuid4())

        # Add audio documents with timestamps
        for i, doc in enumerate(audio_docs):
            chunk_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())
            start_time = float(i * 10)
            end_time = float((i + 1) * 10)

            store.add_vectors(
                [chunk_id],
                [generate_mock_embedding(doc)],
                [doc],
                [
                    {
                        "chunk_id": chunk_id,
                        "file_id": file_id,
                        "database_id": database_id,
                        "chunk_index": i,
                        "modality": "audio",
                        "file_type": "mp3",
                        "start_time": start_time,
                        "end_time": end_time,
                        "speaker_id": f"speaker_{i % 3}",
                    }
                ],
            )

        # Search for audio
        query_embedding = generate_mock_embedding(query)
        results = store.search(query_embedding, top_k=10, modality_filter=["audio"])

        # Verify all audio results have required metadata
        for result in results:
            assert result.modality == "audio", "Should be audio modality"
            assert result.score is not None, "Should have confidence score"
            assert isinstance(result.score, float), "Score should be float"
            assert result.start_time is not None, "Audio should have start_time"
            assert result.end_time is not None, "Audio should have end_time"
            assert (
                result.start_time < result.end_time
            ), "start_time should be less than end_time"
            assert result.speaker_id is not None, "Audio should have speaker_id"

    @given(
        video_docs=st.lists(document_strategy, min_size=2, max_size=10, unique=True),
        query=st.text(min_size=5, max_size=100).filter(lambda x: x.strip()),
    )
    @settings(max_examples=100)
    def test_video_results_have_timestamps_and_frame_index(
        self, video_docs: List[str], query: str
    ):
        """
        Feature: multimodal-fusion-system, Property 9: Search Result Metadata Completeness
        Validates: Requirements 5.2, 5.3

        For any video search result, it should include modality type, confidence score,
        timestamps, and frame_index.
        """
        assume(len(video_docs) >= 2)
        assume(query.strip())

        store = MockMultimodalVectorStore()
        database_id = str(uuid.uuid4())

        # Add video documents with timestamps and frame indices
        for i, doc in enumerate(video_docs):
            chunk_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())
            start_time = float(i * 15)
            end_time = float((i + 1) * 15)
            frame_index = i * 30

            store.add_vectors(
                [chunk_id],
                [generate_mock_embedding(doc)],
                [doc],
                [
                    {
                        "chunk_id": chunk_id,
                        "file_id": file_id,
                        "database_id": database_id,
                        "chunk_index": i,
                        "modality": "video",
                        "file_type": "mp4",
                        "start_time": start_time,
                        "end_time": end_time,
                        "frame_index": frame_index,
                    }
                ],
            )

        # Search for video
        query_embedding = generate_mock_embedding(query)
        results = store.search(query_embedding, top_k=10, modality_filter=["video"])

        # Verify all video results have required metadata
        for result in results:
            assert result.modality == "video", "Should be video modality"
            assert result.score is not None, "Should have confidence score"
            assert isinstance(result.score, float), "Score should be float"
            assert result.start_time is not None, "Video should have start_time"
            assert result.end_time is not None, "Video should have end_time"
            assert (
                result.start_time < result.end_time
            ), "start_time should be less than end_time"
            assert result.frame_index is not None, "Video should have frame_index"
            assert result.frame_index >= 0, "frame_index should be non-negative"


class TestModalityFilterCorrectness:
    """Property 10: Modality Filter Correctness"""

    @given(
        text_docs=st.lists(document_strategy, min_size=2, max_size=5, unique=True),
        audio_docs=st.lists(document_strategy, min_size=2, max_size=5, unique=True),
        video_docs=st.lists(document_strategy, min_size=2, max_size=5, unique=True),
        query=st.text(min_size=5, max_size=100).filter(lambda x: x.strip()),
        filter_modality=modality_strategy,
    )
    @settings(max_examples=100)
    def test_modality_filter_returns_only_specified_modality(
        self,
        text_docs: List[str],
        audio_docs: List[str],
        video_docs: List[str],
        query: str,
        filter_modality: str,
    ):
        """
        Feature: multimodal-fusion-system, Property 10: Modality Filter Correctness
        Validates: Requirements 5.5

        For any search query with modality filter applied, all returned results
        should match the specified modality type.
        """
        assume(len(text_docs) >= 2)
        assume(len(audio_docs) >= 2)
        assume(len(video_docs) >= 2)
        assume(query.strip())
        assume(filter_modality in ["text", "audio", "video"])

        store = MockMultimodalVectorStore()
        database_id = str(uuid.uuid4())

        # Add documents of all modalities
        all_docs = {"text": text_docs, "audio": audio_docs, "video": video_docs}

        for modality, docs in all_docs.items():
            for i, doc in enumerate(docs):
                chunk_id = str(uuid.uuid4())
                file_id = str(uuid.uuid4())

                metadata = {
                    "chunk_id": chunk_id,
                    "file_id": file_id,
                    "database_id": database_id,
                    "chunk_index": i,
                    "modality": modality,
                    "file_type": (
                        "pdf"
                        if modality == "text"
                        else ("mp3" if modality == "audio" else "mp4")
                    ),
                }

                if modality in ["audio", "video"]:
                    metadata["start_time"] = float(i * 10)
                    metadata["end_time"] = float((i + 1) * 10)

                if modality == "video":
                    metadata["frame_index"] = i * 30

                store.add_vectors(
                    [chunk_id], [generate_mock_embedding(doc)], [doc], [metadata]
                )

        # Search with modality filter
        query_embedding = generate_mock_embedding(query)
        results = store.search(
            query_embedding, top_k=20, modality_filter=[filter_modality]
        )

        # Verify all results match the filter
        for result in results:
            assert (
                result.modality == filter_modality
            ), f"All results should be {filter_modality}, got {result.modality}"

    @given(
        text_docs=st.lists(document_strategy, min_size=2, max_size=5, unique=True),
        audio_docs=st.lists(document_strategy, min_size=2, max_size=5, unique=True),
        video_docs=st.lists(document_strategy, min_size=2, max_size=5, unique=True),
        query=st.text(min_size=5, max_size=100).filter(lambda x: x.strip()),
    )
    @settings(max_examples=100)
    def test_multiple_modality_filter(
        self,
        text_docs: List[str],
        audio_docs: List[str],
        video_docs: List[str],
        query: str,
    ):
        """
        Feature: multimodal-fusion-system, Property 10: Modality Filter Correctness
        Validates: Requirements 5.5

        When filtering by multiple modalities, results should only include
        those modalities.
        """
        assume(len(text_docs) >= 2)
        assume(len(audio_docs) >= 2)
        assume(len(video_docs) >= 2)
        assume(query.strip())

        store = MockMultimodalVectorStore()
        database_id = str(uuid.uuid4())

        # Add documents of all modalities
        all_docs = {"text": text_docs, "audio": audio_docs, "video": video_docs}

        for modality, docs in all_docs.items():
            for i, doc in enumerate(docs):
                chunk_id = str(uuid.uuid4())
                file_id = str(uuid.uuid4())

                metadata = {
                    "chunk_id": chunk_id,
                    "file_id": file_id,
                    "database_id": database_id,
                    "chunk_index": i,
                    "modality": modality,
                    "file_type": (
                        "pdf"
                        if modality == "text"
                        else ("mp3" if modality == "audio" else "mp4")
                    ),
                }

                if modality in ["audio", "video"]:
                    metadata["start_time"] = float(i * 10)
                    metadata["end_time"] = float((i + 1) * 10)

                if modality == "video":
                    metadata["frame_index"] = i * 30

                store.add_vectors(
                    [chunk_id], [generate_mock_embedding(doc)], [doc], [metadata]
                )

        # Search with multiple modality filter (audio and video only)
        query_embedding = generate_mock_embedding(query)
        results = store.search(
            query_embedding, top_k=20, modality_filter=["audio", "video"]
        )

        # Verify all results are either audio or video
        for result in results:
            assert result.modality in [
                "audio",
                "video",
            ], f"Results should be audio or video, got {result.modality}"

        # Verify we have both modalities if possible
        modalities_found = set(r.modality for r in results)
        # At least one of the filtered modalities should be present
        assert len(modalities_found) > 0, "Should have at least one modality"
        assert modalities_found.issubset(
            {"audio", "video"}
        ), "All modalities should be from the filter set"

    @given(
        text_docs=st.lists(document_strategy, min_size=3, max_size=10, unique=True),
        query=st.text(min_size=5, max_size=100).filter(lambda x: x.strip()),
    )
    @settings(max_examples=100)
    def test_no_filter_returns_all_modalities(self, text_docs: List[str], query: str):
        """
        Feature: multimodal-fusion-system, Property 10: Modality Filter Correctness
        Validates: Requirements 5.5

        When no modality filter is applied, results can include any modality.
        """
        assume(len(text_docs) >= 3)
        assume(query.strip())

        store = MockMultimodalVectorStore()
        database_id = str(uuid.uuid4())

        # Add documents of different modalities
        modalities = ["text", "audio", "video"]
        for i, doc in enumerate(text_docs):
            chunk_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())
            modality = modalities[i % len(modalities)]

            metadata = {
                "chunk_id": chunk_id,
                "file_id": file_id,
                "database_id": database_id,
                "chunk_index": i,
                "modality": modality,
                "file_type": (
                    "pdf"
                    if modality == "text"
                    else ("mp3" if modality == "audio" else "mp4")
                ),
            }

            if modality in ["audio", "video"]:
                metadata["start_time"] = float(i * 10)
                metadata["end_time"] = float((i + 1) * 10)

            if modality == "video":
                metadata["frame_index"] = i * 30

            store.add_vectors(
                [chunk_id], [generate_mock_embedding(doc)], [doc], [metadata]
            )

        # Search without modality filter
        query_embedding = generate_mock_embedding(query)
        results = store.search(query_embedding, top_k=20, modality_filter=None)

        # Should have results (no filter means all modalities allowed)
        assert len(results) > 0, "Should have results when no filter applied"

        # All results should have valid modality
        for result in results:
            assert result.modality in [
                "text",
                "audio",
                "video",
                "image",
            ], f"Result should have valid modality, got {result.modality}"
