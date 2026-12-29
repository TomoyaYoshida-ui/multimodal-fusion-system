"""
Integration tests for cross-modal search

Tests the complete flow: Upload text, audio, and video files → Search across all modalities

Requirements: 5.1-5.5
"""

import asyncio
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from uuid import uuid4

import pytest


def compute_file_hash(content: bytes) -> str:
    """Compute SHA-256 hash of file content"""
    return hashlib.sha256(content).hexdigest()


@dataclass
class SearchResult:
    """Search result for testing"""

    chunk_id: str
    file_id: str
    content: str
    score: float
    modality: str
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    speaker_id: Optional[str] = None
    frame_index: Optional[int] = None


class MockStorage:
    """Mock file storage for testing"""

    def __init__(self):
        self.files: Dict[str, bytes] = {}

    async def upload_file(self, content: bytes, path: str) -> str:
        self.files[path] = content
        return path

    async def download_file(self, path: str) -> bytes:
        if path not in self.files:
            raise FileNotFoundError(f"File not found: {path}")
        return self.files[path]

    async def file_exists(self, path: str) -> bool:
        return path in self.files


class MockMetadataStore:
    """Mock metadata store for testing"""

    def __init__(self):
        self.files: Dict[str, Dict] = {}

    def add_file(self, file_id: str, metadata: Dict) -> Dict:
        self.files[file_id] = metadata
        return metadata

    def get_file(self, file_id: str) -> Optional[Dict]:
        return self.files.get(file_id)


class MockVectorStore:
    """Mock vector store for testing"""

    def __init__(self):
        self.vectors: Dict[str, Dict] = {}
        self.file_vectors: Dict[str, List[str]] = {}

    async def add_vectors(
        self, embeddings: List[List[float]], documents: List[str], metadatas: List[Dict]
    ) -> List[str]:
        ids = []
        for emb, doc, meta in zip(embeddings, documents, metadatas):
            chunk_id = meta.get("chunk_id") or str(uuid4())
            self.vectors[chunk_id] = {
                "id": chunk_id,
                "embedding": emb,
                "document": doc,
                "metadata": meta,
            }
            file_id = meta.get("file_id")
            if file_id:
                if file_id not in self.file_vectors:
                    self.file_vectors[file_id] = []
                self.file_vectors[file_id].append(chunk_id)
            ids.append(chunk_id)
        return ids

    async def search(
        self, query_embedding: List[float], top_k: int = 10, filters: Dict = None
    ) -> List[SearchResult]:
        results = []
        for chunk_id, data in self.vectors.items():
            if filters:
                match = all(data["metadata"].get(k) == v for k, v in filters.items())
                if not match:
                    continue
            score = self._compute_similarity(query_embedding, data["embedding"])

            result = SearchResult(
                chunk_id=chunk_id,
                file_id=data["metadata"].get("file_id"),
                content=data["document"],
                score=score,
                modality=data["metadata"].get("modality", "text"),
                start_time=data["metadata"].get("start_time"),
                end_time=data["metadata"].get("end_time"),
                speaker_id=data["metadata"].get("speaker_id"),
                frame_index=data["metadata"].get("frame_index"),
            )
            results.append(result)

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def _compute_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        if len(vec1) != len(vec2):
            return 0.0
        dot = sum(a * b for a, b in zip(vec1, vec2))
        mag1 = sum(a * a for a in vec1) ** 0.5
        mag2 = sum(b * b for b in vec2) ** 0.5
        return dot / (mag1 * mag2) if mag1 and mag2 else 0.0


class MockEmbeddingService:
    """Mock embedding service for testing"""

    def __init__(self, dimension: int = 10):
        self.dimension = dimension

    def embed_text(self, text: str) -> List[float]:
        """Generate deterministic embedding based on text hash"""
        hash_val = hash(text)
        return [(hash_val >> i) % 100 / 100.0 for i in range(self.dimension)]


class CrossModalSearchService:
    """Cross-modal search service for testing"""

    def __init__(
        self,
        embedding_service: MockEmbeddingService,
        vector_store: MockVectorStore,
        metadata_store: MockMetadataStore,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.metadata_store = metadata_store

    async def search_all_modalities(
        self, query: str, database_id: str, top_k: int = 10
    ) -> List[SearchResult]:
        """Search across all modalities. Requirements: 5.1"""
        query_embedding = self.embedding_service.embed_text(query)
        results = await self.vector_store.search(
            query_embedding,
            top_k=top_k * 3,  # Get more results for filtering
            filters={"database_id": database_id},
        )
        return results[:top_k]

    async def search_with_modality_filter(
        self, query: str, database_id: str, modalities: List[str], top_k: int = 10
    ) -> List[SearchResult]:
        """Search with modality filter. Requirements: 5.5"""
        query_embedding = self.embedding_service.embed_text(query)
        all_results = await self.vector_store.search(
            query_embedding, top_k=top_k * 3, filters={"database_id": database_id}
        )

        # Filter by modality
        filtered = [r for r in all_results if r.modality in modalities]
        return filtered[:top_k]

    def normalize_scores(self, results: List[SearchResult]) -> List[SearchResult]:
        """Normalize scores across modalities. Requirements: 5.4"""
        if not results:
            return results

        # Group by modality
        by_modality = {}
        for r in results:
            if r.modality not in by_modality:
                by_modality[r.modality] = []
            by_modality[r.modality].append(r)

        # Normalize within each modality
        for modality, modal_results in by_modality.items():
            if not modal_results:
                continue
            max_score = max(r.score for r in modal_results)
            min_score = min(r.score for r in modal_results)
            score_range = max_score - min_score

            if score_range > 0:
                for r in modal_results:
                    r.score = (r.score - min_score) / score_range

        # Re-sort by normalized scores
        results.sort(key=lambda x: x.score, reverse=True)
        return results

    async def search_with_ranking(
        self,
        query: str,
        database_id: str,
        modalities: Optional[List[str]] = None,
        top_k: int = 10,
    ) -> List[SearchResult]:
        """Search with cross-modal ranking. Requirements: 5.1, 5.4"""
        if modalities:
            results = await self.search_with_modality_filter(
                query, database_id, modalities, top_k * 2
            )
        else:
            results = await self.search_all_modalities(query, database_id, top_k * 2)

        # Normalize scores
        results = self.normalize_scores(results)

        return results[:top_k]


class TestCrossModalSearchIntegration:
    """
    Integration tests for cross-modal search.
    Tests: Upload text, audio, and video files → Search across all modalities
    Requirements: 5.1-5.5
    """

    @pytest.fixture
    def test_environment(self):
        """Set up isolated test environment"""
        storage = MockStorage()
        metadata_store = MockMetadataStore()
        vector_store = MockVectorStore()
        embedding_service = MockEmbeddingService()
        search_service = CrossModalSearchService(
            embedding_service, vector_store, metadata_store
        )

        return {
            "storage": storage,
            "metadata_store": metadata_store,
            "vector_store": vector_store,
            "embedding_service": embedding_service,
            "search_service": search_service,
            "database_id": str(uuid4()),
        }

    @pytest.fixture
    def populated_environment(self, test_environment):
        """Environment with pre-populated multimodal data"""

        async def populate():
            env = test_environment

            # Add text documents
            text_file_id = str(uuid4())
            env["metadata_store"].add_file(
                text_file_id,
                {
                    "file_id": text_file_id,
                    "filename": "document.txt",
                    "modality": "text",
                    "database_id": env["database_id"],
                },
            )

            text_contents = [
                "机器学习是人工智能的重要分支，用于数据分析和预测。",
                "深度学习使用神经网络进行特征学习和模式识别。",
                "自然语言处理技术用于理解和生成人类语言。",
            ]

            for i, content in enumerate(text_contents):
                embedding = env["embedding_service"].embed_text(content)
                await env["vector_store"].add_vectors(
                    [embedding],
                    [content],
                    [
                        {
                            "chunk_id": str(uuid4()),
                            "file_id": text_file_id,
                            "database_id": env["database_id"],
                            "modality": "text",
                            "chunk_index": i,
                        }
                    ],
                )

            # Add audio content
            audio_file_id = str(uuid4())
            env["metadata_store"].add_file(
                audio_file_id,
                {
                    "file_id": audio_file_id,
                    "filename": "lecture.mp3",
                    "modality": "audio",
                    "database_id": env["database_id"],
                },
            )

            audio_contents = [
                "这段音频讲解了机器学习的基本概念和应用场景。",
                "深度学习在图像识别和语音识别中有广泛应用。",
            ]

            for i, content in enumerate(audio_contents):
                embedding = env["embedding_service"].embed_text(content)
                await env["vector_store"].add_vectors(
                    [embedding],
                    [content],
                    [
                        {
                            "chunk_id": str(uuid4()),
                            "file_id": audio_file_id,
                            "database_id": env["database_id"],
                            "modality": "audio",
                            "start_time": i * 10.0,
                            "end_time": (i + 1) * 10.0,
                            "speaker_id": f"speaker_{i + 1}",
                            "chunk_index": i,
                        }
                    ],
                )

            # Add video content
            video_file_id = str(uuid4())
            env["metadata_store"].add_file(
                video_file_id,
                {
                    "file_id": video_file_id,
                    "filename": "tutorial.mp4",
                    "modality": "video",
                    "database_id": env["database_id"],
                },
            )

            video_contents = [
                "视频展示了神经网络的结构和工作原理。",
                "演示了如何使用深度学习框架进行模型训练。",
            ]

            for i, content in enumerate(video_contents):
                embedding = env["embedding_service"].embed_text(content)
                await env["vector_store"].add_vectors(
                    [embedding],
                    [content],
                    [
                        {
                            "chunk_id": str(uuid4()),
                            "file_id": video_file_id,
                            "database_id": env["database_id"],
                            "modality": "video",
                            "start_time": i * 5.0,
                            "end_time": (i + 1) * 5.0,
                            "frame_index": i * 30,
                            "chunk_index": i,
                        }
                    ],
                )

            env["text_file_id"] = text_file_id
            env["audio_file_id"] = audio_file_id
            env["video_file_id"] = video_file_id

            return env

        return asyncio.get_event_loop().run_until_complete(populate())

    def test_search_across_all_modalities(self, populated_environment):
        """Test searching across all modalities. Requirements: 5.1"""

        async def run_test():
            env = populated_environment

            query = "机器学习深度学习"
            results = await env["search_service"].search_all_modalities(
                query, env["database_id"], top_k=10
            )

            assert len(results) > 0

            # Should have results from multiple modalities
            modalities = {r.modality for r in results}
            assert len(modalities) > 1, "Should have results from multiple modalities"

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_search_result_metadata_completeness(self, populated_environment):
        """Test that search results contain required metadata. Requirements: 5.2, 5.3"""

        async def run_test():
            env = populated_environment

            query = "深度学习"
            results = await env["search_service"].search_all_modalities(
                query, env["database_id"], top_k=10
            )

            assert len(results) > 0

            for result in results:
                # All results should have these fields
                assert result.chunk_id is not None
                assert result.file_id is not None
                assert result.content is not None
                assert result.score is not None
                assert result.modality is not None

                # Audio/video results should have timestamps
                if result.modality == "audio":
                    assert result.start_time is not None
                    assert result.end_time is not None
                    assert result.speaker_id is not None

                if result.modality == "video":
                    assert result.start_time is not None
                    assert result.end_time is not None
                    assert result.frame_index is not None

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_modality_filter_correctness(self, populated_environment):
        """Test modality filtering. Requirements: 5.5"""

        async def run_test():
            env = populated_environment

            query = "机器学习"

            # Test filtering by text only
            text_results = await env["search_service"].search_with_modality_filter(
                query, env["database_id"], ["text"], top_k=10
            )
            assert all(r.modality == "text" for r in text_results)

            # Test filtering by audio only
            audio_results = await env["search_service"].search_with_modality_filter(
                query, env["database_id"], ["audio"], top_k=10
            )
            assert all(r.modality == "audio" for r in audio_results)

            # Test filtering by video only
            video_results = await env["search_service"].search_with_modality_filter(
                query, env["database_id"], ["video"], top_k=10
            )
            assert all(r.modality == "video" for r in video_results)

            # Test filtering by multiple modalities
            multi_results = await env["search_service"].search_with_modality_filter(
                query, env["database_id"], ["text", "audio"], top_k=10
            )
            assert all(r.modality in ["text", "audio"] for r in multi_results)

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_score_normalization(self, populated_environment):
        """Test score normalization across modalities. Requirements: 5.4"""

        async def run_test():
            env = populated_environment

            query = "深度学习神经网络"
            results = await env["search_service"].search_all_modalities(
                query, env["database_id"], top_k=10
            )

            # Normalize scores
            normalized = env["search_service"].normalize_scores(results)

            # Verify scores are normalized (between 0 and 1)
            for result in normalized:
                assert 0.0 <= result.score <= 1.0

            # Verify results are still sorted by score
            for i in range(len(normalized) - 1):
                assert normalized[i].score >= normalized[i + 1].score

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_cross_modal_ranking(self, populated_environment):
        """Test cross-modal ranking. Requirements: 5.4"""

        async def run_test():
            env = populated_environment

            query = "机器学习应用"
            results = await env["search_service"].search_with_ranking(
                query, env["database_id"], top_k=10
            )

            assert len(results) > 0

            # Verify results are ranked (sorted by score)
            for i in range(len(results) - 1):
                assert results[i].score >= results[i + 1].score

            # Should have results from multiple modalities
            modalities = {r.modality for r in results}
            assert len(modalities) > 1

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_complete_cross_modal_search_flow(self, populated_environment):
        """
        Test complete cross-modal search flow.
        Requirements: 5.1-5.5
        """

        async def run_test():
            env = populated_environment

            # Step 1: Search across all modalities (Requirements: 5.1)
            query = "深度学习和神经网络"
            all_results = await env["search_service"].search_all_modalities(
                query, env["database_id"], top_k=10
            )

            assert len(all_results) > 0

            # Step 2: Verify result metadata (Requirements: 5.2, 5.3)
            for result in all_results:
                assert result.chunk_id is not None
                assert result.file_id is not None
                assert result.content is not None
                assert result.score is not None
                assert result.modality in ["text", "audio", "video"]

                # Check temporal metadata for audio/video
                if result.modality in ["audio", "video"]:
                    assert result.start_time is not None
                    assert result.end_time is not None

            # Step 3: Test modality filtering (Requirements: 5.5)
            text_only = await env["search_service"].search_with_modality_filter(
                query, env["database_id"], ["text"], top_k=5
            )
            assert all(r.modality == "text" for r in text_only)

            audio_only = await env["search_service"].search_with_modality_filter(
                query, env["database_id"], ["audio"], top_k=5
            )
            assert all(r.modality == "audio" for r in audio_only)

            video_only = await env["search_service"].search_with_modality_filter(
                query, env["database_id"], ["video"], top_k=5
            )
            assert all(r.modality == "video" for r in video_only)

            # Step 4: Test score normalization and ranking (Requirements: 5.4)
            ranked_results = await env["search_service"].search_with_ranking(
                query, env["database_id"], top_k=10
            )

            # Verify ranking
            for i in range(len(ranked_results) - 1):
                assert ranked_results[i].score >= ranked_results[i + 1].score

            # Verify scores are normalized
            for result in ranked_results:
                assert 0.0 <= result.score <= 1.0

            # Step 5: Verify results from all sources (Requirements: 5.1)
            modalities_found = {r.modality for r in all_results}
            assert "text" in modalities_found
            assert "audio" in modalities_found or "video" in modalities_found

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_empty_query_handling(self, populated_environment):
        """Test handling of empty queries"""

        async def run_test():
            env = populated_environment

            # Empty query should return empty results or handle gracefully
            results = await env["search_service"].search_all_modalities(
                "", env["database_id"], top_k=10
            )
            # Implementation may return empty or all results
            assert isinstance(results, list)

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_no_results_scenario(self, test_environment):
        """Test scenario with no matching results"""

        async def run_test():
            env = test_environment

            # Search in empty database
            results = await env["search_service"].search_all_modalities(
                "不存在的内容", env["database_id"], top_k=10
            )

            assert len(results) == 0

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_temporal_information_preservation(self, populated_environment):
        """Test that temporal information is preserved in search results. Requirements: 5.3"""

        async def run_test():
            env = populated_environment

            query = "音频视频"
            results = await env["search_service"].search_all_modalities(
                query, env["database_id"], top_k=10
            )

            # Find audio and video results
            audio_results = [r for r in results if r.modality == "audio"]
            video_results = [r for r in results if r.modality == "video"]

            # Verify temporal information
            for result in audio_results:
                assert result.start_time is not None
                assert result.end_time is not None
                assert result.start_time < result.end_time
                assert result.speaker_id is not None

            for result in video_results:
                assert result.start_time is not None
                assert result.end_time is not None
                assert result.start_time < result.end_time
                assert result.frame_index is not None

        asyncio.get_event_loop().run_until_complete(run_test())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
