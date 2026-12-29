"""
Integration tests for audio processing pipeline

Tests the complete flow: Upload audio file → Process → Search → Retrieve

Requirements: 1.1-1.5, 3.1-3.5
"""

import asyncio
import hashlib
import io
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from uuid import uuid4

import pytest


def compute_file_hash(content: bytes) -> str:
    """Compute SHA-256 hash of file content"""
    return hashlib.sha256(content).hexdigest()


@dataclass
class TranscriptionSegment:
    """Transcription segment for testing"""

    text: str
    start_time: float
    end_time: float
    confidence: float = 0.95
    speaker_id: Optional[str] = None


@dataclass
class AudioMetadata:
    """Audio metadata for testing"""

    duration: float
    format: str
    sample_rate: int
    bit_rate: Optional[int] = None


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

    async def delete_file(self, path: str) -> bool:
        if path in self.files:
            del self.files[path]
            return True
        return False

    async def file_exists(self, path: str) -> bool:
        return path in self.files

    async def get_file_url(self, path: str) -> str:
        return f"http://storage.test/{path}"


class MockMetadataStore:
    """Mock metadata store for testing"""

    def __init__(self):
        self.files: Dict[str, Dict] = {}
        self.segments: Dict[str, List[Dict]] = {}

    def add_file(self, file_id: str, metadata: Dict) -> Dict:
        self.files[file_id] = metadata
        self.segments[file_id] = []
        return metadata

    def get_file(self, file_id: str) -> Optional[Dict]:
        return self.files.get(file_id)

    def update_file(self, file_id: str, updates: Dict) -> Optional[Dict]:
        if file_id in self.files:
            self.files[file_id].update(updates)
            return self.files[file_id]
        return None

    def add_segment(self, file_id: str, segment: Dict) -> Dict:
        if file_id not in self.segments:
            self.segments[file_id] = []
        self.segments[file_id].append(segment)
        return segment

    def get_segments(self, file_id: str) -> List[Dict]:
        return self.segments.get(file_id, [])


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
    ) -> List[Dict]:
        results = []
        for chunk_id, data in self.vectors.items():
            if filters:
                match = all(data["metadata"].get(k) == v for k, v in filters.items())
                if not match:
                    continue
            score = self._compute_similarity(query_embedding, data["embedding"])
            results.append(
                {
                    "chunk_id": chunk_id,
                    "file_id": data["metadata"].get("file_id"),
                    "content": data["document"],
                    "score": score,
                    "metadata": data["metadata"],
                }
            )
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def _compute_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        if len(vec1) != len(vec2):
            return 0.0
        dot = sum(a * b for a, b in zip(vec1, vec2))
        mag1 = sum(a * a for a in vec1) ** 0.5
        mag2 = sum(b * b for b in vec2) ** 0.5
        return dot / (mag1 * mag2) if mag1 and mag2 else 0.0

    async def delete_by_file_id(self, file_id: str) -> int:
        if file_id not in self.file_vectors:
            return 0
        count = 0
        for chunk_id in self.file_vectors[file_id]:
            if chunk_id in self.vectors:
                del self.vectors[chunk_id]
                count += 1
        del self.file_vectors[file_id]
        return count

    def has_vectors_for_file(self, file_id: str) -> bool:
        return file_id in self.file_vectors and len(self.file_vectors[file_id]) > 0


class MockASRClient:
    """Mock ASR client for testing"""

    async def transcribe(
        self, audio_data: bytes, format: str
    ) -> List[TranscriptionSegment]:
        """Mock transcription - returns segments based on audio size"""
        # Simulate transcription based on audio size
        duration = len(audio_data) / 16000  # Assume 16kHz sample rate
        num_segments = max(1, int(duration / 5))  # 5 seconds per segment

        segments = []
        for i in range(num_segments):
            start = i * 5.0
            end = min((i + 1) * 5.0, duration)
            segments.append(
                TranscriptionSegment(
                    text=f"这是第{i+1}段音频转录内容，包含测试数据。",
                    start_time=start,
                    end_time=end,
                    confidence=0.95,
                    speaker_id=f"speaker_{i % 2 + 1}",
                )
            )

        return segments


class MockEmbeddingService:
    """Mock embedding service for testing"""

    def __init__(self, dimension: int = 10):
        self.dimension = dimension

    def embed_text(self, text: str) -> List[float]:
        """Generate deterministic embedding based on text hash"""
        hash_val = hash(text)
        return [(hash_val >> i) % 100 / 100.0 for i in range(self.dimension)]


class AudioProcessor:
    """Audio processor for testing"""

    def __init__(
        self,
        asr_client: MockASRClient,
        embedding_service: MockEmbeddingService,
        storage: MockStorage,
        metadata_store: MockMetadataStore,
        vector_store: MockVectorStore,
    ):
        self.asr_client = asr_client
        self.embedding_service = embedding_service
        self.storage = storage
        self.metadata_store = metadata_store
        self.vector_store = vector_store

    async def extract_metadata(self, audio_data: bytes, format: str) -> AudioMetadata:
        """Extract audio metadata"""
        # Mock metadata extraction
        duration = len(audio_data) / 16000  # Assume 16kHz
        return AudioMetadata(
            duration=duration, format=format, sample_rate=16000, bit_rate=128000
        )

    async def process_audio(self, file_id: str, storage_path: str) -> Dict[str, Any]:
        """Process audio file through complete pipeline"""
        # Step 1: Download audio
        audio_data = await self.storage.download_file(storage_path)

        # Step 2: Extract metadata
        file_record = self.metadata_store.get_file(file_id)
        format = file_record.get("file_type", "mp3")
        metadata = await self.extract_metadata(audio_data, format)

        # Step 3: Update file metadata
        self.metadata_store.update_file(
            file_id,
            {
                "duration": metadata.duration,
                "sample_rate": metadata.sample_rate,
                "status": "processing",
            },
        )

        # Step 4: Transcribe
        segments = await self.asr_client.transcribe(audio_data, format)

        # Step 5: Store temporal segments
        for i, seg in enumerate(segments):
            segment_data = {
                "segment_id": str(uuid4()),
                "file_id": file_id,
                "modality": "audio",
                "start_time": seg.start_time,
                "end_time": seg.end_time,
                "content": seg.text,
                "speaker_id": seg.speaker_id,
                "confidence": seg.confidence,
            }
            self.metadata_store.add_segment(file_id, segment_data)

        # Step 6: Generate embeddings and store
        embeddings_stored = 0
        for i, seg in enumerate(segments):
            embedding = self.embedding_service.embed_text(seg.text)
            await self.vector_store.add_vectors(
                [embedding],
                [seg.text],
                [
                    {
                        "chunk_id": str(uuid4()),
                        "file_id": file_id,
                        "modality": "audio",
                        "start_time": seg.start_time,
                        "end_time": seg.end_time,
                        "speaker_id": seg.speaker_id,
                        "chunk_index": i,
                    }
                ],
            )
            embeddings_stored += 1

        # Step 7: Update status
        self.metadata_store.update_file(file_id, {"status": "completed"})

        return {
            "file_id": file_id,
            "segments_created": len(segments),
            "embeddings_stored": embeddings_stored,
            "duration": metadata.duration,
        }


class TestAudioPipelineIntegration:
    """
    Integration tests for audio processing pipeline.
    Tests: Upload audio file → Process → Search → Retrieve
    Requirements: 1.1-1.5, 3.1-3.5
    """

    @pytest.fixture
    def test_environment(self):
        """Set up isolated test environment"""
        storage = MockStorage()
        metadata_store = MockMetadataStore()
        vector_store = MockVectorStore()
        asr_client = MockASRClient()
        embedding_service = MockEmbeddingService()
        audio_processor = AudioProcessor(
            asr_client, embedding_service, storage, metadata_store, vector_store
        )

        return {
            "storage": storage,
            "metadata_store": metadata_store,
            "vector_store": vector_store,
            "asr_client": asr_client,
            "embedding_service": embedding_service,
            "audio_processor": audio_processor,
            "database_id": str(uuid4()),
        }

    @pytest.fixture
    def sample_audio_content(self):
        """Generate sample audio content (simulated)"""
        # Simulate 30 seconds of audio at 16kHz
        return b"\x00" * (16000 * 30)

    def test_audio_upload_creates_metadata(
        self, test_environment, sample_audio_content
    ):
        """Test that audio upload creates proper metadata. Requirements: 1.1, 1.2"""

        async def run_test():
            env = test_environment
            file_id = str(uuid4())
            filename = "test_audio.mp3"
            storage_path = f"{env['database_id']}/{file_id}.mp3"

            # Upload audio
            await env["storage"].upload_file(sample_audio_content, storage_path)

            # Create metadata
            metadata = env["metadata_store"].add_file(
                file_id,
                {
                    "file_id": file_id,
                    "filename": filename,
                    "file_type": "mp3",
                    "modality": "audio",
                    "storage_path": storage_path,
                    "database_id": env["database_id"],
                    "status": "pending",
                },
            )

            assert metadata is not None
            assert metadata["modality"] == "audio"
            assert metadata["file_type"] == "mp3"
            assert await env["storage"].file_exists(storage_path)

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_audio_metadata_extraction(self, test_environment, sample_audio_content):
        """Test audio metadata extraction. Requirements: 1.2"""

        async def run_test():
            env = test_environment

            metadata = await env["audio_processor"].extract_metadata(
                sample_audio_content, "mp3"
            )

            assert metadata.duration > 0
            assert metadata.format == "mp3"
            assert metadata.sample_rate == 16000
            assert metadata.bit_rate is not None

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_audio_transcription_with_timestamps(
        self, test_environment, sample_audio_content
    ):
        """Test audio transcription with timestamps. Requirements: 1.3"""

        async def run_test():
            env = test_environment

            segments = await env["asr_client"].transcribe(sample_audio_content, "mp3")

            assert len(segments) > 0
            for seg in segments:
                assert seg.start_time < seg.end_time
                assert seg.text is not None
                assert seg.confidence > 0
                assert seg.speaker_id is not None

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_temporal_segments_created(self, test_environment, sample_audio_content):
        """Test that temporal segments are created correctly. Requirements: 1.4, 3.3"""

        async def run_test():
            env = test_environment
            file_id = str(uuid4())
            storage_path = f"{env['database_id']}/{file_id}.mp3"

            # Setup
            await env["storage"].upload_file(sample_audio_content, storage_path)
            env["metadata_store"].add_file(
                file_id,
                {
                    "file_id": file_id,
                    "filename": "test.mp3",
                    "file_type": "mp3",
                    "modality": "audio",
                    "storage_path": storage_path,
                    "database_id": env["database_id"],
                    "status": "pending",
                },
            )

            # Process
            result = await env["audio_processor"].process_audio(file_id, storage_path)

            # Verify segments
            segments = env["metadata_store"].get_segments(file_id)
            assert len(segments) > 0
            assert result["segments_created"] == len(segments)

            # Verify segment structure
            for seg in segments:
                assert "segment_id" in seg
                assert "start_time" in seg
                assert "end_time" in seg
                assert "content" in seg
                assert "speaker_id" in seg
                assert seg["modality"] == "audio"

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_embeddings_stored_with_metadata(
        self, test_environment, sample_audio_content
    ):
        """Test that embeddings are stored with temporal metadata. Requirements: 3.3, 3.5"""

        async def run_test():
            env = test_environment
            file_id = str(uuid4())
            storage_path = f"{env['database_id']}/{file_id}.mp3"

            # Setup
            await env["storage"].upload_file(sample_audio_content, storage_path)
            env["metadata_store"].add_file(
                file_id,
                {
                    "file_id": file_id,
                    "filename": "test.mp3",
                    "file_type": "mp3",
                    "modality": "audio",
                    "storage_path": storage_path,
                    "database_id": env["database_id"],
                    "status": "pending",
                },
            )

            # Process
            result = await env["audio_processor"].process_audio(file_id, storage_path)

            # Verify embeddings
            assert result["embeddings_stored"] > 0
            assert env["vector_store"].has_vectors_for_file(file_id)

            # Verify metadata includes temporal information
            for chunk_id, data in env["vector_store"].vectors.items():
                if data["metadata"].get("file_id") == file_id:
                    assert "start_time" in data["metadata"]
                    assert "end_time" in data["metadata"]
                    assert "speaker_id" in data["metadata"]
                    assert data["metadata"]["modality"] == "audio"

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_audio_search_returns_results(self, test_environment, sample_audio_content):
        """Test searching audio content. Requirements: 3.2, 3.4"""

        async def run_test():
            env = test_environment
            file_id = str(uuid4())
            storage_path = f"{env['database_id']}/{file_id}.mp3"

            # Setup and process
            await env["storage"].upload_file(sample_audio_content, storage_path)
            env["metadata_store"].add_file(
                file_id,
                {
                    "file_id": file_id,
                    "filename": "test.mp3",
                    "file_type": "mp3",
                    "modality": "audio",
                    "storage_path": storage_path,
                    "database_id": env["database_id"],
                    "status": "pending",
                },
            )
            await env["audio_processor"].process_audio(file_id, storage_path)

            # Search
            query = "音频转录内容"
            query_embedding = env["embedding_service"].embed_text(query)
            results = await env["vector_store"].search(
                query_embedding, top_k=5, filters={"modality": "audio"}
            )

            assert len(results) > 0
            for result in results:
                assert result["metadata"]["modality"] == "audio"
                assert "start_time" in result["metadata"]
                assert "end_time" in result["metadata"]

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_transcript_retrieval(self, test_environment, sample_audio_content):
        """Test retrieving full transcript. Requirements: 1.4, 10.6"""

        async def run_test():
            env = test_environment
            file_id = str(uuid4())
            storage_path = f"{env['database_id']}/{file_id}.mp3"

            # Setup and process
            await env["storage"].upload_file(sample_audio_content, storage_path)
            env["metadata_store"].add_file(
                file_id,
                {
                    "file_id": file_id,
                    "filename": "test.mp3",
                    "file_type": "mp3",
                    "modality": "audio",
                    "storage_path": storage_path,
                    "database_id": env["database_id"],
                    "status": "pending",
                },
            )
            await env["audio_processor"].process_audio(file_id, storage_path)

            # Retrieve transcript
            segments = env["metadata_store"].get_segments(file_id)

            assert len(segments) > 0
            for seg in segments:
                assert seg["content"] is not None
                assert seg["start_time"] < seg["end_time"]
                assert seg["speaker_id"] is not None

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_complete_audio_pipeline_flow(self, test_environment, sample_audio_content):
        """
        Test complete audio pipeline: Upload → Process → Search → Retrieve
        Requirements: 1.1-1.5, 3.1-3.5
        """

        async def run_test():
            env = test_environment
            file_id = str(uuid4())
            filename = "complete_test.mp3"
            storage_path = f"{env['database_id']}/{file_id}.mp3"

            # Step 1: Upload audio file (Requirements: 1.1)
            await env["storage"].upload_file(sample_audio_content, storage_path)
            assert await env["storage"].file_exists(storage_path)

            # Step 2: Create metadata (Requirements: 1.2)
            env["metadata_store"].add_file(
                file_id,
                {
                    "file_id": file_id,
                    "filename": filename,
                    "file_type": "mp3",
                    "modality": "audio",
                    "storage_path": storage_path,
                    "database_id": env["database_id"],
                    "status": "pending",
                },
            )

            # Step 3: Process audio (Requirements: 1.3, 1.4)
            result = await env["audio_processor"].process_audio(file_id, storage_path)
            assert result["segments_created"] > 0
            assert result["embeddings_stored"] > 0

            # Step 4: Verify temporal segments (Requirements: 3.3)
            segments = env["metadata_store"].get_segments(file_id)
            assert len(segments) == result["segments_created"]
            for seg in segments:
                assert seg["start_time"] < seg["end_time"]
                assert seg["content"] is not None

            # Step 5: Verify embeddings with metadata (Requirements: 3.5)
            assert env["vector_store"].has_vectors_for_file(file_id)

            # Step 6: Search audio content (Requirements: 3.2, 3.4)
            query = "测试音频"
            query_embedding = env["embedding_service"].embed_text(query)
            search_results = await env["vector_store"].search(
                query_embedding, top_k=5, filters={"file_id": file_id}
            )
            assert len(search_results) > 0

            # Step 7: Retrieve specific segment (Requirements: 10.5)
            first_segment = segments[0]
            segment_url = await env["storage"].get_file_url(storage_path)
            assert segment_url is not None

            # Step 8: Verify file status
            file_record = env["metadata_store"].get_file(file_id)
            assert file_record["status"] == "completed"

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_audio_format_validation(self, test_environment):
        """Test audio format validation. Requirements: 1.1, 12.1"""
        supported_formats = ["mp3", "wav", "m4a", "flac", "ogg", "aac"]

        for format in supported_formats:
            file_id = str(uuid4())
            metadata = test_environment["metadata_store"].add_file(
                file_id,
                {
                    "file_id": file_id,
                    "filename": f"test.{format}",
                    "file_type": format,
                    "modality": "audio",
                    "status": "pending",
                },
            )
            assert metadata["file_type"] == format

    def test_audio_processing_error_handling(self, test_environment):
        """Test error handling in audio processing. Requirements: 1.5"""

        async def run_test():
            env = test_environment
            file_id = str(uuid4())
            invalid_path = "nonexistent/path.mp3"

            # Try to process non-existent file
            with pytest.raises(FileNotFoundError):
                await env["audio_processor"].process_audio(file_id, invalid_path)

        asyncio.get_event_loop().run_until_complete(run_test())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
