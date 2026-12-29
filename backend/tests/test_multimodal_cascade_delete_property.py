"""
Property-based tests for multimodal cascade delete completeness

Feature: multimodal-fusion-system, Property 11: Cascade Delete Completeness
Validates: Requirements 8.4

Property: For any deleted multimodal file (audio/video), after deletion completes:
- The file should not exist in storage
- The file metadata should not exist in database
- All temporal segments should be deleted
- All chunks should be deleted
- All embeddings should be deleted from vector store
- All extracted frames/audio tracks should be deleted from storage
- All knowledge graph entities should be cleaned up
"""

import asyncio
from typing import Any, Dict, List, Optional
from uuid import uuid4

from hypothesis import given, settings
from hypothesis import strategies as st


# Mock storage for testing
class MockStorage:
    """Mock storage for testing"""

    def __init__(self):
        self.files = {}
        self.directories = {}  # Track directories for video frames/audio

    async def upload_file(self, content: bytes, path: str) -> str:
        self.files[path] = content
        return path

    async def delete_file(self, path: str) -> bool:
        if path in self.files:
            del self.files[path]
            return True
        return False

    async def file_exists(self, path: str) -> bool:
        return path in self.files

    def create_directory(self, path: str):
        """Simulate creating a directory for extracted content"""
        self.directories[path] = []

    def add_to_directory(self, dir_path: str, file_path: str):
        """Add a file to a directory"""
        if dir_path not in self.directories:
            self.directories[dir_path] = []
        self.directories[dir_path].append(file_path)

    def delete_directory(self, dir_path: str) -> bool:
        """Delete a directory and all its contents"""
        if dir_path in self.directories:
            del self.directories[dir_path]
            return True
        return False

    def directory_exists(self, dir_path: str) -> bool:
        return dir_path in self.directories


# Mock metadata store for testing
class MockMetadataStore:
    """Mock metadata store for testing"""

    def __init__(self):
        self.files = {}
        self.chunks = {}  # file_id -> list of chunks
        self.temporal_segments = {}  # file_id -> list of segments

    def add_file(self, file_id: str, metadata: dict):
        self.files[file_id] = metadata
        self.chunks[file_id] = []
        self.temporal_segments[file_id] = []

    def add_chunk(
        self, file_id: str, chunk_id: str, content: str, modality: str = "text"
    ):
        if file_id in self.chunks:
            self.chunks[file_id].append(
                {"chunk_id": chunk_id, "content": content, "modality": modality}
            )

    def add_temporal_segment(
        self,
        file_id: str,
        segment_id: str,
        start_time: float,
        end_time: float,
        content: str,
        modality: str,
    ):
        if file_id in self.temporal_segments:
            self.temporal_segments[file_id].append(
                {
                    "segment_id": segment_id,
                    "start_time": start_time,
                    "end_time": end_time,
                    "content": content,
                    "modality": modality,
                }
            )

    def get_file(self, file_id: str) -> Optional[dict]:
        return self.files.get(file_id)

    def get_chunks(self, file_id: str) -> List[dict]:
        return self.chunks.get(file_id, [])

    def get_temporal_segments(self, file_id: str) -> List[dict]:
        return self.temporal_segments.get(file_id, [])

    def delete_file(self, file_id: str) -> bool:
        if file_id in self.files:
            del self.files[file_id]
            if file_id in self.chunks:
                del self.chunks[file_id]
            if file_id in self.temporal_segments:
                del self.temporal_segments[file_id]
            return True
        return False

    def file_exists(self, file_id: str) -> bool:
        return file_id in self.files


# Mock vector store for testing
class MockVectorStore:
    """Mock vector store for testing"""

    def __init__(self):
        self.vectors = {}  # chunk_id -> vector data
        self.file_vectors = {}  # file_id -> list of chunk_ids

    def add_vector(
        self,
        chunk_id: str,
        file_id: str,
        vector: List[float],
        content: str,
        modality: str = "text",
    ):
        self.vectors[chunk_id] = {
            "chunk_id": chunk_id,
            "file_id": file_id,
            "vector": vector,
            "content": content,
            "modality": modality,
        }
        if file_id not in self.file_vectors:
            self.file_vectors[file_id] = []
        self.file_vectors[file_id].append(chunk_id)

    def delete_by_file_id(self, file_id: str):
        if file_id in self.file_vectors:
            for chunk_id in self.file_vectors[file_id]:
                if chunk_id in self.vectors:
                    del self.vectors[chunk_id]
            del self.file_vectors[file_id]

    def get_vectors_by_file_id(self, file_id: str) -> List[dict]:
        if file_id not in self.file_vectors:
            return []
        return [
            self.vectors[cid]
            for cid in self.file_vectors[file_id]
            if cid in self.vectors
        ]

    def has_vectors_for_file(self, file_id: str) -> bool:
        return file_id in self.file_vectors and len(self.file_vectors[file_id]) > 0


# Mock knowledge graph store for testing
class MockKnowledgeGraph:
    """Mock knowledge graph for testing"""

    def __init__(self):
        self.entities = {}  # entity_id -> entity data
        self.file_entities = {}  # file_id -> list of entity_ids

    def add_entity(self, entity_id: str, file_id: str, name: str, entity_type: str):
        self.entities[entity_id] = {
            "entity_id": entity_id,
            "file_id": file_id,
            "name": name,
            "type": entity_type,
        }
        if file_id not in self.file_entities:
            self.file_entities[file_id] = []
        self.file_entities[file_id].append(entity_id)

    def delete_by_file_id(self, file_id: str) -> int:
        if file_id not in self.file_entities:
            return 0

        count = 0
        for entity_id in self.file_entities[file_id]:
            if entity_id in self.entities:
                del self.entities[entity_id]
                count += 1
        del self.file_entities[file_id]
        return count

    def has_entities_for_file(self, file_id: str) -> bool:
        return file_id in self.file_entities and len(self.file_entities[file_id]) > 0


class MultimodalFileManager:
    """File manager with multimodal cascade delete support"""

    def __init__(
        self,
        storage: MockStorage,
        metadata_store: MockMetadataStore,
        vector_store: MockVectorStore,
        knowledge_graph: MockKnowledgeGraph,
    ):
        self.storage = storage
        self.metadata_store = metadata_store
        self.vector_store = vector_store
        self.knowledge_graph = knowledge_graph

    async def upload_and_process_multimodal(
        self,
        content: bytes,
        filename: str,
        database_id: str,
        modality: str,
        chunks: List[str],
        temporal_segments: List[Dict[str, Any]] = None,
        entities: List[Dict[str, str]] = None,
    ) -> str:
        """Upload and process multimodal file"""
        file_id = str(uuid4())
        storage_path = f"{database_id}/{file_id}"

        # Upload to storage
        await self.storage.upload_file(content, storage_path)

        # Create metadata
        self.metadata_store.add_file(
            file_id,
            {
                "file_id": file_id,
                "filename": filename,
                "storage_path": storage_path,
                "database_id": database_id,
                "modality": modality,
            },
        )

        # For video files, simulate extracted audio track
        if modality == "video":
            audio_path = f"{database_id}/{file_id}_audio"

            # Simulate extracted audio track
            await self.storage.upload_file(b"audio_data", audio_path)

        # Create temporal segments for audio/video
        if temporal_segments:
            for seg in temporal_segments:
                self.metadata_store.add_temporal_segment(
                    file_id=file_id,
                    segment_id=seg["segment_id"],
                    start_time=seg["start_time"],
                    end_time=seg["end_time"],
                    content=seg["content"],
                    modality=modality,
                )

        # Create chunks and vectors
        for i, chunk_content in enumerate(chunks):
            chunk_id = f"{file_id}_chunk_{i}"
            self.metadata_store.add_chunk(file_id, chunk_id, chunk_content, modality)
            # Create mock vector
            self.vector_store.add_vector(
                chunk_id=chunk_id,
                file_id=file_id,
                vector=[float(i)] * 10,
                content=chunk_content,
                modality=modality,
            )

        # Create knowledge graph entities
        if entities:
            for entity in entities:
                entity_id = str(uuid4())
                self.knowledge_graph.add_entity(
                    entity_id=entity_id,
                    file_id=file_id,
                    name=entity["name"],
                    entity_type=entity["type"],
                )

        return file_id

    async def delete_file(self, file_id: str) -> bool:
        """Delete file with cascade delete for multimodal content"""
        metadata = self.metadata_store.get_file(file_id)
        if not metadata:
            return False

        # 1. Delete vectors from vector store
        self.vector_store.delete_by_file_id(file_id)

        # 2. Delete file from storage
        await self.storage.delete_file(metadata["storage_path"])

        # 3. For video files, delete extracted frames and audio
        if metadata.get("modality") == "video":
            audio_path = f"{metadata['database_id']}/{file_id}_audio"

            await self.storage.delete_file(audio_path)

        # 4. Delete knowledge graph entities
        self.knowledge_graph.delete_by_file_id(file_id)

        # 5. Delete metadata (cascades to chunks and temporal segments)
        self.metadata_store.delete_file(file_id)

        return True


class TestMultimodalCascadeDeleteCompleteness:
    """Property tests for multimodal cascade delete completeness"""

    @given(
        content=st.binary(min_size=1, max_size=500),
        filename=st.text(min_size=1, max_size=30).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
        modality=st.sampled_from(["audio", "video"]),
        chunks=st.lists(
            st.text(min_size=1, max_size=100).filter(lambda x: x.strip()),
            min_size=1,
            max_size=5,
        ),
        num_segments=st.integers(min_value=1, max_value=5),
        num_entities=st.integers(min_value=0, max_value=3),
    )
    @settings(max_examples=100)
    def test_multimodal_cascade_delete_removes_all_data(
        self,
        content: bytes,
        filename: str,
        database_id: str,
        modality: str,
        chunks: List[str],
        num_segments: int,
        num_entities: int,
    ):
        """
        Feature: multimodal-fusion-system, Property 11: Cascade Delete Completeness
        Validates: Requirements 8.4

        For any deleted multimodal file, all associated data should be removed.
        """

        async def run_test():
            storage = MockStorage()
            metadata_store = MockMetadataStore()
            vector_store = MockVectorStore()
            knowledge_graph = MockKnowledgeGraph()
            manager = MultimodalFileManager(
                storage, metadata_store, vector_store, knowledge_graph
            )

            # Create temporal segments
            temporal_segments = []
            for i in range(num_segments):
                temporal_segments.append(
                    {
                        "segment_id": str(uuid4()),
                        "start_time": float(i * 10),
                        "end_time": float((i + 1) * 10),
                        "content": f"Segment {i} content",
                    }
                )

            # Create entities
            entities = []
            for i in range(num_entities):
                entities.append({"name": f"Entity_{i}", "type": "concept"})

            # Upload and process file
            file_id = await manager.upload_and_process_multimodal(
                content,
                filename,
                database_id,
                modality,
                chunks,
                temporal_segments,
                entities,
            )

            # Verify everything exists before delete
            metadata = metadata_store.get_file(file_id)
            assert metadata is not None, "Metadata should exist before delete"

            storage_exists = await storage.file_exists(metadata["storage_path"])
            assert storage_exists, "Storage should exist before delete"

            has_vectors = vector_store.has_vectors_for_file(file_id)
            assert has_vectors, "Vectors should exist before delete"

            stored_chunks = metadata_store.get_chunks(file_id)
            assert len(stored_chunks) == len(
                chunks
            ), "Chunks should exist before delete"

            stored_segments = metadata_store.get_temporal_segments(file_id)
            assert (
                len(stored_segments) == num_segments
            ), "Temporal segments should exist before delete"

            # For video, verify extracted content exists
            if modality == "video":
                audio_path = f"{database_id}/{file_id}_audio"
                assert await storage.file_exists(audio_path), "Audio track should exist"

            # Verify entities exist
            if num_entities > 0:
                assert knowledge_graph.has_entities_for_file(
                    file_id
                ), "Entities should exist before delete"

            # Delete file
            result = await manager.delete_file(file_id)
            assert result, "Delete should succeed"

            # Verify everything is removed after delete
            assert (
                metadata_store.get_file(file_id) is None
            ), "Metadata should not exist after delete"

            assert not await storage.file_exists(
                metadata["storage_path"]
            ), "Storage file should not exist after delete"

            assert not vector_store.has_vectors_for_file(
                file_id
            ), "Vectors should not exist after delete"

            assert (
                len(metadata_store.get_chunks(file_id)) == 0
            ), "Chunks should not exist after delete"

            assert (
                len(metadata_store.get_temporal_segments(file_id)) == 0
            ), "Temporal segments should not exist after delete"

            # For video, verify extracted content is deleted
            if modality == "video":
                audio_path = f"{database_id}/{file_id}_audio"
                assert not await storage.file_exists(
                    audio_path
                ), "Audio track should not exist after delete"

            # Verify entities are deleted
            assert not knowledge_graph.has_entities_for_file(
                file_id
            ), "Entities should not exist after delete"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        files_data=st.lists(
            st.tuples(
                st.binary(min_size=1, max_size=200),
                st.text(min_size=1, max_size=20).filter(
                    lambda x: x.strip() and "/" not in x
                ),
                st.sampled_from(["audio", "video"]),
                st.lists(
                    st.text(min_size=1, max_size=50).filter(lambda x: x.strip()),
                    min_size=1,
                    max_size=3,
                ),
                st.integers(min_value=1, max_value=3),
            ),
            min_size=2,
            max_size=4,
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_multimodal_cascade_delete_does_not_affect_other_files(
        self, files_data: List[tuple], database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 11: Cascade Delete Completeness
        Validates: Requirements 8.4

        Deleting one multimodal file should not affect other files' data.
        """

        async def run_test():
            storage = MockStorage()
            metadata_store = MockMetadataStore()
            vector_store = MockVectorStore()
            knowledge_graph = MockKnowledgeGraph()
            manager = MultimodalFileManager(
                storage, metadata_store, vector_store, knowledge_graph
            )

            # Upload multiple files
            file_ids = []
            for content, filename, modality, chunks, num_segments in files_data:
                temporal_segments = []
                for i in range(num_segments):
                    temporal_segments.append(
                        {
                            "segment_id": str(uuid4()),
                            "start_time": float(i * 10),
                            "end_time": float((i + 1) * 10),
                            "content": f"Segment {i}",
                        }
                    )

                file_id = await manager.upload_and_process_multimodal(
                    content, filename, database_id, modality, chunks, temporal_segments
                )
                file_ids.append((file_id, modality))

            # Delete first file
            deleted_file_id, deleted_modality = file_ids[0]
            await manager.delete_file(deleted_file_id)

            # Verify deleted file is gone
            assert metadata_store.get_file(deleted_file_id) is None
            assert not vector_store.has_vectors_for_file(deleted_file_id)
            assert len(metadata_store.get_temporal_segments(deleted_file_id)) == 0

            # Verify other files still exist
            for file_id, modality in file_ids[1:]:
                metadata = metadata_store.get_file(file_id)
                assert metadata is not None, f"File {file_id} should still exist"

                storage_exists = await storage.file_exists(metadata["storage_path"])
                assert storage_exists, f"Storage for {file_id} should still exist"

                has_vectors = vector_store.has_vectors_for_file(file_id)
                assert has_vectors, f"Vectors for {file_id} should still exist"

                segments = metadata_store.get_temporal_segments(file_id)
                assert (
                    len(segments) > 0
                ), f"Temporal segments for {file_id} should still exist"

                # For video, verify extracted content still exists
                if modality == "video":
                    audio_path = f"{database_id}/{file_id}_audio"
                    assert await storage.file_exists(
                        audio_path
                    ), f"Audio track for {file_id} should still exist"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        content=st.binary(min_size=1, max_size=500),
        filename=st.text(min_size=1, max_size=30).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
        modality=st.sampled_from(["audio", "video"]),
        chunks=st.lists(
            st.text(min_size=1, max_size=100).filter(lambda x: x.strip()),
            min_size=1,
            max_size=5,
        ),
    )
    @settings(max_examples=100)
    def test_delete_nonexistent_multimodal_file_returns_false(
        self,
        content: bytes,
        filename: str,
        database_id: str,
        modality: str,
        chunks: List[str],
    ):
        """
        Feature: multimodal-fusion-system, Property 11: Cascade Delete Completeness
        Validates: Requirements 8.4

        Deleting a non-existent multimodal file should return False.
        """

        async def run_test():
            storage = MockStorage()
            metadata_store = MockMetadataStore()
            vector_store = MockVectorStore()
            knowledge_graph = MockKnowledgeGraph()
            manager = MultimodalFileManager(
                storage, metadata_store, vector_store, knowledge_graph
            )

            # Upload a file
            temporal_segments = [
                {
                    "segment_id": str(uuid4()),
                    "start_time": 0.0,
                    "end_time": 10.0,
                    "content": "Test segment",
                }
            ]

            file_id = await manager.upload_and_process_multimodal(
                content, filename, database_id, modality, chunks, temporal_segments
            )

            # Try to delete non-existent file
            fake_file_id = str(uuid4())
            result = await manager.delete_file(fake_file_id)
            assert not result, "Deleting non-existent file should return False"

            # Verify original file still exists
            assert metadata_store.get_file(file_id) is not None
            assert vector_store.has_vectors_for_file(file_id)
            assert len(metadata_store.get_temporal_segments(file_id)) > 0

        asyncio.get_event_loop().run_until_complete(run_test())
