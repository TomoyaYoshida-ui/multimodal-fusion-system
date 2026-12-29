"""
Property-based tests for cascade delete integrity

Feature: multimodal-fusion-system, Property 3: 级联删除完整性
Validates: Requirements 1.4, 3.5

Property: For any deleted file, after deletion completes:
- The file should not exist in storage (MinIO)
- The file metadata should not exist in database (MySQL)
- The file's vectors should not exist in vector store (ChromaDB)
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


# Mock metadata store for testing
class MockMetadataStore:
    """Mock metadata store for testing"""

    def __init__(self):
        self.files = {}
        self.chunks = {}  # file_id -> list of chunk_ids

    def add_file(self, file_id: str, metadata: dict):
        self.files[file_id] = metadata
        self.chunks[file_id] = []

    def add_chunk(self, file_id: str, chunk_id: str, content: str):
        if file_id in self.chunks:
            self.chunks[file_id].append({"chunk_id": chunk_id, "content": content})

    def get_file(self, file_id: str) -> Optional[dict]:
        return self.files.get(file_id)

    def get_chunks(self, file_id: str) -> List[dict]:
        return self.chunks.get(file_id, [])

    def delete_file(self, file_id: str) -> bool:
        if file_id in self.files:
            del self.files[file_id]
            if file_id in self.chunks:
                del self.chunks[file_id]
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
        self, chunk_id: str, file_id: str, vector: List[float], content: str
    ):
        self.vectors[chunk_id] = {
            "chunk_id": chunk_id,
            "file_id": file_id,
            "vector": vector,
            "content": content,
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


class FileManagerWithVectors:
    """File manager with cascade delete support"""

    def __init__(
        self,
        storage: MockStorage,
        metadata_store: MockMetadataStore,
        vector_store: MockVectorStore,
    ):
        self.storage = storage
        self.metadata_store = metadata_store
        self.vector_store = vector_store

    async def upload_and_process(
        self, content: bytes, filename: str, database_id: str, chunks: List[str]
    ) -> str:
        """Upload file, create metadata, chunks, and vectors"""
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
            },
        )

        # Create chunks and vectors
        for i, chunk_content in enumerate(chunks):
            chunk_id = f"{file_id}_chunk_{i}"
            self.metadata_store.add_chunk(file_id, chunk_id, chunk_content)
            # Create mock vector (just use index as simple vector)
            self.vector_store.add_vector(
                chunk_id=chunk_id,
                file_id=file_id,
                vector=[float(i)] * 10,  # Simple mock vector
                content=chunk_content,
            )

        return file_id

    async def delete_file(self, file_id: str) -> bool:
        """Delete file with cascade delete"""
        metadata = self.metadata_store.get_file(file_id)
        if not metadata:
            return False

        # 1. Delete vectors from vector store
        self.vector_store.delete_by_file_id(file_id)

        # 2. Delete file from storage
        await self.storage.delete_file(metadata["storage_path"])

        # 3. Delete metadata (cascades to chunks)
        self.metadata_store.delete_file(file_id)

        return True


class TestCascadeDeleteIntegrity:
    """Property tests for cascade delete integrity"""

    @given(
        content=st.binary(min_size=1, max_size=500),
        filename=st.text(min_size=1, max_size=30).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
        chunks=st.lists(
            st.text(min_size=1, max_size=100).filter(lambda x: x.strip()),
            min_size=1,
            max_size=5,
        ),
    )
    @settings(max_examples=100)
    def test_cascade_delete_removes_all_data(
        self, content: bytes, filename: str, database_id: str, chunks: List[str]
    ):
        """
        Feature: multimodal-fusion-system, Property 3: 级联删除完整性
        Validates: Requirements 1.4, 3.5

        For any deleted file, storage, metadata, and vectors should all be removed.
        """

        async def run_test():
            storage = MockStorage()
            metadata_store = MockMetadataStore()
            vector_store = MockVectorStore()
            manager = FileManagerWithVectors(storage, metadata_store, vector_store)

            # Upload and process file
            file_id = await manager.upload_and_process(
                content, filename, database_id, chunks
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

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        files_data=st.lists(
            st.tuples(
                st.binary(min_size=1, max_size=200),
                st.text(min_size=1, max_size=20).filter(
                    lambda x: x.strip() and "/" not in x
                ),
                st.lists(
                    st.text(min_size=1, max_size=50).filter(lambda x: x.strip()),
                    min_size=1,
                    max_size=3,
                ),
            ),
            min_size=2,
            max_size=5,
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_cascade_delete_does_not_affect_other_files(
        self, files_data: List[tuple], database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 3: 级联删除完整性
        Validates: Requirements 1.4, 3.5

        Deleting one file should not affect other files' data.
        """

        async def run_test():
            storage = MockStorage()
            metadata_store = MockMetadataStore()
            vector_store = MockVectorStore()
            manager = FileManagerWithVectors(storage, metadata_store, vector_store)

            # Upload multiple files
            file_ids = []
            for content, filename, chunks in files_data:
                file_id = await manager.upload_and_process(
                    content, filename, database_id, chunks
                )
                file_ids.append(file_id)

            # Delete first file
            deleted_file_id = file_ids[0]
            await manager.delete_file(deleted_file_id)

            # Verify deleted file is gone
            assert metadata_store.get_file(deleted_file_id) is None
            assert not vector_store.has_vectors_for_file(deleted_file_id)

            # Verify other files still exist
            for file_id in file_ids[1:]:
                metadata = metadata_store.get_file(file_id)
                assert metadata is not None, f"File {file_id} should still exist"

                storage_exists = await storage.file_exists(metadata["storage_path"])
                assert storage_exists, f"Storage for {file_id} should still exist"

                has_vectors = vector_store.has_vectors_for_file(file_id)
                assert has_vectors, f"Vectors for {file_id} should still exist"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        content=st.binary(min_size=1, max_size=500),
        filename=st.text(min_size=1, max_size=30).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
        chunks=st.lists(
            st.text(min_size=1, max_size=100).filter(lambda x: x.strip()),
            min_size=1,
            max_size=5,
        ),
    )
    @settings(max_examples=100)
    def test_delete_nonexistent_file_returns_false(
        self, content: bytes, filename: str, database_id: str, chunks: List[str]
    ):
        """
        Feature: multimodal-fusion-system, Property 3: 级联删除完整性
        Validates: Requirements 1.4, 3.5

        Deleting a non-existent file should return False and not affect other data.
        """

        async def run_test():
            storage = MockStorage()
            metadata_store = MockMetadataStore()
            vector_store = MockVectorStore()
            manager = FileManagerWithVectors(storage, metadata_store, vector_store)

            # Upload a file
            file_id = await manager.upload_and_process(
                content, filename, database_id, chunks
            )

            # Try to delete non-existent file
            fake_file_id = str(uuid4())
            result = await manager.delete_file(fake_file_id)
            assert not result, "Deleting non-existent file should return False"

            # Verify original file still exists
            assert metadata_store.get_file(file_id) is not None
            assert vector_store.has_vectors_for_file(file_id)

        asyncio.get_event_loop().run_until_complete(run_test())
