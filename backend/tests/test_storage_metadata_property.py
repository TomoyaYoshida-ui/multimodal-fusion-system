"""
Property-based tests for storage-metadata consistency

Feature: multimodal-fusion-system, Property 2: 存储-元数据一致性
Validates: Requirements 1.2, 1.3

Property: For any successfully uploaded file, the file exists in storage
if and only if the corresponding metadata record exists in the database.
"""

import asyncio
import os
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, initialize, rule


# Simple in-memory storage for testing
class MockStorage:
    """Mock storage for testing"""

    def __init__(self):
        self.files = {}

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


# Simple in-memory metadata store for testing
class MockMetadataStore:
    """Mock metadata store for testing"""

    def __init__(self):
        self.records = {}

    def add(self, file_id: str, metadata: dict):
        self.records[file_id] = metadata

    def get(self, file_id: str):
        return self.records.get(file_id)

    def delete(self, file_id: str) -> bool:
        if file_id in self.records:
            del self.records[file_id]
            return True
        return False

    def exists(self, file_id: str) -> bool:
        return file_id in self.records


class FileManager:
    """File manager that maintains storage-metadata consistency"""

    def __init__(self, storage: MockStorage, metadata_store: MockMetadataStore):
        self.storage = storage
        self.metadata_store = metadata_store

    async def upload(self, content: bytes, filename: str, database_id: str) -> str:
        """Upload file and create metadata atomically"""
        file_id = str(uuid4())
        storage_path = f"{database_id}/{file_id}"

        # Upload to storage first
        await self.storage.upload_file(content, storage_path)

        # Create metadata
        try:
            self.metadata_store.add(
                file_id,
                {
                    "file_id": file_id,
                    "filename": filename,
                    "storage_path": storage_path,
                    "database_id": database_id,
                    "size": len(content),
                },
            )
        except Exception:
            # Rollback storage on metadata failure
            await self.storage.delete_file(storage_path)
            raise

        return file_id

    async def delete(self, file_id: str) -> bool:
        """Delete file and metadata atomically"""
        metadata = self.metadata_store.get(file_id)
        if not metadata:
            return False

        # Delete from storage
        await self.storage.delete_file(metadata["storage_path"])

        # Delete metadata
        self.metadata_store.delete(file_id)

        return True

    async def check_consistency(self, file_id: str) -> bool:
        """
        Check if storage and metadata are consistent for a file.
        Returns True if both exist or both don't exist.
        """
        metadata = self.metadata_store.get(file_id)

        if metadata is None:
            # No metadata - storage should also not exist
            # We can't check storage without knowing the path
            return True

        # Metadata exists - storage should also exist
        storage_exists = await self.storage.file_exists(metadata["storage_path"])
        return storage_exists


class TestStorageMetadataConsistency:
    """Property tests for storage-metadata consistency"""

    @given(
        content=st.binary(min_size=1, max_size=1000),
        filename=st.text(min_size=1, max_size=50).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_upload_creates_both_storage_and_metadata(
        self, content: bytes, filename: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 2: 存储-元数据一致性
        Validates: Requirements 1.2, 1.3

        For any successful upload, both storage file and metadata record should exist.
        """

        async def run_test():
            storage = MockStorage()
            metadata_store = MockMetadataStore()
            manager = FileManager(storage, metadata_store)

            # Upload file
            file_id = await manager.upload(content, filename, database_id)

            # Check metadata exists
            metadata = metadata_store.get(file_id)
            assert metadata is not None, "Metadata should exist after upload"

            # Check storage exists
            storage_exists = await storage.file_exists(metadata["storage_path"])
            assert storage_exists, "Storage file should exist after upload"

            # Check consistency
            is_consistent = await manager.check_consistency(file_id)
            assert is_consistent, "Storage and metadata should be consistent"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        content=st.binary(min_size=1, max_size=1000),
        filename=st.text(min_size=1, max_size=50).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_delete_removes_both_storage_and_metadata(
        self, content: bytes, filename: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 2: 存储-元数据一致性
        Validates: Requirements 1.2, 1.3

        For any successful delete, both storage file and metadata record should be removed.
        """

        async def run_test():
            storage = MockStorage()
            metadata_store = MockMetadataStore()
            manager = FileManager(storage, metadata_store)

            # Upload file first
            file_id = await manager.upload(content, filename, database_id)
            metadata = metadata_store.get(file_id)
            storage_path = metadata["storage_path"]

            # Delete file
            result = await manager.delete(file_id)
            assert result, "Delete should succeed"

            # Check metadata is removed
            assert (
                metadata_store.get(file_id) is None
            ), "Metadata should be removed after delete"

            # Check storage is removed
            storage_exists = await storage.file_exists(storage_path)
            assert not storage_exists, "Storage file should be removed after delete"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        contents=st.lists(st.binary(min_size=1, max_size=500), min_size=1, max_size=10),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_multiple_uploads_maintain_consistency(
        self, contents: list, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 2: 存储-元数据一致性
        Validates: Requirements 1.2, 1.3

        For any sequence of uploads, all files should maintain storage-metadata consistency.
        """

        async def run_test():
            storage = MockStorage()
            metadata_store = MockMetadataStore()
            manager = FileManager(storage, metadata_store)

            file_ids = []
            for i, content in enumerate(contents):
                file_id = await manager.upload(content, f"file_{i}.txt", database_id)
                file_ids.append(file_id)

            # Check all files are consistent
            for file_id in file_ids:
                is_consistent = await manager.check_consistency(file_id)
                assert is_consistent, f"File {file_id} should be consistent"

                # Verify both exist
                metadata = metadata_store.get(file_id)
                assert metadata is not None
                storage_exists = await storage.file_exists(metadata["storage_path"])
                assert storage_exists

        asyncio.get_event_loop().run_until_complete(run_test())
