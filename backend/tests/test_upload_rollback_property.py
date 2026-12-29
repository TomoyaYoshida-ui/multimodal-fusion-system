"""
Property-based tests for upload transaction rollback

Feature: multimodal-fusion-system, Property 4: 上传事务回滚
Validates: Requirements 1.5

Property: For any failed upload, the system state should be identical to
the state before the upload attempt (no files in storage, no metadata records).
"""

import asyncio
import copy
from typing import Dict, Optional, Set
from uuid import uuid4

from hypothesis import assume, given, settings
from hypothesis import strategies as st


# Mock storage that can simulate failures
class MockStorageWithFailure:
    """Mock storage that can simulate failures"""

    def __init__(self, fail_on_upload: bool = False):
        self.files: Dict[str, bytes] = {}
        self.fail_on_upload = fail_on_upload

    async def upload_file(self, content: bytes, path: str) -> str:
        if self.fail_on_upload:
            raise RuntimeError("Simulated storage failure")
        self.files[path] = content
        return path

    async def delete_file(self, path: str) -> bool:
        if path in self.files:
            del self.files[path]
            return True
        return False

    async def file_exists(self, path: str) -> bool:
        return path in self.files

    def get_state(self) -> Set[str]:
        """Get current state (set of file paths)"""
        return set(self.files.keys())


# Mock metadata store that can simulate failures
class MockMetadataStoreWithFailure:
    """Mock metadata store that can simulate failures"""

    def __init__(self, fail_on_add: bool = False):
        self.records: Dict[str, dict] = {}
        self.fail_on_add = fail_on_add

    def add(self, file_id: str, metadata: dict):
        if self.fail_on_add:
            raise RuntimeError("Simulated metadata failure")
        self.records[file_id] = metadata

    def get(self, file_id: str) -> Optional[dict]:
        return self.records.get(file_id)

    def delete(self, file_id: str) -> bool:
        if file_id in self.records:
            del self.records[file_id]
            return True
        return False

    def get_state(self) -> Set[str]:
        """Get current state (set of file IDs)"""
        return set(self.records.keys())


class FileManagerWithRollback:
    """File manager with transaction rollback support"""

    def __init__(
        self,
        storage: MockStorageWithFailure,
        metadata_store: MockMetadataStoreWithFailure,
    ):
        self.storage = storage
        self.metadata_store = metadata_store

    async def upload(self, content: bytes, filename: str, database_id: str) -> str:
        """
        Upload file with transaction rollback on failure.

        If metadata creation fails after storage upload,
        the storage file is deleted to maintain consistency.
        """
        file_id = str(uuid4())
        storage_path = f"{database_id}/{file_id}"

        # Step 1: Upload to storage
        storage_path_saved = None
        try:
            storage_path_saved = await self.storage.upload_file(content, storage_path)
        except Exception as e:
            # Storage failed - nothing to rollback
            raise RuntimeError(f"Storage upload failed: {e}")

        # Step 2: Create metadata
        try:
            self.metadata_store.add(
                file_id,
                {
                    "file_id": file_id,
                    "filename": filename,
                    "storage_path": storage_path_saved,
                    "database_id": database_id,
                    "size": len(content),
                },
            )
        except Exception as e:
            # Metadata failed - rollback storage
            if storage_path_saved:
                try:
                    await self.storage.delete_file(storage_path_saved)
                except Exception:
                    pass  # Best effort cleanup
            raise RuntimeError(f"Metadata creation failed: {e}")

        return file_id


class TestUploadTransactionRollback:
    """Property tests for upload transaction rollback"""

    @given(
        content=st.binary(min_size=1, max_size=500),
        filename=st.text(min_size=1, max_size=30).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_storage_failure_leaves_no_trace(
        self, content: bytes, filename: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 4: 上传事务回滚
        Validates: Requirements 1.5

        When storage upload fails, no data should be left in storage or metadata.
        """

        async def run_test():
            # Create storage that will fail
            storage = MockStorageWithFailure(fail_on_upload=True)
            metadata_store = MockMetadataStoreWithFailure(fail_on_add=False)
            manager = FileManagerWithRollback(storage, metadata_store)

            # Record initial state
            initial_storage_state = storage.get_state()
            initial_metadata_state = metadata_store.get_state()

            # Attempt upload (should fail)
            try:
                await manager.upload(content, filename, database_id)
                assert False, "Upload should have failed"
            except RuntimeError:
                pass  # Expected

            # Verify state is unchanged
            assert (
                storage.get_state() == initial_storage_state
            ), "Storage state should be unchanged after failed upload"
            assert (
                metadata_store.get_state() == initial_metadata_state
            ), "Metadata state should be unchanged after failed upload"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        content=st.binary(min_size=1, max_size=500),
        filename=st.text(min_size=1, max_size=30).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_metadata_failure_rolls_back_storage(
        self, content: bytes, filename: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 4: 上传事务回滚
        Validates: Requirements 1.5

        When metadata creation fails after storage upload,
        the storage file should be deleted (rolled back).
        """

        async def run_test():
            # Create metadata store that will fail
            storage = MockStorageWithFailure(fail_on_upload=False)
            metadata_store = MockMetadataStoreWithFailure(fail_on_add=True)
            manager = FileManagerWithRollback(storage, metadata_store)

            # Record initial state
            initial_storage_state = storage.get_state()
            initial_metadata_state = metadata_store.get_state()

            # Attempt upload (should fail at metadata step)
            try:
                await manager.upload(content, filename, database_id)
                assert False, "Upload should have failed"
            except RuntimeError:
                pass  # Expected

            # Verify state is rolled back
            assert (
                storage.get_state() == initial_storage_state
            ), "Storage should be rolled back after metadata failure"
            assert (
                metadata_store.get_state() == initial_metadata_state
            ), "Metadata state should be unchanged after failed upload"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        existing_files=st.lists(
            st.tuples(
                st.binary(min_size=1, max_size=200),
                st.text(min_size=1, max_size=20).filter(
                    lambda x: x.strip() and "/" not in x
                ),
            ),
            min_size=1,
            max_size=5,
        ),
        new_content=st.binary(min_size=1, max_size=200),
        new_filename=st.text(min_size=1, max_size=20).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_failed_upload_does_not_affect_existing_files(
        self,
        existing_files: list,
        new_content: bytes,
        new_filename: str,
        database_id: str,
    ):
        """
        Feature: multimodal-fusion-system, Property 4: 上传事务回滚
        Validates: Requirements 1.5

        A failed upload should not affect any existing files in the system.
        """

        async def run_test():
            # Create normal storage and metadata store
            storage = MockStorageWithFailure(fail_on_upload=False)
            metadata_store = MockMetadataStoreWithFailure(fail_on_add=False)
            manager = FileManagerWithRollback(storage, metadata_store)

            # Upload existing files
            existing_file_ids = []
            for content, filename in existing_files:
                file_id = await manager.upload(content, filename, database_id)
                existing_file_ids.append(file_id)

            # Record state after existing uploads
            state_after_existing = {
                "storage": storage.get_state().copy(),
                "metadata": metadata_store.get_state().copy(),
            }

            # Now make metadata store fail for new upload
            metadata_store.fail_on_add = True

            # Attempt new upload (should fail)
            try:
                await manager.upload(new_content, new_filename, database_id)
                assert False, "Upload should have failed"
            except RuntimeError:
                pass  # Expected

            # Verify existing files are unchanged
            assert (
                storage.get_state() == state_after_existing["storage"]
            ), "Existing storage files should be unchanged"
            assert (
                metadata_store.get_state() == state_after_existing["metadata"]
            ), "Existing metadata should be unchanged"

            # Verify all existing files still accessible
            for file_id in existing_file_ids:
                metadata = metadata_store.get(file_id)
                assert (
                    metadata is not None
                ), f"Existing file {file_id} should still exist"
                assert await storage.file_exists(
                    metadata["storage_path"]
                ), f"Storage for {file_id} should still exist"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        content=st.binary(min_size=1, max_size=500),
        filename=st.text(min_size=1, max_size=30).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_successful_upload_creates_both(
        self, content: bytes, filename: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 4: 上传事务回滚
        Validates: Requirements 1.5

        A successful upload should create both storage file and metadata.
        """

        async def run_test():
            storage = MockStorageWithFailure(fail_on_upload=False)
            metadata_store = MockMetadataStoreWithFailure(fail_on_add=False)
            manager = FileManagerWithRollback(storage, metadata_store)

            # Record initial state
            initial_storage_count = len(storage.get_state())
            initial_metadata_count = len(metadata_store.get_state())

            # Upload file
            file_id = await manager.upload(content, filename, database_id)

            # Verify both storage and metadata were created
            assert (
                len(storage.get_state()) == initial_storage_count + 1
            ), "Storage should have one more file"
            assert (
                len(metadata_store.get_state()) == initial_metadata_count + 1
            ), "Metadata should have one more record"

            # Verify metadata points to existing storage
            metadata = metadata_store.get(file_id)
            assert metadata is not None
            assert await storage.file_exists(metadata["storage_path"])

        asyncio.get_event_loop().run_until_complete(run_test())
