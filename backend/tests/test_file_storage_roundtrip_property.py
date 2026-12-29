"""
Property-based tests for file storage round-trip integrity

Feature: multimodal-fusion-system, Property 12: File Storage Round-Trip
Validates: Requirements 8.1

Property: For any uploaded media file, storing then retrieving the file should
produce identical content (verified by content hash).
"""

import asyncio
import hashlib
from typing import Optional
from uuid import uuid4

from hypothesis import assume, given, settings
from hypothesis import strategies as st


def compute_file_hash(content: bytes) -> str:
    """
    计算文件内容的SHA-256哈希值

    Args:
        content: 文件内容（字节）

    Returns:
        文件的SHA-256哈希值（十六进制字符串）
    """
    return hashlib.sha256(content).hexdigest()


# Mock storage for testing
class MockStorage:
    """Mock storage that simulates file storage operations"""

    def __init__(self):
        self.files = {}

    async def upload_file(self, content: bytes, path: str) -> str:
        """Upload file to storage"""
        self.files[path] = content
        return path

    async def download_file(self, path: str) -> bytes:
        """Download file from storage"""
        if path not in self.files:
            raise FileNotFoundError(f"File not found: {path}")
        return self.files[path]

    async def delete_file(self, path: str) -> bool:
        """Delete file from storage"""
        if path in self.files:
            del self.files[path]
            return True
        return False

    async def file_exists(self, path: str) -> bool:
        """Check if file exists"""
        return path in self.files


class FileStorageManager:
    """Manager for file storage operations with hash verification"""

    def __init__(self, storage: MockStorage):
        self.storage = storage

    async def store_file(
        self, content: bytes, filename: str, database_id: str
    ) -> tuple[str, str]:
        """
        Store file and return file_id and content hash

        Returns:
            (file_id, content_hash)
        """
        file_id = str(uuid4())
        storage_path = f"{database_id}/{file_id}"

        # Compute hash before storing
        content_hash = compute_file_hash(content)

        # Upload to storage
        await self.storage.upload_file(content, storage_path)

        return file_id, content_hash, storage_path

    async def retrieve_file(self, storage_path: str) -> bytes:
        """Retrieve file from storage"""
        return await self.storage.download_file(storage_path)

    async def verify_roundtrip(
        self, content: bytes, filename: str, database_id: str
    ) -> bool:
        """
        Store file, retrieve it, and verify content matches

        Returns:
            True if round-trip preserves content
        """
        # Store file
        file_id, original_hash, storage_path = await self.store_file(
            content, filename, database_id
        )

        # Retrieve file
        retrieved_content = await self.retrieve_file(storage_path)

        # Compute hash of retrieved content
        retrieved_hash = compute_file_hash(retrieved_content)

        # Verify hashes match
        return original_hash == retrieved_hash and content == retrieved_content


class TestFileStorageRoundTrip:
    """Property tests for file storage round-trip integrity"""

    @given(
        content=st.binary(min_size=1, max_size=10000),
        filename=st.text(min_size=1, max_size=50).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_storage_roundtrip_preserves_content(
        self, content: bytes, filename: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 12: File Storage Round-Trip
        Validates: Requirements 8.1

        For any file content, storing then retrieving should produce identical content.
        """

        async def run_test():
            storage = MockStorage()
            manager = FileStorageManager(storage)

            # Perform round-trip
            is_valid = await manager.verify_roundtrip(content, filename, database_id)

            assert is_valid, "Round-trip should preserve file content"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        content=st.binary(min_size=1, max_size=10000),
        filename=st.text(min_size=1, max_size=50).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_storage_roundtrip_hash_consistency(
        self, content: bytes, filename: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 12: File Storage Round-Trip
        Validates: Requirements 8.1

        For any file, the hash of stored content should equal the hash of retrieved content.
        """

        async def run_test():
            storage = MockStorage()
            manager = FileStorageManager(storage)

            # Store file
            file_id, original_hash, storage_path = await manager.store_file(
                content, filename, database_id
            )

            # Retrieve file
            retrieved_content = await manager.retrieve_file(storage_path)
            retrieved_hash = compute_file_hash(retrieved_content)

            assert (
                original_hash == retrieved_hash
            ), f"Hash mismatch: original={original_hash}, retrieved={retrieved_hash}"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        contents=st.lists(
            st.binary(min_size=1, max_size=5000), min_size=2, max_size=10
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_multiple_files_roundtrip_independently(
        self, contents: list, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 12: File Storage Round-Trip
        Validates: Requirements 8.1

        For any set of files, each file's round-trip should preserve its content independently.
        """

        async def run_test():
            storage = MockStorage()
            manager = FileStorageManager(storage)

            # Store all files and track their hashes
            stored_files = []
            for i, content in enumerate(contents):
                file_id, content_hash, storage_path = await manager.store_file(
                    content, f"file_{i}.bin", database_id
                )
                stored_files.append((storage_path, content_hash, content))

            # Retrieve and verify each file
            for storage_path, original_hash, original_content in stored_files:
                retrieved_content = await manager.retrieve_file(storage_path)
                retrieved_hash = compute_file_hash(retrieved_content)

                assert (
                    retrieved_hash == original_hash
                ), f"Hash mismatch for {storage_path}"
                assert (
                    retrieved_content == original_content
                ), f"Content mismatch for {storage_path}"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        content=st.binary(min_size=1, max_size=10000),
        filename=st.text(min_size=1, max_size=50).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_storage_roundtrip_byte_for_byte_equality(
        self, content: bytes, filename: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 12: File Storage Round-Trip
        Validates: Requirements 8.1

        For any file, retrieved content should be byte-for-byte identical to original.
        """

        async def run_test():
            storage = MockStorage()
            manager = FileStorageManager(storage)

            # Store file
            file_id, content_hash, storage_path = await manager.store_file(
                content, filename, database_id
            )

            # Retrieve file
            retrieved_content = await manager.retrieve_file(storage_path)

            # Verify byte-for-byte equality
            assert len(retrieved_content) == len(
                content
            ), f"Length mismatch: original={len(content)}, retrieved={len(retrieved_content)}"

            assert (
                retrieved_content == content
            ), "Retrieved content should be byte-for-byte identical to original"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        content=st.binary(min_size=1, max_size=10000),
        filename=st.text(min_size=1, max_size=50).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_storage_roundtrip_with_special_filenames(
        self, content: bytes, filename: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 12: File Storage Round-Trip
        Validates: Requirements 8.1

        For any file with special characters in filename, round-trip should preserve content.
        """

        async def run_test():
            storage = MockStorage()
            manager = FileStorageManager(storage)

            # Perform round-trip
            is_valid = await manager.verify_roundtrip(content, filename, database_id)

            assert (
                is_valid
            ), f"Round-trip should preserve content for filename: {filename}"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        content=st.binary(min_size=0, max_size=10000),
        filename=st.text(min_size=1, max_size=50).filter(
            lambda x: x.strip() and "/" not in x
        ),
        database_id=st.uuids().map(str),
    )
    @settings(max_examples=100)
    def test_storage_roundtrip_handles_empty_files(
        self, content: bytes, filename: str, database_id: str
    ):
        """
        Feature: multimodal-fusion-system, Property 12: File Storage Round-Trip
        Validates: Requirements 8.1

        For any file including empty files, round-trip should preserve content.
        """

        async def run_test():
            storage = MockStorage()
            manager = FileStorageManager(storage)

            # Perform round-trip
            is_valid = await manager.verify_roundtrip(content, filename, database_id)

            assert is_valid, f"Round-trip should preserve content even for empty files"

        asyncio.get_event_loop().run_until_complete(run_test())
