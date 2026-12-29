"""
Property-based tests for file hash consistency

Feature: multimodal-fusion-system, Property 1: 文件哈希一致性
Validates: Requirements 1.1

Property: For any file content, computing its hash should produce the same result
every time, and different content should produce different hashes.
"""

import hashlib

from hypothesis import given, settings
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


class TestFileHashConsistency:
    """Property tests for file hash consistency"""

    @given(content=st.binary(min_size=1, max_size=10000))
    @settings(max_examples=100)
    def test_hash_consistency_same_content(self, content: bytes):
        """
        Feature: multimodal-fusion-system, Property 1: 文件哈希一致性
        Validates: Requirements 1.1

        For any file content, computing its hash multiple times should
        always produce the same result.
        """
        hash1 = compute_file_hash(content)
        hash2 = compute_file_hash(content)

        assert hash1 == hash2, "Same content should produce same hash"

    @given(
        content1=st.binary(min_size=1, max_size=5000),
        content2=st.binary(min_size=1, max_size=5000),
    )
    @settings(max_examples=100)
    def test_hash_uniqueness_different_content(self, content1: bytes, content2: bytes):
        """
        Feature: multimodal-fusion-system, Property 1: 文件哈希一致性
        Validates: Requirements 1.1

        For any two different file contents, their hashes should be different.
        """
        # Skip if contents are the same
        if content1 == content2:
            return

        hash1 = compute_file_hash(content1)
        hash2 = compute_file_hash(content2)

        assert hash1 != hash2, "Different content should produce different hashes"

    @given(content=st.binary(min_size=1, max_size=10000))
    @settings(max_examples=100)
    def test_hash_format(self, content: bytes):
        """
        Feature: multimodal-fusion-system, Property 1: 文件哈希一致性
        Validates: Requirements 1.1

        For any file content, the hash should be a valid SHA-256 hex string
        (64 characters, all hexadecimal).
        """
        hash_value = compute_file_hash(content)

        # SHA-256 produces 64 hex characters
        assert (
            len(hash_value) == 64
        ), f"Hash should be 64 characters, got {len(hash_value)}"

        # All characters should be valid hex
        assert all(
            c in "0123456789abcdef" for c in hash_value
        ), "Hash should only contain hexadecimal characters"
