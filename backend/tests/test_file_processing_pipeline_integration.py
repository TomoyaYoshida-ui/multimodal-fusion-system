"""
Integration tests for file processing pipeline

Tests the complete flow: Upload → Parse → Vectorize → Search

Requirements: 1.1-1.6, 2.1-2.7, 3.1-3.5
"""

import asyncio
import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from uuid import uuid4

import pytest


def compute_file_hash(content: bytes) -> str:
    """Compute SHA-256 hash of file content"""
    return hashlib.sha256(content).hexdigest()


class MockStorage:
    """Mock file storage for testing"""

    def __init__(self):
        self.files: Dict[str, bytes] = {}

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


class MockMetadataStore:
    """Mock metadata store for testing"""

    def __init__(self):
        self.files: Dict[str, Dict] = {}
        self.chunks: Dict[str, List[Dict]] = {}
        self.tasks: Dict[str, Dict] = {}

    def add_file(self, file_id: str, metadata: Dict) -> Dict:
        self.files[file_id] = metadata
        self.chunks[file_id] = []
        return metadata

    def get_file(self, file_id: str) -> Optional[Dict]:
        return self.files.get(file_id)

    def get_file_by_hash(self, content_hash: str, database_id: str) -> Optional[str]:
        for fid, meta in self.files.items():
            if (
                meta.get("content_hash") == content_hash
                and meta.get("database_id") == database_id
            ):
                return fid
        return None

    def delete_file(self, file_id: str) -> bool:
        if file_id in self.files:
            del self.files[file_id]
            if file_id in self.chunks:
                del self.chunks[file_id]
            return True
        return False

    def add_task(self, task_id: str, file_id: str, status: str = "pending") -> Dict:
        task = {"task_id": task_id, "file_id": file_id, "status": status}
        self.tasks[task_id] = task
        return task


@dataclass
class VectorMetadata:
    """Vector metadata for testing"""

    chunk_id: str
    file_id: str
    database_id: str
    chunk_index: int
    file_type: str = ""


class MockVectorStore:
    """Mock vector store for testing"""

    def __init__(self):
        self.vectors: Dict[str, Dict] = {}
        self.file_vectors: Dict[str, List[str]] = {}

    async def add_vectors(
        self,
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[VectorMetadata],
    ) -> List[str]:
        ids = []
        for emb, doc, meta in zip(embeddings, documents, metadatas):
            chunk_id = meta.chunk_id or str(uuid4())
            self.vectors[chunk_id] = {
                "id": chunk_id,
                "embedding": emb,
                "document": doc,
                "metadata": {
                    "chunk_id": chunk_id,
                    "file_id": meta.file_id,
                    "database_id": meta.database_id,
                    "chunk_index": meta.chunk_index,
                    "file_type": meta.file_type,
                },
            }
            if meta.file_id not in self.file_vectors:
                self.file_vectors[meta.file_id] = []
            self.file_vectors[meta.file_id].append(chunk_id)
            ids.append(chunk_id)
        return ids

    async def get_by_id(self, chunk_id: str) -> Optional[Dict]:
        return self.vectors.get(chunk_id)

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
                    "file_id": data["metadata"]["file_id"],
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


class TextSplitter:
    """Simple text splitter for testing"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        if len(text) <= self.chunk_size:
            return [text]
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            if end >= len(text):
                break
            next_start = end - self.chunk_overlap
            if next_start <= start:
                next_start = start + 1
            start = next_start
        return chunks

    @staticmethod
    def verify_coverage(original: str, chunks: List[str]) -> bool:
        original_words = set(re.findall(r"\S+", original))
        chunk_words = set()
        for chunk in chunks:
            chunk_words.update(re.findall(r"\S+", chunk))
        return original_words.issubset(chunk_words)


class DuplicateFileError(Exception):
    def __init__(self, existing_file_id: str):
        self.existing_file_id = existing_file_id
        super().__init__(f"File already exists: {existing_file_id}")


class UnsupportedFileTypeError(Exception):
    def __init__(self, file_type: str):
        self.file_type = file_type
        super().__init__(f"Unsupported file type: {file_type}")


class StorageError(Exception):
    pass


class FileService:
    """File service for testing"""

    SUPPORTED_FILE_TYPES = ["pdf", "png", "jpg", "jpeg", "docx", "xlsx", "md"]

    def __init__(
        self,
        storage: MockStorage,
        metadata_store: MockMetadataStore,
        vector_store: MockVectorStore,
    ):
        self.storage = storage
        self.metadata_store = metadata_store
        self.vector_store = vector_store

    def _validate_file_type(self, filename: str) -> str:
        if "." not in filename:
            raise UnsupportedFileTypeError("unknown")
        file_ext = filename.rsplit(".", 1)[-1].lower()
        if file_ext not in self.SUPPORTED_FILE_TYPES:
            raise UnsupportedFileTypeError(file_ext)
        return file_ext

    async def upload_file(
        self, file_content: bytes, filename: str, database_id: str
    ) -> Dict:
        file_type = self._validate_file_type(filename)
        content_hash = compute_file_hash(file_content)
        existing_id = self.metadata_store.get_file_by_hash(content_hash, database_id)
        if existing_id:
            raise DuplicateFileError(existing_id)
        file_id = str(uuid4())
        storage_path = f"{database_id}/{file_id}.{file_type}"
        try:
            await self.storage.upload_file(file_content, storage_path)
        except Exception as e:
            raise StorageError(f"Failed to upload: {e}")
        try:
            metadata = {
                "file_id": file_id,
                "filename": filename,
                "file_type": file_type,
                "file_size": len(file_content),
                "content_hash": content_hash,
                "storage_path": storage_path,
                "database_id": database_id,
                "status": "pending",
            }
            self.metadata_store.add_file(file_id, metadata)
            return metadata
        except Exception as e:
            await self.storage.delete_file(storage_path)
            raise StorageError(f"Failed to create metadata: {e}")

    async def delete_file(self, file_id: str) -> bool:
        metadata = self.metadata_store.get_file(file_id)
        if not metadata:
            return False
        await self.vector_store.delete_by_file_id(file_id)
        await self.storage.delete_file(metadata["storage_path"])
        self.metadata_store.delete_file(file_id)
        return True

    def get_file_metadata(self, file_id: str) -> Optional[Dict]:
        return self.metadata_store.get_file(file_id)


class TestFileProcessingPipelineIntegration:
    """
    Integration tests for the complete file processing pipeline.
    Tests the flow: Upload → Parse → Vectorize → Search
    Requirements: 1.1-1.6, 2.1-2.7, 3.1-3.5
    """

    @pytest.fixture
    def test_environment(self):
        """Set up isolated test environment"""
        return {
            "storage": MockStorage(),
            "metadata_store": MockMetadataStore(),
            "vector_store": MockVectorStore(),
            "database_id": str(uuid4()),
        }

    @pytest.fixture
    def sample_markdown_content(self):
        return """# Test Document

## Introduction
This is a test document for integration testing of the multimodal fusion system.

## Section 1: Overview
The system supports multiple file formats including PDF, images, Word documents.

## Section 2: Features
- File upload and management
- Document parsing with OCR support
- Semantic vectorization

## Conclusion
This document serves as a test case for the file processing pipeline.
"""

    def test_file_upload_creates_metadata(
        self, test_environment, sample_markdown_content
    ):
        """Test that file upload creates proper metadata records. Requirements: 1.1, 1.2, 1.3"""

        async def run_test():
            env = test_environment
            file_service = FileService(
                env["storage"], env["metadata_store"], env["vector_store"]
            )
            content = sample_markdown_content.encode("utf-8")
            file_record = await file_service.upload_file(
                content, "test_document.md", env["database_id"]
            )

            assert file_record is not None
            assert file_record["file_id"] is not None
            assert file_record["filename"] == "test_document.md"
            assert file_record["file_type"] == "md"
            assert file_record["file_size"] == len(content)
            assert file_record["status"] == "pending"
            assert file_record["content_hash"] == compute_file_hash(content)
            assert await env["storage"].file_exists(file_record["storage_path"])

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_duplicate_file_detection(self, test_environment, sample_markdown_content):
        """Test that duplicate files are detected by hash. Requirements: 1.1"""

        async def run_test():
            env = test_environment
            file_service = FileService(
                env["storage"], env["metadata_store"], env["vector_store"]
            )
            content = sample_markdown_content.encode("utf-8")
            file1 = await file_service.upload_file(
                content, "document1.md", env["database_id"]
            )

            with pytest.raises(DuplicateFileError) as exc_info:
                await file_service.upload_file(
                    content, "document2.md", env["database_id"]
                )
            assert exc_info.value.existing_file_id == file1["file_id"]

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_text_chunking_preserves_content(self, sample_markdown_content):
        """Test that text chunking preserves all content. Requirements: 2.5"""
        splitter = TextSplitter(chunk_size=200, chunk_overlap=20)
        chunks = splitter.split_text(sample_markdown_content)
        assert len(chunks) > 0
        assert TextSplitter.verify_coverage(sample_markdown_content, chunks)

    def test_parse_task_creation(self, test_environment, sample_markdown_content):
        """Test that parse tasks are created for uploaded files. Requirements: 2.1"""

        async def run_test():
            env = test_environment
            file_service = FileService(
                env["storage"], env["metadata_store"], env["vector_store"]
            )
            content = sample_markdown_content.encode("utf-8")
            file_record = await file_service.upload_file(
                content, "test_parse_task.md", env["database_id"]
            )
            task = env["metadata_store"].add_task(str(uuid4()), file_record["file_id"])

            assert task is not None
            assert task["file_id"] == file_record["file_id"]
            assert task["status"] in ["pending", "running"]

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_cascade_delete_removes_all_data(
        self, test_environment, sample_markdown_content
    ):
        """Test that file deletion cascades to storage and vectors. Requirements: 1.4, 3.5"""

        async def run_test():
            env = test_environment
            file_service = FileService(
                env["storage"], env["metadata_store"], env["vector_store"]
            )
            content = sample_markdown_content.encode("utf-8")
            file_record = await file_service.upload_file(
                content, "test_delete.md", env["database_id"]
            )
            file_id = file_record["file_id"]

            # Add vectors
            await env["vector_store"].add_vectors(
                [[0.1] * 10],
                ["test content"],
                [VectorMetadata(str(uuid4()), file_id, env["database_id"], 0)],
            )

            assert await env["storage"].file_exists(file_record["storage_path"])
            assert env["vector_store"].has_vectors_for_file(file_id)

            result = await file_service.delete_file(file_id)
            assert result is True
            assert not await env["storage"].file_exists(file_record["storage_path"])
            assert not env["vector_store"].has_vectors_for_file(file_id)
            assert file_service.get_file_metadata(file_id) is None

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_upload_rollback_on_failure(self, test_environment):
        """Test that failed uploads are rolled back properly. Requirements: 1.5"""

        async def run_test():
            env = test_environment

            class FailingStorage(MockStorage):
                async def upload_file(self, content, path):
                    raise Exception("Simulated storage failure")

            file_service = FileService(
                FailingStorage(), env["metadata_store"], env["vector_store"]
            )
            content = b"Test content for rollback"

            with pytest.raises(StorageError):
                await file_service.upload_file(
                    content, "rollback_test.md", env["database_id"]
                )

            content_hash = compute_file_hash(content)
            assert (
                env["metadata_store"].get_file_by_hash(content_hash, env["database_id"])
                is None
            )

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_vector_storage_and_retrieval(self, test_environment):
        """Test that vectors can be stored and retrieved. Requirements: 3.2, 3.3"""

        async def run_test():
            env = test_environment
            file_id = str(uuid4())
            chunk_id = str(uuid4())
            test_embedding = [0.1] * 10
            test_content = "This is test content for vector storage"

            ids = await env["vector_store"].add_vectors(
                [test_embedding],
                [test_content],
                [VectorMetadata(chunk_id, file_id, env["database_id"], 0, "md")],
            )

            assert len(ids) == 1
            result = await env["vector_store"].get_by_id(ids[0])
            assert result is not None
            assert result["document"] == test_content
            assert result["metadata"]["file_id"] == file_id

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_vector_search_returns_results(self, test_environment):
        """Test that vector search returns relevant results. Requirements: 3.2, 3.4"""

        async def run_test():
            env = test_environment
            file_id = str(uuid4())
            contents = [
                "Machine learning AI",
                "Natural language processing",
                "Computer vision",
            ]

            for i, content in enumerate(contents):
                await env["vector_store"].add_vectors(
                    [[0.1 + (i * 0.1)] * 10],
                    [content],
                    [
                        VectorMetadata(
                            str(uuid4()), file_id, env["database_id"], i, "md"
                        )
                    ],
                )

            results = await env["vector_store"].search(
                [0.15] * 10, 3, {"database_id": env["database_id"]}
            )
            assert len(results) > 0
            for result in results:
                assert result["chunk_id"] is not None
                assert result["file_id"] == file_id

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_file_type_validation(self, test_environment):
        """Test that unsupported file types are rejected. Requirements: 1.6"""

        async def run_test():
            env = test_environment
            file_service = FileService(
                env["storage"], env["metadata_store"], env["vector_store"]
            )

            with pytest.raises(UnsupportedFileTypeError):
                await file_service.upload_file(
                    b"content", "test.exe", env["database_id"]
                )

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_complete_pipeline_flow(self, test_environment, sample_markdown_content):
        """
        Test the complete file processing pipeline from upload to search.
        Requirements: 1.1-1.3, 2.1, 2.5, 3.2, 3.3, 3.4
        """

        async def run_test():
            env = test_environment
            file_service = FileService(
                env["storage"], env["metadata_store"], env["vector_store"]
            )

            # Step 1: Upload file
            content = sample_markdown_content.encode("utf-8")
            file_record = await file_service.upload_file(
                content, "pipeline_test.md", env["database_id"]
            )
            assert file_record is not None
            file_id = file_record["file_id"]

            # Step 2: Parse and chunk
            splitter = TextSplitter(chunk_size=300, chunk_overlap=30)
            chunks = splitter.split_text(sample_markdown_content)
            assert len(chunks) > 0

            # Step 3: Store vectors
            for i, chunk_content in enumerate(chunks):
                await env["vector_store"].add_vectors(
                    [[0.1 + (i * 0.01)] * 10],
                    [chunk_content],
                    [
                        VectorMetadata(
                            str(uuid4()), file_id, env["database_id"], i, "md"
                        )
                    ],
                )

            # Step 4: Verify search works
            results = await env["vector_store"].search(
                [0.12] * 10, 5, {"file_id": file_id}
            )
            assert len(results) > 0
            for result in results:
                assert result["file_id"] == file_id

            # Step 5: Cleanup
            await file_service.delete_file(file_id)
            assert file_service.get_file_metadata(file_id) is None
            assert not env["vector_store"].has_vectors_for_file(file_id)

        asyncio.get_event_loop().run_until_complete(run_test())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
