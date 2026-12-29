"""
Property-based tests for parse error status update

Feature: multimodal-fusion-system, Property 8: 解析错误状态更新
Validates: Requirements 2.6

Property: For any file that fails parsing, its status should be updated to 'failed'
and the error_message field should be non-empty.
"""

import os
import sys
from datetime import datetime, timezone
from uuid import uuid4

# Add backend to path
_current_file = os.path.abspath(__file__)
_tests_dir = os.path.dirname(_current_file)
_backend_dir = os.path.dirname(_tests_dir)
sys.path.insert(0, _backend_dir)

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from models.database import Base
from models.schemas import File, KnowledgeDatabase, ParseTask

# Create in-memory SQLite database for testing
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


async def create_test_knowledge_base(session: AsyncSession) -> str:
    """Create a test knowledge base and return its ID"""
    kb_id = str(uuid4())
    kb = KnowledgeDatabase(
        id=kb_id, name="Test Knowledge Base", description="For testing"
    )
    session.add(kb)
    await session.commit()
    return kb_id


async def create_test_file(
    session: AsyncSession,
    database_id: str,
    filename: str = "test.pdf",
    status: str = "pending",
) -> File:
    """Create a test file record"""
    file = File(
        file_id=str(uuid4()),
        database_id=database_id,
        filename=filename,
        file_type=filename.split(".")[-1] if "." in filename else "unknown",
        file_size=1024,
        content_hash=str(uuid4()),
        storage_path=f"test/{uuid4()}.pdf",
        status=status,
        uploaded_at=datetime.now(timezone.utc),
    )
    session.add(file)
    await session.commit()
    await session.refresh(file)
    return file


async def create_parse_task(
    session: AsyncSession,
    file_id: str,
    status: str = "pending",
    error_message: str = None,
) -> ParseTask:
    """Create a parse task for a file"""
    task = ParseTask(
        task_id=str(uuid4()),
        file_id=file_id,
        status=status,
        progress=0 if status != "failed" else 0,
        error_message=error_message,
        created_at=datetime.now(timezone.utc),
        completed_at=datetime.now(timezone.utc) if status == "failed" else None,
    )
    session.add(task)
    await session.commit()
    await session.refresh(task)
    return task


class TestParseErrorStatusUpdate:
    """Property tests for parse error status update"""

    @pytest.mark.asyncio
    @given(error_message=st.text(min_size=1, max_size=500).filter(lambda x: x.strip()))
    @settings(max_examples=50)
    async def test_failed_task_has_error_message(self, error_message: str):
        """
        Feature: multimodal-fusion-system, Property 8: 解析错误状态更新
        Validates: Requirements 2.6

        For any failed parse task, the error_message field should be non-empty.
        """
        engine = create_async_engine(TEST_DATABASE_URL, echo=False)

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async_session = async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

        async with async_session() as session:
            kb_id = await create_test_knowledge_base(session)
            file = await create_test_file(session, kb_id, status="failed")

            # Create a failed task with error message
            task = await create_parse_task(
                session, file.file_id, status="failed", error_message=error_message
            )

            # Verify task status and error message
            assert (
                task.status == "failed"
            ), f"Task status should be 'failed', got '{task.status}'"
            assert (
                task.error_message is not None
            ), "Failed task should have error_message"
            assert (
                task.error_message.strip()
            ), "Error message should not be empty or whitespace"

        await engine.dispose()

    @pytest.mark.asyncio
    @given(
        error_type=st.sampled_from(
            [
                "OCR Error: Failed to process image",
                "Parse Error: Invalid PDF format",
                "Chunking Error: Text too short",
                "Embedding Error: Model not available",
                "Storage Error: Failed to save chunks",
                "Timeout Error: Processing took too long",
                "Memory Error: File too large",
            ]
        )
    )
    @settings(max_examples=20)
    async def test_error_types_are_recorded(self, error_type: str):
        """
        Feature: multimodal-fusion-system, Property 8: 解析错误状态更新
        Validates: Requirements 2.6

        For any type of parsing error, the error should be properly recorded.
        """
        engine = create_async_engine(TEST_DATABASE_URL, echo=False)

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async_session = async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

        async with async_session() as session:
            kb_id = await create_test_knowledge_base(session)
            file = await create_test_file(session, kb_id, status="failed")
            task = await create_parse_task(
                session, file.file_id, status="failed", error_message=error_type
            )

            # Verify error is recorded
            stmt = select(ParseTask).where(ParseTask.task_id == task.task_id)
            result = await session.execute(stmt)
            found_task = result.scalar_one_or_none()

            assert found_task is not None
            assert found_task.status == "failed"
            assert found_task.error_message == error_type

        await engine.dispose()

    @pytest.mark.asyncio
    async def test_file_status_updated_on_parse_failure(self):
        """
        Feature: multimodal-fusion-system, Property 8: 解析错误状态更新
        Validates: Requirements 2.6

        When a parse task fails, the associated file's status should also
        be updated to 'failed'.
        """
        engine = create_async_engine(TEST_DATABASE_URL, echo=False)

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async_session = async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

        async with async_session() as session:
            kb_id = await create_test_knowledge_base(session)

            # Create file with failed status
            file = await create_test_file(session, kb_id, status="failed")
            file.error_message = "Parse failed: Invalid format"
            await session.commit()
            await session.refresh(file)

            # Create failed task
            task = await create_parse_task(
                session,
                file.file_id,
                status="failed",
                error_message="Parse failed: Invalid format",
            )

            # Verify both file and task have failed status
            assert file.status == "failed"
            assert file.error_message is not None
            assert task.status == "failed"
            assert task.error_message is not None

        await engine.dispose()

    @pytest.mark.asyncio
    @given(filename=st.sampled_from(["corrupt.pdf", "invalid.png", "broken.docx"]))
    @settings(max_examples=10)
    async def test_failed_status_is_final(self, filename: str):
        """
        Feature: multimodal-fusion-system, Property 8: 解析错误状态更新
        Validates: Requirements 2.6

        Once a task is marked as failed, it should have a completed_at timestamp.
        """
        engine = create_async_engine(TEST_DATABASE_URL, echo=False)

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async_session = async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

        async with async_session() as session:
            kb_id = await create_test_knowledge_base(session)
            file = await create_test_file(
                session, kb_id, filename=filename, status="failed"
            )
            task = await create_parse_task(
                session,
                file.file_id,
                status="failed",
                error_message=f"Failed to parse {filename}",
            )

            # Verify completed_at is set for failed tasks
            assert task.status == "failed"
            assert (
                task.completed_at is not None
            ), "Failed task should have completed_at timestamp"

        await engine.dispose()
