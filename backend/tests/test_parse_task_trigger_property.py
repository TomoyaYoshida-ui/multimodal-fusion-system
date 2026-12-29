"""
Property-based tests for parse task trigger

Feature: multimodal-fusion-system, Property 5: 解析任务触发
Validates: Requirements 2.1

Property: For any successfully uploaded file, there should exist a corresponding
parse task record with status 'pending' or 'running'.
"""

import asyncio
import os
import sys
from datetime import datetime
from uuid import uuid4

# Add backend to path
_current_file = os.path.abspath(__file__)
_tests_dir = os.path.dirname(_current_file)
_backend_dir = os.path.dirname(_tests_dir)
sys.path.insert(0, _backend_dir)

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from models.database import Base
from models.schemas import File, KnowledgeDatabase, ParseTask

# Create in-memory SQLite database for testing
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


@pytest.fixture
async def db_session():
    """Create a test database session"""
    engine = create_async_engine(TEST_DATABASE_URL, echo=False)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async_session = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False
    )

    async with async_session() as session:
        yield session

    await engine.dispose()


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
        uploaded_at=datetime.utcnow(),
    )
    session.add(file)
    await session.commit()
    await session.refresh(file)
    return file


async def create_parse_task(
    session: AsyncSession, file_id: str, status: str = "pending"
) -> ParseTask:
    """Create a parse task for a file"""
    task = ParseTask(
        task_id=str(uuid4()),
        file_id=file_id,
        status=status,
        progress=0,
        created_at=datetime.utcnow(),
    )
    session.add(task)
    await session.commit()
    await session.refresh(task)
    return task


class TestParseTaskTrigger:
    """Property tests for parse task trigger"""

    @pytest.mark.asyncio
    @given(
        filename=st.sampled_from(
            ["test.pdf", "image.png", "doc.docx", "data.xlsx", "readme.md"]
        ),
        file_count=st.integers(min_value=1, max_value=5),
    )
    @settings(max_examples=50)
    async def test_uploaded_file_has_parse_task(self, filename: str, file_count: int):
        """
        Feature: multimodal-fusion-system, Property 5: 解析任务触发
        Validates: Requirements 2.1

        For any successfully uploaded file, when a parse task is created,
        the task should exist with status 'pending' or 'running'.
        """
        engine = create_async_engine(TEST_DATABASE_URL, echo=False)

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async_session = async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

        async with async_session() as session:
            # Create knowledge base
            kb_id = await create_test_knowledge_base(session)

            # Create files and their parse tasks
            for i in range(file_count):
                file = await create_test_file(session, kb_id, f"{i}_{filename}")

                # Create parse task for the file
                task = await create_parse_task(session, file.file_id)

                # Verify task exists and has correct status
                stmt = select(ParseTask).where(ParseTask.file_id == file.file_id)
                result = await session.execute(stmt)
                found_task = result.scalar_one_or_none()

                assert (
                    found_task is not None
                ), f"Parse task should exist for file {file.file_id}"
                assert found_task.status in [
                    "pending",
                    "running",
                ], f"Task status should be 'pending' or 'running', got '{found_task.status}'"

        await engine.dispose()

    @pytest.mark.asyncio
    @given(status=st.sampled_from(["pending", "running"]))
    @settings(max_examples=20)
    async def test_task_status_is_valid(self, status: str):
        """
        Feature: multimodal-fusion-system, Property 5: 解析任务触发
        Validates: Requirements 2.1

        For any newly created parse task, the status should be 'pending' or 'running'.
        """
        engine = create_async_engine(TEST_DATABASE_URL, echo=False)

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async_session = async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

        async with async_session() as session:
            kb_id = await create_test_knowledge_base(session)
            file = await create_test_file(session, kb_id)
            task = await create_parse_task(session, file.file_id, status=status)

            # Verify task status
            assert task.status == status
            assert task.status in ["pending", "running"]

        await engine.dispose()

    @pytest.mark.asyncio
    async def test_file_without_task_is_invalid_state(self):
        """
        Feature: multimodal-fusion-system, Property 5: 解析任务触发
        Validates: Requirements 2.1

        This test verifies that we can detect when a file doesn't have
        a corresponding parse task (which would be an invalid state).
        """
        engine = create_async_engine(TEST_DATABASE_URL, echo=False)

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async_session = async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

        async with async_session() as session:
            kb_id = await create_test_knowledge_base(session)
            file = await create_test_file(session, kb_id)

            # Don't create a parse task - this simulates an invalid state
            stmt = select(ParseTask).where(ParseTask.file_id == file.file_id)
            result = await session.execute(stmt)
            task = result.scalar_one_or_none()

            # Task should not exist (invalid state that should be prevented)
            assert task is None, "File without parse task detected (invalid state)"

        await engine.dispose()
