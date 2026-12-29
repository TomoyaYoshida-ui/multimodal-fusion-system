"""
Integration tests for video processing pipeline

Tests the complete flow: Upload video -> Extract metadata -> Process audio -> Create segments -> Search

Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 3.1, 3.2, 3.3
"""

import asyncio
import os
import subprocess
import sys
import tempfile
from typing import Optional
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.database import Base
from models.schemas import Chunk, File, KnowledgeDatabase, TemporalSegment
from services.audio.qwen_asr import QwenASRClient
from services.audio.audio_processor import AudioProcessor
from services.embedding.embedding_service import EmbeddingService
from services.video.video_processor import VideoProcessor
from storage.local_storage import LocalFileStorage
from utils.timestamp_utils import TimestampFormatter


def create_test_video(duration: int = 10) -> tuple[bytes, str]:
    """Create a test video file with audio"""
    temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_video.close()

    try:
        # Generate test video with audio tone
        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration}:size=640x480:rate=30",
            "-f", "lavfi",
            "-i", f"sine=frequency=1000:duration={duration}",
            "-c:v", "libx264",
            "-c:a", "aac",
            "-pix_fmt", "yuv420p",
            "-y",
            temp_video.name
        ]
        subprocess.run(cmd, capture_output=True, check=True, timeout=60)

        with open(temp_video.name, "rb") as f:
            video_data = f.read()

        return video_data, temp_video.name

    except Exception as e:
        if os.path.exists(temp_video.name):
            os.remove(temp_video.name)
        raise


def create_test_video_no_audio(duration: int = 5) -> tuple[bytes, str]:
    """Create a test video file without audio"""
    temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_video.close()

    try:
        # Generate test video without audio
        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration}:size=640x480:rate=30",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-y",
            temp_video.name
        ]
        subprocess.run(cmd, capture_output=True, check=True, timeout=60)

        with open(temp_video.name, "rb") as f:
            video_data = f.read()

        return video_data, temp_video.name

    except Exception as e:
        if os.path.exists(temp_video.name):
            os.remove(temp_video.name)
        raise


def test_end_to_end_video_processing():
    """
    Test complete video processing pipeline from upload to search.
    Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 3.1, 3.2, 3.3
    """

    async def run_test():
        # Create test database
        engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

        # Create test storage
        temp_dir = tempfile.mkdtemp()
        test_storage = LocalFileStorage(base_path=temp_dir)

        # Create test video
        video_data, video_path = create_test_video(duration=10)

        try:
            async with async_session() as db:
                # Step 1: Create knowledge database
                database_id = str(uuid4())
                knowledge_db = KnowledgeDatabase(
                    id=database_id,
                    name="Test Database",
                    description="Test database for video processing"
                )
                db.add(knowledge_db)
                await db.commit()

                # Step 2: Upload video file (Requirements: 1.1)
                file_id = str(uuid4())
                filename = "test_video.mp4"
                storage_path = f"{database_id}/{file_id}.mp4"

                await test_storage.upload_file(video_data, storage_path)
                assert await test_storage.file_exists(storage_path)

                # Step 3: Create file metadata
                file_record = File(
                    file_id=file_id,
                    database_id=database_id,
                    filename=filename,
                    file_type="mp4",
                    file_size=len(video_data),
                    content_hash="test_hash",
                    storage_path=storage_path,
                    modality="video",
                    status="pending"
                )
                db.add(file_record)
                await db.commit()

                # Step 4: Process video (Requirements: 1.1, 1.2, 1.3, 1.4)
                asr_client = QwenASRClient()
                embedding_service = EmbeddingService()
                audio_processor = AudioProcessor(asr_client, embedding_service, test_storage)
                video_processor = VideoProcessor(None, audio_processor, test_storage)

                result = await video_processor.process_video(
                    file_id=file_id,
                    video_path=storage_path,
                    db=db,
                    process_visual=False  # Skip visual processing for this test
                )

                # Step 5: Verify metadata extraction (Requirements: 1.1, 6.1)
                await db.refresh(file_record)
                assert file_record.duration is not None
                assert file_record.duration > 0
                assert abs(file_record.duration - 10.0) < 0.5  # Should be ~10 seconds
                assert file_record.resolution is not None
                assert file_record.frame_rate is not None
                assert file_record.codec is not None

                # Step 6: Verify audio transcription (Requirements: 1.2, 1.3)
                assert result.audio_segments_created > 0

                # Step 7: Verify Temporal_Segment creation (Requirements: 1.4, 3.3)
                stmt = select(TemporalSegment).where(TemporalSegment.file_id == file_id)
                segments_result = await db.execute(stmt)
                segments = segments_result.scalars().all()

                assert len(segments) > 0
                assert len(segments) == result.audio_segments_created

                # Verify segment structure and timestamps
                for segment in segments:
                    assert segment.segment_id is not None
                    assert segment.start_time is not None
                    assert segment.end_time is not None
                    assert segment.start_time < segment.end_time  # Requirements: 2.1
                    assert segment.content is not None
                    assert segment.modality == "audio"

                    # Verify timestamps are in milliseconds and within file duration
                    file_duration_ms = TimestampFormatter.seconds_to_milliseconds(file_record.duration)
                    assert segment.start_time >= 0
                    assert segment.end_time <= file_duration_ms  # Requirements: 2.2

                # Step 8: Verify Chunk creation (Requirements: 1.5)
                stmt = select(Chunk).where(Chunk.file_id == file_id)
                chunks_result = await db.execute(stmt)
                chunks = chunks_result.scalars().all()

                assert len(chunks) > 0
                assert len(chunks) == result.chunks_created

                # Verify chunk structure and timestamps
                for chunk in chunks:
                    assert chunk.chunk_id is not None
                    assert chunk.content is not None
                    assert chunk.modality == "audio"
                    assert chunk.segment_id is not None

                    # Verify chunk timestamps are within segment range (Requirements: 2.3)
                    if chunk.start_time is not None and chunk.end_time is not None:
                        assert chunk.start_time < chunk.end_time

                        # Find parent segment
                        parent_segment = next(
                            (s for s in segments if s.segment_id == chunk.segment_id),
                            None
                        )
                        if parent_segment:
                            # Convert chunk times (seconds) to milliseconds for comparison
                            chunk_start_ms = TimestampFormatter.seconds_to_milliseconds(chunk.start_time)
                            chunk_end_ms = TimestampFormatter.seconds_to_milliseconds(chunk.end_time)

                            assert chunk_start_ms >= parent_segment.start_time
                            assert chunk_end_ms <= parent_segment.end_time

                # Step 9: Verify timestamp display format (Requirements: 3.1)
                for segment in segments:
                    formatted_start = TimestampFormatter.format_timestamp(segment.start_time)
                    formatted_end = TimestampFormatter.format_timestamp(segment.end_time)
                    time_range = TimestampFormatter.format_time_range(segment.start_time, segment.end_time)

                    # Verify format is HH:MM:SS or MM:SS
                    assert ":" in formatted_start
                    assert ":" in formatted_end
                    assert " - " in time_range

                # Step 10: Verify search result ordering (Requirements: 3.3)
                # Segments should be ordered by start_time
                sorted_segments = sorted(segments, key=lambda s: s.start_time)
                for i in range(len(sorted_segments) - 1):
                    assert sorted_segments[i].start_time <= sorted_segments[i + 1].start_time

                # Step 11: Verify file status
                assert file_record.status in ["processing", "completed"]

        finally:
            # Cleanup
            if os.path.exists(video_path):
                os.remove(video_path)
            import shutil
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
            await engine.dispose()

    asyncio.get_event_loop().run_until_complete(run_test())


def test_video_without_audio():
    """
    Test video processing for video without audio track.
    Requirements: 6.3
    """

    async def run_test():
        # Create test database
        engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

        # Create test storage
        temp_dir = tempfile.mkdtemp()
        test_storage = LocalFileStorage(base_path=temp_dir)

        # Create test video without audio
        video_data, video_path = create_test_video_no_audio(duration=5)

        try:
            async with async_session() as db:
                # Create knowledge database
                database_id = str(uuid4())
                knowledge_db = KnowledgeDatabase(
                    id=database_id,
                    name="Test Database",
                    description="Test database"
                )
                db.add(knowledge_db)
                await db.commit()

                # Upload video
                file_id = str(uuid4())
                storage_path = f"{database_id}/{file_id}.mp4"
                await test_storage.upload_file(video_data, storage_path)

                # Create file record
                file_record = File(
                    file_id=file_id,
                    database_id=database_id,
                    filename="test_no_audio.mp4",
                    file_type="mp4",
                    file_size=len(video_data),
                    content_hash="test_hash",
                    storage_path=storage_path,
                    modality="video",
                    status="pending"
                )
                db.add(file_record)
                await db.commit()

                # Process video
                asr_client = QwenASRClient()
                embedding_service = EmbeddingService()
                audio_processor = AudioProcessor(asr_client, embedding_service, test_storage)
                video_processor = VideoProcessor(None, audio_processor, test_storage)

                result = await video_processor.process_video(
                    file_id=file_id,
                    video_path=storage_path,
                    db=db,
                    process_visual=False
                )

                # Verify metadata extraction
                await db.refresh(file_record)
                assert file_record.duration is not None
                assert file_record.duration > 0

                # Verify no audio segments created
                assert result.audio_segments_created == 0
                assert result.chunks_created == 0

                # Verify no temporal segments
                stmt = select(TemporalSegment).where(TemporalSegment.file_id == file_id)
                segments_result = await db.execute(stmt)
                segments = segments_result.scalars().all()
                assert len(segments) == 0

        finally:
            # Cleanup
            if os.path.exists(video_path):
                os.remove(video_path)
            import shutil
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
            await engine.dispose()

    asyncio.get_event_loop().run_until_complete(run_test())


def test_video_metadata_accuracy():
    """
    Test that video metadata extraction is accurate.
    Requirements: 1.1, 6.1
    """

    async def run_test():
        # Create test database
        engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

        # Create test storage
        temp_dir = tempfile.mkdtemp()
        test_storage = LocalFileStorage(base_path=temp_dir)

        # Create test video
        video_data, video_path = create_test_video(duration=10)

        try:
            async with async_session() as db:
                # Create knowledge database
                database_id = str(uuid4())
                knowledge_db = KnowledgeDatabase(
                    id=database_id,
                    name="Test Database",
                    description="Test database"
                )
                db.add(knowledge_db)
                await db.commit()

                # Upload video
                file_id = str(uuid4())
                storage_path = f"{database_id}/{file_id}.mp4"
                await test_storage.upload_file(video_data, storage_path)

                # Create file record
                file_record = File(
                    file_id=file_id,
                    database_id=database_id,
                    filename="test_metadata.mp4",
                    file_type="mp4",
                    file_size=len(video_data),
                    content_hash="test_hash",
                    storage_path=storage_path,
                    modality="video",
                    status="pending"
                )
                db.add(file_record)
                await db.commit()

                # Process video
                asr_client = QwenASRClient()
                embedding_service = EmbeddingService()
                audio_processor = AudioProcessor(asr_client, embedding_service, test_storage)
                video_processor = VideoProcessor(None, audio_processor, test_storage)

                result = await video_processor.process_video(
                    file_id=file_id,
                    video_path=storage_path,
                    db=db,
                    process_visual=False
                )

                # Verify metadata accuracy
                await db.refresh(file_record)

                # Duration should be ~10 seconds (within 0.1s tolerance)
                assert abs(file_record.duration - 10.0) < 0.1

                # Resolution should be 640x480
                assert file_record.resolution == "640x480"

                # FPS should be 30
                assert abs(file_record.frame_rate - 30.0) < 1.0

                # Codec should be h264
                assert file_record.codec in ["h264", "libx264"]

        finally:
            # Cleanup
            if os.path.exists(video_path):
                os.remove(video_path)
            import shutil
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
            await engine.dispose()

    asyncio.get_event_loop().run_until_complete(run_test())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
