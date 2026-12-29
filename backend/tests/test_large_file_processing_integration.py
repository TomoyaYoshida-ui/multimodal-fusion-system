"""
Integration tests for large file processing

Tests the complete flow for large video files: Upload → Extract metadata → Chunk audio → Process → Verify continuity

Requirements: 4.1, 4.2, 4.3, 4.4, 4.5
"""

import asyncio
import os
import subprocess
import sys
import tempfile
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


def create_large_test_video(duration: int = 120) -> tuple[bytes, str]:
    """Create a large test video file with audio (> 4MB audio)"""
    temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_video.close()

    try:
        # Generate test video with audio tone
        # 120 seconds at 192kbps audio should be > 4MB
        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration}:size=640x480:rate=30",
            "-f", "lavfi",
            "-i", f"sine=frequency=1000:duration={duration}",
            "-c:v", "libx264",
            "-c:a", "aac",
            "-b:a", "192k",  # High bitrate to ensure > 4MB audio
            "-pix_fmt", "yuv420p",
            "-y",
            temp_video.name
        ]
        subprocess.run(cmd, capture_output=True, check=True, timeout=180)

        with open(temp_video.name, "rb") as f:
            video_data = f.read()

        return video_data, temp_video.name

    except Exception as e:
        if os.path.exists(temp_video.name):
            os.remove(temp_video.name)
        raise


def test_large_file_chunked_transcription():
    """
    Test that large audio files are chunked and transcribed correctly.
    Requirements: 4.1, 4.2, 4.3, 4.4, 4.5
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

        # Create large test video (120 seconds = 2 minutes)
        video_data, video_path = create_large_test_video(duration=120)

        try:
            async with async_session() as db:
                # Create knowledge database
                database_id = str(uuid4())
                knowledge_db = KnowledgeDatabase(
                    id=database_id,
                    name="Test Database",
                    description="Test database for large file processing"
                )
                db.add(knowledge_db)
                await db.commit()

                # Upload video file
                file_id = str(uuid4())
                filename = "large_test_video.mp4"
                storage_path = f"{database_id}/{file_id}.mp4"

                await test_storage.upload_file(video_data, storage_path)
                assert await test_storage.file_exists(storage_path)

                # Create file metadata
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
                assert abs(file_record.duration - 120.0) < 1.0  # Should be ~120 seconds

                # Verify audio segments were created (Requirements: 4.1, 4.2)
                assert result.audio_segments_created > 0

                # Verify Temporal_Segment creation
                stmt = select(TemporalSegment).where(TemporalSegment.file_id == file_id)
                segments_result = await db.execute(stmt)
                segments = segments_result.scalars().all()

                assert len(segments) > 0
                assert len(segments) == result.audio_segments_created

                # Verify timestamp continuity (Requirements: 4.5)
                # Sort segments by start_time
                sorted_segments = sorted(segments, key=lambda s: s.start_time)

                # Check that segments are continuous (no gaps)
                for i in range(len(sorted_segments) - 1):
                    current_segment = sorted_segments[i]
                    next_segment = sorted_segments[i + 1]

                    # Verify current segment timestamps are valid
                    assert current_segment.start_time < current_segment.end_time

                    # Verify next segment starts at or after current segment ends
                    # Allow small gaps (< 1 second) due to chunking
                    gap = next_segment.start_time - current_segment.end_time
                    assert gap >= 0, f"Segments overlap: segment {i} ends at {current_segment.end_time}ms, segment {i+1} starts at {next_segment.start_time}ms"
                    assert gap < 1000, f"Large gap between segments: {gap}ms between segment {i} and {i+1}"

                # Verify timestamps span the entire video duration (Requirements: 4.4)
                first_segment = sorted_segments[0]
                last_segment = sorted_segments[-1]

                # First segment should start near the beginning
                assert first_segment.start_time < 5000  # Within first 5 seconds

                # Last segment should end near the video duration
                file_duration_ms = TimestampFormatter.seconds_to_milliseconds(file_record.duration)
                assert last_segment.end_time > file_duration_ms - 5000  # Within last 5 seconds
                assert last_segment.end_time <= file_duration_ms

                # Verify chunk creation
                stmt = select(Chunk).where(Chunk.file_id == file_id)
                chunks_result = await db.execute(stmt)
                chunks = chunks_result.scalars().all()

                assert len(chunks) > 0
                assert len(chunks) == result.chunks_created

                # Verify chunk timestamps are within their parent segments
                for chunk in chunks:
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

        finally:
            # Cleanup
            if os.path.exists(video_path):
                os.remove(video_path)
            import shutil
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
            await engine.dispose()

    asyncio.get_event_loop().run_until_complete(run_test())


def test_large_file_timestamp_adjustment():
    """
    Test that timestamps are correctly adjusted for chunked transcription.
    Requirements: 4.3, 4.4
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

        # Create large test video
        video_data, video_path = create_large_test_video(duration=90)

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
                    filename="timestamp_test.mp4",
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

                # Get all segments
                stmt = select(TemporalSegment).where(TemporalSegment.file_id == file_id)
                segments_result = await db.execute(stmt)
                segments = segments_result.scalars().all()

                # Verify timestamp adjustment (Requirements: 4.3, 4.4)
                # Each segment's timestamp should reflect its position in the original video
                sorted_segments = sorted(segments, key=lambda s: s.start_time)

                for i, segment in enumerate(sorted_segments):
                    # Verify timestamps are monotonically increasing
                    if i > 0:
                        prev_segment = sorted_segments[i - 1]
                        assert segment.start_time >= prev_segment.start_time
                        assert segment.end_time >= prev_segment.end_time

                    # Verify timestamps are within video duration
                    file_duration_ms = TimestampFormatter.seconds_to_milliseconds(file_record.duration)
                    assert segment.start_time >= 0
                    assert segment.start_time < file_duration_ms
                    assert segment.end_time > 0
                    assert segment.end_time <= file_duration_ms

                    # Verify segment duration is reasonable (not negative, not too long)
                    segment_duration_ms = segment.end_time - segment.start_time
                    assert segment_duration_ms > 0
                    assert segment_duration_ms < 60000  # Less than 60 seconds per segment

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
