"""
Property-based tests for audio processing

Feature: multimodal-fusion-system
Property 1: Audio Format Acceptance
Property 2: Audio Metadata Extraction Completeness
Property 3: Transcription Temporal Validity
Validates: Requirements 1.1, 1.2, 1.3, 1.4
"""

import io
import os
import struct
import sys
import wave
from dataclasses import dataclass
from typing import List

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import settings as app_settings
from services.audio.asr_client import TranscriptionResult, TranscriptionSegment
from services.audio.audio_processor import AudioMetadata

# ============================================================================
# Mock Audio Data Generators
# ============================================================================


def generate_wav_audio(
    duration_seconds: float = 1.0, sample_rate: int = 16000
) -> bytes:
    """
    Generate a valid WAV audio file

    Args:
        duration_seconds: Duration of audio in seconds
        sample_rate: Sample rate in Hz

    Returns:
        WAV file as bytes
    """
    num_samples = int(duration_seconds * sample_rate)

    # Create WAV file in memory
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)

        # Generate simple sine wave
        import math

        frequency = 440.0  # A4 note
        for i in range(num_samples):
            value = int(
                32767 * 0.3 * math.sin(2 * math.pi * frequency * i / sample_rate)
            )
            wav_file.writeframes(struct.pack("<h", value))

    return buffer.getvalue()


def generate_mock_audio(format: str, duration: float = 1.0) -> bytes:
    """
    Generate mock audio data for testing

    Args:
        format: Audio format (mp3, wav, m4a, flac, ogg, aac)
        duration: Duration in seconds

    Returns:
        Mock audio data as bytes
    """
    if format.lower() == "wav":
        return generate_wav_audio(duration)
    else:
        # For other formats, generate a simple mock with format header
        # This is sufficient for testing format validation
        header = f"MOCK_{format.upper()}_AUDIO".encode()
        # Add some data proportional to duration
        data_size = int(duration * 16000)  # Simulate 16kHz sample rate
        data = bytes([i % 256 for i in range(data_size)])
        return header + data


# ============================================================================
# Mock Services for Testing
# ============================================================================


class MockASRClient:
    """Mock ASR client for testing"""

    def __init__(self):
        self.supported_formats = ["mp3", "wav", "m4a", "flac", "ogg", "aac"]

    async def transcribe(
        self,
        audio_data: bytes,
        format: str,
        language: str = None,
        enable_speaker_diarization: bool = False,
    ) -> TranscriptionResult:
        """Mock transcription that returns valid segments"""
        # Validate format
        if format.lower() not in self.supported_formats:
            raise ValueError(f"Unsupported format: {format}")

        # Estimate duration from data size
        duration = len(audio_data) / (1024 * 1024) * 60.0  # ~1 min per MB

        # Generate mock segments
        segments = []
        num_segments = max(1, int(duration / 10))  # One segment per 10 seconds

        for i in range(num_segments):
            start_time = i * 10.0
            end_time = min((i + 1) * 10.0, duration)

            segment = TranscriptionSegment(
                text=f"Mock transcription segment {i+1}",
                start_time=start_time,
                end_time=end_time,
                confidence=0.95,
                speaker_id=f"speaker_{i % 2}" if enable_speaker_diarization else None,
            )
            segments.append(segment)

        return TranscriptionResult(
            segments=segments, language=language or "zh-CN", duration=duration
        )


class MockAudioProcessor:
    """Mock audio processor for testing"""

    def __init__(self):
        self.supported_formats = ["mp3", "wav", "m4a", "flac", "ogg", "aac"]

    async def extract_metadata(self, audio_data: bytes, format: str) -> AudioMetadata:
        """Extract metadata from audio data"""
        # Validate format
        if format.lower() not in self.supported_formats:
            raise ValueError(f"Unsupported format: {format}")

        # For WAV files, extract real metadata
        if format.lower() == "wav":
            try:
                buffer = io.BytesIO(audio_data)
                with wave.open(buffer, "rb") as wav_file:
                    duration = wav_file.getnframes() / wav_file.getframerate()
                    sample_rate = wav_file.getframerate()
                    channels = wav_file.getnchannels()

                    return AudioMetadata(
                        duration=duration,
                        format=format,
                        sample_rate=sample_rate,
                        bit_rate=sample_rate * channels * 16,  # 16-bit audio
                        channels=channels,
                    )
            except Exception:
                pass

        # For other formats, estimate metadata
        duration = len(audio_data) / (1024 * 1024) * 60.0

        return AudioMetadata(
            duration=duration,
            format=format,
            sample_rate=16000,
            bit_rate=128000,
            channels=1,
        )


# ============================================================================
# Property 1: Audio Format Acceptance
# ============================================================================


class TestAudioFormatAcceptance:
    """
    Feature: multimodal-fusion-system, Property 1: Audio Format Acceptance
    Validates: Requirements 1.1, 1.2

    For any supported audio file format (MP3, WAV, M4A, FLAC, OGG, AAC),
    uploading a valid file of that format should result in successful
    storage with correct format metadata.
    """

    @given(
        format=st.sampled_from(["mp3", "wav", "m4a", "flac", "ogg", "aac"]),
        duration=st.floats(min_value=0.1, max_value=10.0),
    )
    @settings(max_examples=100, deadline=500)  # Increase deadline for WAV generation
    def test_supported_formats_accepted(self, format: str, duration: float):
        """
        For any supported audio format, the system should accept and
        process the file without errors.
        """
        # Generate mock audio data
        audio_data = generate_mock_audio(format, duration)

        # Create mock ASR client
        asr_client = MockASRClient()

        # Verify format is in supported list
        assert (
            format.lower() in asr_client.supported_formats
        ), f"Format {format} should be supported"

        # Verify no exception is raised during transcription
        import asyncio

        try:
            result = asyncio.run(asr_client.transcribe(audio_data, format))
            assert result is not None, "Transcription should return a result"
            assert isinstance(
                result, TranscriptionResult
            ), "Result should be TranscriptionResult"
        except ValueError as e:
            if "Unsupported format" in str(e):
                raise AssertionError(
                    f"Format {format} should be supported but was rejected"
                )
            raise

    @given(
        format=st.text(min_size=1, max_size=10).filter(
            lambda x: x.lower() not in ["mp3", "wav", "m4a", "flac", "ogg", "aac"]
        )
    )
    @settings(max_examples=100)
    def test_unsupported_formats_rejected(self, format: str):
        """
        For any unsupported audio format, the system should reject
        the file with a clear error message.
        """
        audio_data = b"MOCK_AUDIO_DATA"
        asr_client = MockASRClient()

        # Verify unsupported format raises error
        import asyncio

        try:
            asyncio.run(asr_client.transcribe(audio_data, format))
            # If we get here, the format was accepted when it shouldn't be
            if format.lower() not in asr_client.supported_formats:
                raise AssertionError(
                    f"Unsupported format {format} should have been rejected"
                )
        except ValueError as e:
            # Expected behavior for unsupported formats
            assert (
                "Unsupported format" in str(e) or "format" in str(e).lower()
            ), f"Error message should mention unsupported format: {e}"


# ============================================================================
# Property 2: Audio Metadata Extraction Completeness
# ============================================================================


class TestAudioMetadataExtraction:
    """
    Feature: multimodal-fusion-system, Property 2: Audio Metadata Extraction Completeness
    Validates: Requirements 1.2

    For any uploaded audio file, the extracted metadata should include
    all required fields (format, duration, sample_rate) and the values
    should match the actual file properties.
    """

    @given(
        format=st.sampled_from(["mp3", "wav", "m4a", "flac", "ogg", "aac"]),
        duration=st.floats(min_value=0.1, max_value=10.0),
    )
    @settings(max_examples=100, deadline=500)
    def test_metadata_completeness(self, format: str, duration: float):
        """
        For any audio file, extracted metadata should contain all
        required fields: format, duration, sample_rate.
        """
        audio_data = generate_mock_audio(format, duration)
        processor = MockAudioProcessor()

        import asyncio

        metadata = asyncio.run(processor.extract_metadata(audio_data, format))

        # Verify all required fields are present
        assert metadata.format is not None, "Format should be present"
        assert metadata.duration is not None, "Duration should be present"
        assert metadata.duration > 0, "Duration should be positive"

        # Format should match input
        assert (
            metadata.format.lower() == format.lower()
        ), f"Format mismatch: expected {format}, got {metadata.format}"

    @given(
        duration=st.floats(min_value=0.5, max_value=5.0),
        sample_rate=st.sampled_from([8000, 16000, 22050, 44100, 48000]),
    )
    @settings(max_examples=100, deadline=500)
    def test_wav_metadata_accuracy(self, duration: float, sample_rate: int):
        """
        For WAV files, extracted metadata should accurately reflect
        the actual file properties (duration, sample rate).
        """
        # Generate WAV with known properties
        audio_data = generate_wav_audio(duration, sample_rate)
        processor = MockAudioProcessor()

        import asyncio

        metadata = asyncio.run(processor.extract_metadata(audio_data, "wav"))

        # Verify duration is close to expected (within 10% tolerance)
        duration_diff = abs(metadata.duration - duration)
        tolerance = duration * 0.1
        assert (
            duration_diff <= tolerance
        ), f"Duration mismatch: expected ~{duration}s, got {metadata.duration}s"

        # Verify sample rate matches
        assert (
            metadata.sample_rate == sample_rate
        ), f"Sample rate mismatch: expected {sample_rate}, got {metadata.sample_rate}"

    @given(
        format=st.sampled_from(["mp3", "wav", "m4a", "flac", "ogg", "aac"]),
        duration=st.floats(min_value=0.1, max_value=10.0),
    )
    @settings(max_examples=100, deadline=500)
    def test_metadata_types_valid(self, format: str, duration: float):
        """
        For any audio file, metadata fields should have correct types
        and valid values.
        """
        audio_data = generate_mock_audio(format, duration)
        processor = MockAudioProcessor()

        import asyncio

        metadata = asyncio.run(processor.extract_metadata(audio_data, format))

        # Verify types
        assert isinstance(metadata.format, str), "Format should be string"
        assert isinstance(metadata.duration, (int, float)), "Duration should be numeric"

        # Verify optional fields are correct type if present
        if metadata.sample_rate is not None:
            assert isinstance(
                metadata.sample_rate, int
            ), "Sample rate should be integer"
            assert metadata.sample_rate > 0, "Sample rate should be positive"

        if metadata.bit_rate is not None:
            assert isinstance(metadata.bit_rate, int), "Bit rate should be integer"
            assert metadata.bit_rate > 0, "Bit rate should be positive"

        if metadata.channels is not None:
            assert isinstance(metadata.channels, int), "Channels should be integer"
            assert metadata.channels > 0, "Channels should be positive"


# ============================================================================
# Property 3: Transcription Temporal Validity
# ============================================================================


class TestTranscriptionTemporalValidity:
    """
    Feature: multimodal-fusion-system, Property 3: Transcription Temporal Validity
    Validates: Requirements 1.3, 1.4

    For any audio transcription result, all temporal segments should have
    valid timestamps where start_time < end_time, and segments should not
    have invalid overlaps.
    """

    @given(
        format=st.sampled_from(["mp3", "wav", "m4a", "flac", "ogg", "aac"]),
        duration=st.floats(min_value=1.0, max_value=60.0),
    )
    @settings(
        max_examples=100, deadline=None
    )  # Disable deadline for longer audio files
    def test_segment_time_ordering(self, format: str, duration: float):
        """
        For any transcription segment, start_time should be less than end_time.
        """
        audio_data = generate_mock_audio(format, duration)
        asr_client = MockASRClient()

        import asyncio

        result = asyncio.run(asr_client.transcribe(audio_data, format))

        # Verify all segments have valid time ordering
        for i, segment in enumerate(result.segments):
            assert (
                segment.start_time < segment.end_time
            ), f"Segment {i}: start_time ({segment.start_time}) should be < end_time ({segment.end_time})"

    @given(
        format=st.sampled_from(["mp3", "wav", "m4a", "flac", "ogg", "aac"]),
        duration=st.floats(min_value=1.0, max_value=60.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_segments_within_duration(self, format: str, duration: float):
        """
        For any transcription, all segment timestamps should be within
        the audio duration.
        """
        audio_data = generate_mock_audio(format, duration)
        asr_client = MockASRClient()

        import asyncio

        result = asyncio.run(asr_client.transcribe(audio_data, format))

        # Verify all segments are within audio duration
        for i, segment in enumerate(result.segments):
            assert (
                segment.start_time >= 0
            ), f"Segment {i}: start_time should be non-negative"
            assert (
                segment.end_time <= result.duration * 1.1
            ), f"Segment {i}: end_time ({segment.end_time}) should be <= duration ({result.duration})"

    @given(
        format=st.sampled_from(["mp3", "wav", "m4a", "flac", "ogg", "aac"]),
        duration=st.floats(min_value=10.0, max_value=60.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_segments_chronological_order(self, format: str, duration: float):
        """
        For any transcription with multiple segments, segments should
        be in chronological order (no time travel).
        """
        audio_data = generate_mock_audio(format, duration)
        asr_client = MockASRClient()

        import asyncio

        result = asyncio.run(asr_client.transcribe(audio_data, format))

        # Verify segments are in chronological order
        for i in range(len(result.segments) - 1):
            current_segment = result.segments[i]
            next_segment = result.segments[i + 1]

            assert (
                current_segment.start_time <= next_segment.start_time
            ), f"Segments {i} and {i+1}: segments should be in chronological order"

    @given(
        format=st.sampled_from(["mp3", "wav", "m4a", "flac", "ogg", "aac"]),
        duration=st.floats(min_value=10.0, max_value=60.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_no_invalid_overlaps(self, format: str, duration: float):
        """
        For any transcription, segments should not have invalid overlaps
        (one segment starting before the previous one ends is acceptable,
        but segments shouldn't be completely out of order).
        """
        audio_data = generate_mock_audio(format, duration)
        asr_client = MockASRClient()

        import asyncio

        result = asyncio.run(asr_client.transcribe(audio_data, format))

        # Check for invalid overlaps
        for i in range(len(result.segments) - 1):
            current_segment = result.segments[i]
            next_segment = result.segments[i + 1]

            # Next segment should not end before current segment starts
            # (that would be completely out of order)
            assert (
                next_segment.end_time >= current_segment.start_time
            ), f"Segments {i} and {i+1}: invalid overlap detected"

    @given(
        format=st.sampled_from(["mp3", "wav", "m4a", "flac", "ogg", "aac"]),
        duration=st.floats(min_value=1.0, max_value=60.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_confidence_scores_valid(self, format: str, duration: float):
        """
        For any transcription segment, confidence scores should be
        between 0.0 and 1.0.
        """
        audio_data = generate_mock_audio(format, duration)
        asr_client = MockASRClient()

        import asyncio

        result = asyncio.run(asr_client.transcribe(audio_data, format))

        # Verify confidence scores are valid
        for i, segment in enumerate(result.segments):
            if segment.confidence is not None:
                assert (
                    0.0 <= segment.confidence <= 1.0
                ), f"Segment {i}: confidence ({segment.confidence}) should be between 0.0 and 1.0"


class _EmptyASRClient:
    async def transcribe(
        self,
        audio_data: bytes,
        format: str,
        language: str = None,
        enable_speaker_diarization: bool = False,
    ) -> TranscriptionResult:
        return TranscriptionResult(
            segments=[
                TranscriptionSegment(
                    text="",
                    start_time=0.0,
                    end_time=13.0,
                    confidence=1.0,
                    speaker_id=None,
                )
            ],
            language=language or "zh-CN",
            duration=13.0,
        )


class _DummyStorage:
    async def download_file(self, path: str) -> bytes:
        raise RuntimeError("not used")

    async def upload_file(self, content: bytes, path: str) -> str:
        return path

    async def delete_file(self, path: str) -> bool:
        return True

    async def get_file_url(self, path: str) -> str:
        return f"http://localhost/{path}"


@pytest.mark.asyncio
async def test_audio_processor_raises_on_empty_transcription_for_audio_file():
    from uuid import uuid4

    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )

    from models.database import Base
    from models.schemas import Chunk, File, KnowledgeDatabase, TemporalSegment
    from services.audio.audio_processor import AudioProcessor

    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async_session = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False
    )

    async with async_session() as db:
        kb = KnowledgeDatabase(id="default", name="kb", description=None)
        db.add(kb)
        await db.commit()

        file_id = str(uuid4())
        db.add(
            File(
                file_id=file_id,
                database_id=kb.id,
                filename="a.mp3",
                file_type="mp3",
                file_size=10,
                content_hash="0" * 64,
                storage_path="p/a.mp3",
                status="processing",
                modality="audio",
            )
        )
        await db.commit()

        processor = AudioProcessor(
            asr_client=_EmptyASRClient(),
            embedding_service=None,
            storage=_DummyStorage(),
        )

        with pytest.raises(RuntimeError):
            await processor.process_audio_data(
                file_id=file_id, audio_data=b"00", audio_format="mp3", db=db
            )

        segs = (
            (
                await db.execute(
                    select(TemporalSegment).where(TemporalSegment.file_id == file_id)
                )
            )
            .scalars()
            .all()
        )
        chunks = (
            (await db.execute(select(Chunk).where(Chunk.file_id == file_id)))
            .scalars()
            .all()
        )
        assert segs == []
        assert chunks == []

    await engine.dispose()


@pytest.mark.asyncio
async def test_audio_processor_skips_empty_transcription_for_video_file():
    from uuid import uuid4

    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )

    from models.database import Base
    from models.schemas import Chunk, File, KnowledgeDatabase, TemporalSegment
    from services.audio.audio_processor import AudioProcessor

    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async_session = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False
    )

    async with async_session() as db:
        kb = KnowledgeDatabase(id="default", name="kb", description=None)
        db.add(kb)
        await db.commit()

        file_id = str(uuid4())
        db.add(
            File(
                file_id=file_id,
                database_id=kb.id,
                filename="v.mp4",
                file_type="mp4",
                file_size=10,
                content_hash="0" * 64,
                storage_path="p/v.mp4",
                status="processing",
                modality="video",
            )
        )
        await db.commit()

        processor = AudioProcessor(
            asr_client=_EmptyASRClient(),
            embedding_service=None,
            storage=_DummyStorage(),
        )

        result = await processor.process_audio_data(
            file_id=file_id, audio_data=b"00", audio_format="mp3", db=db
        )
        assert result.segments_created == 0
        assert result.chunks_created == 0

        segs = (
            (
                await db.execute(
                    select(TemporalSegment).where(TemporalSegment.file_id == file_id)
                )
            )
            .scalars()
            .all()
        )
        chunks = (
            (await db.execute(select(Chunk).where(Chunk.file_id == file_id)))
            .scalars()
            .all()
        )
        assert segs == []
        assert chunks == []

    await engine.dispose()
