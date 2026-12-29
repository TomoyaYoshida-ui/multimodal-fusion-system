"""
Audio Processor Service
Handles audio file processing including transcription and feature extraction
"""

import io
import os
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .asr_client import ASRClient, TranscriptionResult, TranscriptionSegment

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from config.settings import settings
from models.schemas import Chunk, File, TemporalSegment
from services.embedding.embedding_service import EmbeddingService
from storage.base import BaseStorage


@dataclass
class AudioMetadata:
    """Audio file metadata"""

    duration: float  # Duration in seconds
    format: str  # Audio format (mp3, wav, etc.)
    sample_rate: Optional[int] = None  # Sample rate in Hz
    bit_rate: Optional[int] = None  # Bit rate in bps
    channels: Optional[int] = None  # Number of audio channels


@dataclass
class AudioProcessingResult:
    """Result of audio processing"""

    file_id: str
    transcription: TranscriptionResult
    metadata: AudioMetadata
    segments_created: int
    chunks_created: int


class AudioProcessor:
    """
    Handles audio file processing including transcription and feature extraction
    """

    def __init__(
        self,
        asr_client: ASRClient,
        embedding_service: EmbeddingService,
        storage: BaseStorage,
    ):
        """
        Initialize AudioProcessor

        Args:
            asr_client: ASR client for transcription
            embedding_service: Service for generating embeddings
            storage: Storage service for file operations
        """
        self.asr_client = asr_client
        self.embedding_service = embedding_service
        self.storage = storage

    def _is_valid_segment(self, text: str) -> bool:
        """
        检查segment是否有效（不应被过滤）

        过滤规则：
        1. 空白内容
        2. 长度过短（去除标点后 <= MIN_SEGMENT_LENGTH）
        3. 纯语气词（去除标点后完全匹配FILLER_WORDS）

        Args:
            text: segment文本内容

        Returns:
            True if valid, False if should be filtered
        """
        import re

        if not settings.FILTER_FILLER_WORDS:
            return True  # 过滤功能禁用，所有segment有效

        # 1. 检查空白
        if not text or not text.strip():
            return False

        # 2. 去除标点符号
        # 中文标点：。，、；：？！…—·ˉˇ¨''""々～‖∶＂＇｀｜〃〔〕〈〉《》「」『』．〖〗【】（）［］｛｝
        # 英文标点：.,;:?!-'"
        clean_text = re.sub(
            r"""[。，、；：？！…—·ˉˇ¨'"々～‖∶＂＇｀｜〃〔〕〈〉《》「」『』．〖〗【】（）［］｛｝\.,;:?!\-\s]+""",
            "",
            text,
        )

        # 3. 检查长度
        if len(clean_text) <= settings.MIN_SEGMENT_LENGTH:
            return False

        # 4. 检查是否为纯语气词
        if clean_text.lower() in [w.lower() for w in settings.FILLER_WORDS]:
            return False

        return True

    async def process_audio_data(
        self,
        file_id: str,
        audio_data: bytes,
        audio_format: str,
        db: AsyncSession,
        modality: str = "audio",
        language: Optional[str] = None,
        enable_speaker_diarization: bool = None,
    ) -> AudioProcessingResult:
        import logging
        from utils.timestamp_utils import TimestampValidator, TimestampFormatter

        logger = logging.getLogger(__name__)

        stmt = select(File).where(File.file_id == file_id)
        result = await db.execute(stmt)
        file_record = result.scalar_one_or_none()
        if not file_record:
            raise ValueError(f"File not found: {file_id}")

        metadata = await self._extract_metadata(audio_data, audio_format)

        file_record.sample_rate = metadata.sample_rate
        if file_record.modality == "audio":
            file_record.duration = metadata.duration
            file_record.codec = audio_format
        await db.commit()

        if enable_speaker_diarization is None:
            enable_speaker_diarization = settings.ENABLE_SPEAKER_DIARIZATION

        # Check if audio needs to be split due to size constraints
        # Qwen API has a 6MB request body limit
        # Base64 encoding increases size by ~33%, so limit raw audio to ~4MB
        MAX_AUDIO_SIZE = 4 * 1024 * 1024  # 4MB

        if len(audio_data) > MAX_AUDIO_SIZE:
            # Split audio into chunks and transcribe separately
            transcription = await self._transcribe_large_audio(
                audio_data=audio_data,
                audio_format=audio_format,
                language=language,
                enable_speaker_diarization=enable_speaker_diarization,
                duration=metadata.duration,
            )
        else:
            # Transcribe directly
            transcription = await self.asr_client.transcribe(
                audio_data=audio_data,
                format=audio_format,
                language=language,
                enable_speaker_diarization=enable_speaker_diarization,
            )

        segments_created = 0
        chunks_created = 0

        # Filter valid segments
        # Allow segments without timestamps (start_time == end_time == 0)
        total_segments = len(transcription.segments or [])
        valid_segments = [
            s
            for s in (transcription.segments or [])
            if self._is_valid_segment(s.text or "")
            and (
                (s.start_time or 0) < (s.end_time or 0)
                or ((s.start_time or 0) == 0 and (s.end_time or 0) == 0)
            )
        ]

        filtered_count = total_segments - len(valid_segments)
        if filtered_count > 0:
            logger.info(
                f"Filtered {filtered_count}/{total_segments} segments "
                f"for file {file_id} (filler words/short content/invalid timing)"
            )
            # Detailed debug logging for filtered segments
            for s in transcription.segments or []:
                if not self._is_valid_segment(s.text or ""):
                    logger.debug(
                        f"Filtered segment: '{(s.text or '').strip()}' "
                        f"({s.start_time:.2f}s - {s.end_time:.2f}s)"
                    )

        if not valid_segments and file_record.modality == "video":
            fallback_segments = [
                s
                for s in (transcription.segments or [])
                if (s.text or "").strip()
                and (
                    (s.start_time or 0) < (s.end_time or 0)
                    or ((s.start_time or 0) == 0 and (s.end_time or 0) == 0)
                )
            ]
            if fallback_segments:
                logger.warning(
                    f"Video file {file_id} has no segments after filler filtering, "
                    f"fallback to raw ASR segments: {len(fallback_segments)}"
                )
                valid_segments = fallback_segments

        if not valid_segments:
            if file_record.modality == "video":
                transcription = TranscriptionResult(
                    segments=[],
                    language=getattr(transcription, "language", None) or "unknown",
                    duration=float(
                        getattr(transcription, "duration", None)
                        or (metadata.duration or 0.0)
                    ),
                )
                return AudioProcessingResult(
                    file_id=file_id,
                    transcription=transcription,
                    metadata=metadata,
                    segments_created=0,
                    chunks_created=0,
                )
            raise RuntimeError(
                f"ASR returned empty transcription for audio file {file_id}"
            )

        # Get file duration in milliseconds for validation
        file_duration_ms = None
        if file_record.duration is not None:
            file_duration_ms = TimestampFormatter.seconds_to_milliseconds(
                file_record.duration
            )

        for segment in valid_segments:
            # Convert ASR timestamps from seconds to milliseconds
            start_time_ms = TimestampFormatter.seconds_to_milliseconds(
                segment.start_time
            )
            end_time_ms = TimestampFormatter.seconds_to_milliseconds(segment.end_time)
            original_start_time_ms = start_time_ms
            original_end_time_ms = end_time_ms

            if start_time_ms < 0:
                start_time_ms = 0
            if end_time_ms < 0:
                end_time_ms = 0

            if file_duration_ms is not None:
                if start_time_ms >= file_duration_ms:
                    logger.warning(
                        f"Segment start time exceeds file duration for file {file_id}. "
                        f"start_time={start_time_ms}ms, duration={file_duration_ms}ms. "
                        f"Skipping this segment."
                    )
                    continue
                if end_time_ms > file_duration_ms:
                    logger.warning(
                        f"Clamping segment end time for file {file_id}: "
                        f"{end_time_ms}ms -> {file_duration_ms}ms"
                    )
                    end_time_ms = file_duration_ms

            if end_time_ms <= start_time_ms:
                if (
                    file_duration_ms is not None
                    and start_time_ms + 1 <= file_duration_ms
                ):
                    end_time_ms = min(start_time_ms + 1, file_duration_ms)
                else:
                    logger.warning(
                        f"Invalid segment range after normalization for file {file_id}. "
                        f"start_time={start_time_ms}ms, end_time={end_time_ms}ms. "
                        f"Skipping this segment."
                    )
                    continue

            # Validate timestamps before creating Temporal_Segment
            try:
                TimestampValidator.validate_segment_timestamps(
                    start_time_ms=start_time_ms,
                    end_time_ms=end_time_ms,
                    file_duration_ms=file_duration_ms,
                )
            except ValueError as e:
                # Log warning and skip invalid segment
                logger.warning(
                    f"Invalid timestamp for segment in file {file_id}: {e}. "
                    f"Segment text: '{(segment.text or '').strip()[:50]}...', "
                    f"start_time: {segment.start_time}s ({original_start_time_ms}ms -> {start_time_ms}ms), "
                    f"end_time: {segment.end_time}s ({original_end_time_ms}ms -> {end_time_ms}ms). "
                    f"Skipping this segment."
                )
                continue

            segment_id = str(uuid.uuid4())
            temporal_segment = TemporalSegment(
                segment_id=segment_id,
                file_id=file_id,
                modality=modality,
                start_time=start_time_ms,  # Store in milliseconds
                end_time=end_time_ms,  # Store in milliseconds
                content=(segment.text or "").strip(),
                speaker_id=segment.speaker_id,
                confidence=(
                    int(segment.confidence * 100) if segment.confidence else None
                ),
                created_at=datetime.utcnow(),
            )
            db.add(temporal_segment)
            segments_created += 1

            chunks = await self._chunk_segment(
                segment_text=(segment.text or "").strip(),
                segment_id=segment_id,
                file_id=file_id,
                start_time=TimestampFormatter.milliseconds_to_seconds(start_time_ms),
                end_time=TimestampFormatter.milliseconds_to_seconds(end_time_ms),
            )

            for chunk_index, chunk_data in enumerate(chunks):
                chunk_id = str(uuid.uuid4())
                chunk = Chunk(
                    chunk_id=chunk_id,
                    file_id=file_id,
                    content=chunk_data["content"],
                    chunk_index=chunk_index,
                    modality=modality,
                    segment_id=segment_id,
                    start_time=chunk_data["start_time"],  # Already in seconds (Float)
                    end_time=chunk_data["end_time"],  # Already in seconds (Float)
                    created_at=datetime.utcnow(),
                )
                db.add(chunk)
                chunks_created += 1

        await db.commit()

        return AudioProcessingResult(
            file_id=file_id,
            transcription=transcription,
            metadata=metadata,
            segments_created=segments_created,
            chunks_created=chunks_created,
        )

    async def process_audio(
        self,
        file_id: str,
        audio_path: str,
        db: AsyncSession,
        modality: str = "audio",
        language: Optional[str] = None,
        enable_speaker_diarization: bool = None,
    ) -> AudioProcessingResult:
        """
        Process audio file through complete pipeline

        Steps:
        1. Download audio from storage
        2. Extract metadata (duration, format, sample_rate)
        3. Transcribe using ASR API
        4. Chunk transcript by temporal segments
        5. Generate embeddings for each segment
        6. Store embeddings with timestamps

        Args:
            file_id: File ID in database
            audio_path: Path to audio file in storage
            db: Database session
            language: Language code (optional, auto-detect if None)
            enable_speaker_diarization: Enable speaker diarization (uses settings default if None)

        Returns:
            AudioProcessingResult with processing details

        Raises:
            Exception: If processing fails
        """
        audio_data = await self.storage.download_file(audio_path)

        # Extract audio format from audio_path (not from original filename)
        # For video files, the audio is extracted as mp3
        audio_format = audio_path.split(".")[-1].lower()

        # If audio_path doesn't have extension, default to mp3 (from video extraction)
        if audio_format == audio_path.lower():
            audio_format = "mp3"
        return await self.process_audio_data(
            file_id=file_id,
            audio_data=audio_data,
            audio_format=audio_format,
            db=db,
            modality=modality,
            language=language,
            enable_speaker_diarization=enable_speaker_diarization,
        )

    async def _extract_metadata(
        self, audio_data: bytes, audio_format: str
    ) -> AudioMetadata:
        """
        Extract audio metadata

        Args:
            audio_data: Audio file content
            audio_format: Audio format (mp3, wav, etc.)

        Returns:
            AudioMetadata object
        """
        # Try to extract metadata using mutagen or similar library
        # For now, provide basic metadata with estimation
        try:
            # Try to use mutagen if available
            import mutagen
            from mutagen import File as MutagenFile

            # Create a file-like object from bytes
            audio_file = io.BytesIO(audio_data)
            audio_info = MutagenFile(audio_file)

            if audio_info is not None:
                duration = (
                    audio_info.info.length
                    if hasattr(audio_info.info, "length")
                    else 0.0
                )
                sample_rate = (
                    audio_info.info.sample_rate
                    if hasattr(audio_info.info, "sample_rate")
                    else None
                )
                bit_rate = (
                    audio_info.info.bitrate
                    if hasattr(audio_info.info, "bitrate")
                    else None
                )
                channels = (
                    audio_info.info.channels
                    if hasattr(audio_info.info, "channels")
                    else None
                )

                return AudioMetadata(
                    duration=duration,
                    format=audio_format,
                    sample_rate=sample_rate,
                    bit_rate=bit_rate,
                    channels=channels,
                )
        except ImportError:
            # mutagen not available, use estimation
            pass
        except Exception:
            # Error extracting metadata, use estimation
            pass

        # Fallback: estimate duration based on file size
        # Rough estimate: ~1 minute per 1MB for compressed audio
        estimated_duration = len(audio_data) / (1024 * 1024) * 60.0

        return AudioMetadata(
            duration=estimated_duration,
            format=audio_format,
            sample_rate=None,
            bit_rate=None,
            channels=None,
        )

    async def _chunk_segment(
        self,
        segment_text: str,
        segment_id: str,
        file_id: str,
        start_time: float,
        end_time: float,
        chunk_size: int = settings.TRANSCRIPT_CHUNK_SIZE,
        chunk_overlap: int = settings.TRANSCRIPT_CHUNK_OVERLAP,
    ) -> List[dict]:
        """
        将一个转录片段切分为更小的块以提高检索精度
        支持中英文混合切分
        """
        import logging
        import re
        from utils.timestamp_utils import TimestampFormatter

        logger = logging.getLogger(__name__)

        if not segment_text or not segment_text.strip():
            return []

        # 简单的中英文混合切分逻辑
        # 对于中文，按字符切分；对于英文，按单词切分
        tokens = re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9\']+", segment_text)

        if not tokens:
            return []

        num_tokens = len(tokens)
        start_time_ms = TimestampFormatter.seconds_to_milliseconds(start_time)
        end_time_ms = TimestampFormatter.seconds_to_milliseconds(end_time)
        duration_ms = end_time_ms - start_time_ms

        if num_tokens <= chunk_size:
            return [
                {
                    "content": segment_text,
                    "start_time": start_time,
                    "end_time": end_time,
                }
            ]

        chunks = []
        # 使用滑动窗口切分
        step = chunk_size - chunk_overlap
        if step <= 0:
            step = chunk_size

        for i in range(0, num_tokens, step):
            end_idx = min(i + chunk_size, num_tokens)
            chunk_tokens = tokens[i:end_idx]

            # 重组文本
            chunk_text = ""
            for j, token in enumerate(chunk_tokens):
                chunk_text += token
                # 如果当前 token 是英文且下一个也是英文，加空格
                if j < len(chunk_tokens) - 1:
                    if re.match(r"[a-zA-Z0-9\']+", token) and re.match(
                        r"[a-zA-Z0-9\']+", chunk_tokens[j + 1]
                    ):
                        chunk_text += " "

            if not chunk_text:
                continue

            # 估算时间戳
            chunk_start_ms = start_time_ms + (i / num_tokens) * duration_ms
            chunk_end_ms = start_time_ms + (end_idx / num_tokens) * duration_ms

            chunks.append(
                {
                    "content": chunk_text,
                    "start_time": chunk_start_ms / 1000.0,
                    "end_time": chunk_end_ms / 1000.0,
                }
            )

            if end_idx == num_tokens:
                break

        return chunks

    async def _transcribe_large_audio(
        self,
        audio_data: bytes,
        audio_format: str,
        language: Optional[str],
        enable_speaker_diarization: bool,
        duration: float,
    ) -> TranscriptionResult:
        """
        Transcribe large audio files by splitting into chunks using ffmpeg

        Args:
            audio_data: Audio file content
            audio_format: Audio format
            language: Language code
            enable_speaker_diarization: Enable speaker diarization
            duration: Total audio duration in seconds

        Returns:
            TranscriptionResult with combined segments from all chunks
        """
        import logging

        logger = logging.getLogger(__name__)

        # Split audio into chunks using configured duration
        chunk_duration = settings.AUDIO_CHUNK_DURATION  # 30 seconds by default
        all_segments = []

        # Create temporary file for input audio
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=f".{audio_format}"
        ) as temp_input:
            temp_input.write(audio_data)
            temp_input_path = temp_input.name

        try:
            # Calculate number of chunks
            num_chunks = int(duration / chunk_duration) + 1
            logger.info(
                f"Splitting audio into {num_chunks} chunks of {chunk_duration}s each (total duration: {duration}s)"
            )

            for chunk_idx in range(num_chunks):
                # Record the start time offset for this chunk
                start_time = chunk_idx * chunk_duration

                # Create temporary file for chunk
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=f".{audio_format}"
                ) as temp_chunk:
                    temp_chunk_path = temp_chunk.name

                try:
                    # Extract chunk using ffmpeg
                    cmd = [
                        "ffmpeg",
                        "-i",
                        temp_input_path,
                        "-ss",
                        str(start_time),
                        "-t",
                        str(chunk_duration),
                        "-acodec",
                        "copy",
                        "-y",
                        temp_chunk_path,
                    ]

                    subprocess.run(cmd, capture_output=True, check=True)

                    # Read chunk data
                    with open(temp_chunk_path, "rb") as f:
                        chunk_data = f.read()

                    # Skip empty chunks
                    if len(chunk_data) < 1000:  # Less than 1KB
                        logger.debug(
                            f"Skipping empty chunk {chunk_idx} (size: {len(chunk_data)} bytes)"
                        )
                        continue

                    logger.info(
                        f"Transcribing chunk {chunk_idx} (start_time: {start_time}s, size: {len(chunk_data)} bytes)"
                    )

                    # Transcribe chunk
                    chunk_result = await self.asr_client.transcribe(
                        audio_data=chunk_data,
                        format=audio_format,
                        language=language,
                        enable_speaker_diarization=enable_speaker_diarization,
                    )

                    logger.info(
                        f"Chunk {chunk_idx} transcribed: {len(chunk_result.segments)} segments"
                    )

                    # Adjust timestamps by adding the chunk's start time offset
                    # This ensures segments reflect their position in the original audio
                    for segment in chunk_result.segments:
                        adjusted_segment = TranscriptionSegment(
                            text=segment.text,
                            start_time=segment.start_time
                            + start_time,  # Add chunk offset
                            end_time=segment.end_time + start_time,  # Add chunk offset
                            confidence=segment.confidence,
                            speaker_id=segment.speaker_id,
                        )
                        all_segments.append(adjusted_segment)

                finally:
                    # Clean up chunk file
                    if os.path.exists(temp_chunk_path):
                        os.remove(temp_chunk_path)

        finally:
            # Clean up input file
            if os.path.exists(temp_input_path):
                os.remove(temp_input_path)

        logger.info(
            f"Large audio transcription complete: {len(all_segments)} total segments"
        )

        # Return combined result
        return TranscriptionResult(
            segments=all_segments,
            language=language or "zh-CN",
            duration=duration,
        )
