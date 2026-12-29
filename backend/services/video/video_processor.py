"""
Video Processor Service
Handles video file processing by extracting audio and running the audio pipeline
"""

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .vision_client import VisionClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from models.schemas import File
from services.audio.audio_processor import AudioProcessor
from storage.base import BaseStorage


@dataclass
class VideoMetadata:
    """Video file metadata"""

    duration: float  # Duration in seconds
    resolution: str  # Resolution (e.g., "1920x1080")
    fps: float  # Frames per second
    codec: str  # Video codec
    width: int  # Video width in pixels
    height: int  # Video height in pixels
    has_audio: bool  # Whether video has audio track
    has_subtitles: bool  # Whether video has subtitles


@dataclass
class VideoProcessingResult:
    """Result of video processing"""

    file_id: str
    metadata: VideoMetadata
    frames_extracted: int
    visual_segments_created: int
    audio_segments_created: int
    chunks_created: int
    subtitles_extracted: bool


class VideoProcessor:
    """
    Handles video file processing including frame extraction and audio separation
    """

    def __init__(
        self,
        vision_client: Optional[VisionClient],
        audio_processor: AudioProcessor,
        storage: BaseStorage,
    ):
        """
        Initialize VideoProcessor

        Args:
            vision_client: Vision client for frame understanding
            audio_processor: Audio processor for audio track processing
            storage: Storage service for file operations
        """
        self.vision_client = vision_client
        self.audio_processor = audio_processor
        self.storage = storage

    async def process_video(
        self,
        file_id: str,
        video_path: str,
        db: AsyncSession,
        frame_interval: Optional[float] = None,
        enable_subtitle_extraction: bool = None,
        process_visual: bool = True,
    ) -> VideoProcessingResult:
        """
        Process video file through complete pipeline

        Steps:
        1. Download video from storage
        2. Extract metadata (resolution, duration, fps, codec)
        3. Extract audio track
        4. Process audio through AudioProcessor

        Args:
            file_id: File ID in database
            video_path: Path to video file in storage
            db: Database session
            frame_interval: Frame extraction interval in seconds (uses settings default if None)
            enable_subtitle_extraction: Enable subtitle extraction (uses settings default if None)

        Returns:
            VideoProcessingResult with processing details

        Raises:
            Exception: If processing fails
        """
        import logging

        logger = logging.getLogger(__name__)

        # Get file record
        stmt = select(File).where(File.file_id == file_id)
        result = await db.execute(stmt)
        file_record = result.scalar_one_or_none()
        if not file_record:
            raise ValueError(f"File not found: {file_id}")

        # 路径安全验证：防止路径遍历攻击
        if '..' in video_path or video_path.startswith('/') or video_path.startswith('\\'):
            raise ValueError("非法文件路径")

        # Download video from storage
        video_data = await self.storage.download_file(video_path)

        # Create temporary file for video processing
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
            temp_video.write(video_data)
            temp_video_path = temp_video.name

        try:
            # Extract metadata
            metadata = await self._extract_metadata(temp_video_path)

            # Update file record with metadata (including duration)
            file_record.duration = metadata.duration
            file_record.resolution = metadata.resolution
            file_record.frame_rate = metadata.fps
            file_record.codec = metadata.codec
            await db.commit()

            logger.info(
                f"Updated file record {file_id} with video metadata: "
                f"duration={metadata.duration:.2f}s, resolution={metadata.resolution}, "
                f"fps={metadata.fps:.2f}, has_audio={metadata.has_audio}"
            )

            # Extract and process audio track
            audio_segments_created = 0
            audio_chunks_created = 0
            if metadata.has_audio:
                logger.info(f"Extracting audio track from video {file_id}")
                try:
                    audio_path = await self._extract_audio_track(temp_video_path)
                    try:
                        # Upload audio to storage
                        audio_filename = f"{file_id}_audio.mp3"
                        audio_storage_path = f"temp/{audio_filename}"

                        with open(audio_path, "rb") as audio_file:
                            audio_data = audio_file.read()
                            await self.storage.upload_file(
                                audio_data, audio_storage_path
                            )

                        logger.info(
                            f"Processing audio track for video {file_id}, "
                            f"video duration: {metadata.duration:.2f}s"
                        )

                        # 处理音频（转录和切片）
                        audio_result = await self.audio_processor.process_audio(
                            file_id=file_id,
                            audio_path=audio_storage_path,
                            db=db,
                            modality="video",  # 明确指定为视频模态
                        )
                        audio_segments_created = audio_result.segments_created
                        audio_chunks_created = audio_result.chunks_created

                        logger.info(
                            f"Audio processing completed for video {file_id}: "
                            f"{audio_segments_created} segments, {audio_chunks_created} chunks created"
                        )

                        # Clean up temporary audio file from storage
                        await self.storage.delete_file(audio_storage_path)
                    finally:
                        # Clean up local temporary audio file
                        if os.path.exists(audio_path):
                            os.remove(audio_path)
                except Exception as audio_error:
                    # Log audio processing error but don't fail the entire video processing
                    logger.error(
                        f"Audio processing failed for {file_id}: {audio_error}"
                    )
                    # Continue without audio processing
            else:
                logger.info(
                    f"Video {file_id} has no audio track, skipping audio processing"
                )

            return VideoProcessingResult(
                file_id=file_id,
                metadata=metadata,
                frames_extracted=0,
                visual_segments_created=0,
                audio_segments_created=audio_segments_created,
                chunks_created=audio_chunks_created,
                subtitles_extracted=False,
            )

        finally:
            # Clean up temporary video file
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)

    async def _extract_metadata(self, video_path: str) -> VideoMetadata:
        """
        Extract video metadata using ffmpeg

        Args:
            video_path: Path to video file

        Returns:
            VideoMetadata object
        """
        import logging

        logger = logging.getLogger(__name__)

        try:
            # Use ffprobe to extract metadata
            cmd = [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                video_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, check=True)

            import json

            data = json.loads(result.stdout)

            # Extract video stream info
            video_stream = None
            audio_stream = None
            subtitle_stream = None

            for stream in data.get("streams", []):
                if stream.get("codec_type") == "video" and video_stream is None:
                    video_stream = stream
                elif stream.get("codec_type") == "audio" and audio_stream is None:
                    audio_stream = stream
                elif stream.get("codec_type") == "subtitle" and subtitle_stream is None:
                    subtitle_stream = stream

            if not video_stream:
                raise ValueError("No video stream found in file")

            # Extract metadata
            duration = float(data.get("format", {}).get("duration", 0))
            width = int(video_stream.get("width", 0))
            height = int(video_stream.get("height", 0))
            resolution = f"{width}x{height}"

            # Calculate FPS
            fps_str = video_stream.get("r_frame_rate", "0/1")
            fps_parts = fps_str.split("/")
            fps = (
                float(fps_parts[0]) / float(fps_parts[1])
                if len(fps_parts) == 2
                else 0.0
            )

            codec = video_stream.get("codec_name", "unknown")

            # Log metadata extraction results
            logger.info(
                f"Extracted video metadata: duration={duration:.2f}s, "
                f"resolution={resolution}, fps={fps:.2f}, codec={codec}, "
                f"has_audio={audio_stream is not None}, has_subtitles={subtitle_stream is not None}"
            )

            return VideoMetadata(
                duration=duration,
                resolution=resolution,
                fps=fps,
                codec=codec,
                width=width,
                height=height,
                has_audio=audio_stream is not None,
                has_subtitles=subtitle_stream is not None,
            )

        except subprocess.CalledProcessError as e:
            raise Exception(f"Failed to extract video metadata: {e}")
        except Exception as e:
            raise Exception(f"Error extracting video metadata: {e}")

    async def _extract_frames(
        self, video_path: str, frame_interval: float, duration: float
    ) -> Tuple[List[bytes], List[float]]:
        """
        Extract key frames from video at specified intervals using opencv

        Args:
            video_path: Path to video file
            frame_interval: Interval between frames in seconds
            duration: Total video duration in seconds

        Returns:
            Tuple of (frames as bytes, timestamps in seconds)
        """
        frames = []
        timestamps = []

        try:
            try:
                import cv2  # type: ignore

                cap = cv2.VideoCapture(video_path)

                if not cap.isOpened():
                    raise Exception("Failed to open video file")

                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                frame_step = int(fps * frame_interval) if fps else 0
                if frame_step <= 0:
                    cap.release()
                    raise Exception("Invalid FPS for frame extraction")

                frame_indices = range(0, total_frames, frame_step)

                for frame_idx in frame_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

                    ret, frame = cap.read()
                    if not ret:
                        break

                    ret, buffer = cv2.imencode(".jpg", frame)
                    if not ret:
                        continue

                    frames.append(buffer.tobytes())
                    timestamps.append(frame_idx / fps)

                cap.release()
                return frames, timestamps
            except Exception as e:
                if 'recursion is detected during loading of "cv2"' not in str(e):
                    raise
                return await self._extract_frames_ffmpeg(
                    video_path=video_path,
                    frame_interval=frame_interval,
                    duration=duration,
                )

        except Exception as e:
            return await self._extract_frames_ffmpeg(
                video_path=video_path,
                frame_interval=frame_interval,
                duration=duration,
            )

    async def _extract_frames_ffmpeg(
        self, video_path: str, frame_interval: float, duration: float
    ) -> Tuple[List[bytes], List[float]]:
        with tempfile.TemporaryDirectory() as temp_dir:
            out_pattern = os.path.join(temp_dir, "frame_%06d.jpg")
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                video_path,
                "-vf",
                f"fps=1/{frame_interval}",
                "-q:v",
                "3",
                out_pattern,
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
            except subprocess.CalledProcessError as e:
                err = e.stderr.decode("utf-8", errors="ignore") if e.stderr else str(e)
                raise Exception(f"Failed to extract frames: {err}")

            frame_files = [
                os.path.join(temp_dir, f)
                for f in sorted(os.listdir(temp_dir))
                if f.lower().endswith(".jpg")
            ]
            frames: List[bytes] = []
            timestamps: List[float] = []
            for i, fp in enumerate(frame_files):
                try:
                    with open(fp, "rb") as f:
                        frames.append(f.read())
                except Exception:
                    continue
                ts = i * frame_interval
                if duration and ts > duration:
                    break
                timestamps.append(ts)

            return frames, timestamps

    async def _extract_audio_track(self, video_path: str) -> str:
        """
        Extract audio track from video and save as temporary file

        Args:
            video_path: Path to video file

        Returns:
            Path to extracted audio file
        """
        try:
            # Create temporary file for audio
            temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            temp_audio_path = temp_audio.name
            temp_audio.close()

            # Use ffmpeg to extract audio
            cmd = [
                "ffmpeg",
                "-i",
                video_path,
                "-vn",  # No video
                "-acodec",
                "libmp3lame",  # MP3 codec
                "-ar",
                "44100",  # Sample rate
                "-ac",
                "2",  # Stereo
                "-b:a",
                "192k",  # Bitrate
                "-y",  # Overwrite output file
                temp_audio_path,
            ]

            subprocess.run(cmd, capture_output=True, check=True)

            return temp_audio_path

        except subprocess.CalledProcessError as e:
            raise Exception(f"Failed to extract audio track: {e}")
        except Exception as e:
            raise Exception(f"Error extracting audio track: {e}")

    async def _extract_subtitles(self, video_path: str) -> List[dict]:
        """
        Extract subtitles/captions if present

        Args:
            video_path: Path to video file

        Returns:
            List of subtitle dictionaries with start_time, end_time, text
        """
        subtitles = []

        try:
            # Create temporary file for subtitles
            temp_srt = tempfile.NamedTemporaryFile(delete=False, suffix=".srt")
            temp_srt_path = temp_srt.name
            temp_srt.close()

            # Use ffmpeg to extract subtitles
            cmd = [
                "ffmpeg",
                "-i",
                video_path,
                "-map",
                "0:s:0",  # First subtitle stream
                "-y",  # Overwrite output file
                temp_srt_path,
            ]

            result = subprocess.run(cmd, capture_output=True)

            # Check if subtitles were extracted
            if result.returncode == 0 and os.path.exists(temp_srt_path):
                # Parse SRT file
                with open(temp_srt_path, "r", encoding="utf-8") as f:
                    content = f.read()
                    subtitles = self._parse_srt(content)

                # Clean up temporary file
                os.remove(temp_srt_path)

        except Exception:
            # Subtitle extraction failed, return empty list
            pass

        return subtitles

    def _parse_srt(self, srt_content: str) -> List[dict]:
        """
        Parse SRT subtitle format

        Args:
            srt_content: SRT file content

        Returns:
            List of subtitle dictionaries
        """
        subtitles = []
        blocks = srt_content.strip().split("\n\n")

        for block in blocks:
            lines = block.strip().split("\n")
            if len(lines) < 3:
                continue

            try:
                # Parse timestamp line (format: 00:00:01,000 --> 00:00:04,000)
                timestamp_line = lines[1]
                times = timestamp_line.split(" --> ")
                if len(times) != 2:
                    continue

                start_time = self._parse_srt_timestamp(times[0])
                end_time = self._parse_srt_timestamp(times[1])

                # Get subtitle text (may span multiple lines)
                text = " ".join(lines[2:])

                subtitles.append(
                    {"start_time": start_time, "end_time": end_time, "text": text}
                )
            except Exception:
                # Skip malformed subtitle blocks
                continue

        return subtitles

    def _parse_srt_timestamp(self, timestamp: str) -> float:
        """
        Parse SRT timestamp to seconds

        Args:
            timestamp: Timestamp string (format: 00:00:01,000)

        Returns:
            Time in seconds
        """
        # Format: HH:MM:SS,mmm
        time_part, ms_part = timestamp.split(",")
        hours, minutes, seconds = map(int, time_part.split(":"))
        milliseconds = int(ms_part)

        total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000.0
        return total_seconds
