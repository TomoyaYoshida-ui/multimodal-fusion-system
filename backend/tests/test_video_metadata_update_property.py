"""
属性测试: 视频元数据更新

Feature: video-timestamp-fix, Property 17: 视频元数据更新
验证: 需求 6.2
"""

import os
import sys
import subprocess
import tempfile
import pytest
from hypothesis import given, strategies as st, settings

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.video.video_processor import VideoProcessor


# Feature: video-timestamp-fix, Property 17: 视频元数据更新
@pytest.mark.asyncio
@settings(max_examples=100, deadline=None)
@given(
    duration_seconds=st.integers(min_value=1, max_value=3),
    width=st.sampled_from([640]),
    height=st.sampled_from([480]),
)
async def test_video_metadata_update_property(
    duration_seconds: int, width: int, height: int
):
    """
    属性: 对于任何处理完成的视频文件，提取的元数据应该包含准确的 duration 字段
    
    验证: 需求 6.2
    """
    # Create a test video
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
        temp_video_path = temp_video.name
    
    try:
        # Generate test video
        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration_seconds}:size={width}x{height}:rate=10",
            "-f", "lavfi",
            "-i", f"sine=frequency=1000:duration={duration_seconds}",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-c:a", "aac",
            "-y",
            temp_video_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, timeout=60)
        
        if result.returncode != 0:
            pytest.skip(f"Failed to create test video: {result.stderr.decode()}")
        
        # Create VideoProcessor
        processor = VideoProcessor(
            vision_client=None,
            audio_processor=None,
            storage=None
        )
        
        # Extract metadata
        metadata = await processor._extract_metadata(temp_video_path)
        
        # Verify duration is accurate (this is what would be stored in File.duration)
        assert metadata.duration is not None, "Duration should be extracted"
        assert abs(metadata.duration - duration_seconds) < 0.1, \
            f"Duration mismatch: expected {duration_seconds}s, got {metadata.duration}s"
        
        # Verify other metadata fields are populated
        assert metadata.resolution == f"{width}x{height}"
        assert metadata.width == width
        assert metadata.height == height
        assert metadata.fps is not None and metadata.fps > 0
        assert metadata.codec is not None
        assert metadata.has_audio is True  # We added audio track
        
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)


@pytest.mark.asyncio
async def test_video_metadata_update_without_audio():
    """
    测试没有音频轨道的视频元数据更新
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
        temp_video_path = temp_video.name
    
    try:
        # Generate video without audio
        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", "testsrc=duration=2:size=640x480:rate=10",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-y",
            temp_video_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        
        if result.returncode != 0:
            pytest.skip(f"Failed to create test video: {result.stderr.decode()}")
        
        processor = VideoProcessor(
            vision_client=None,
            audio_processor=None,
            storage=None
        )
        
        metadata = await processor._extract_metadata(temp_video_path)
        
        # Verify duration is extracted even without audio
        assert metadata.duration is not None
        assert abs(metadata.duration - 2.0) < 0.1
        assert metadata.has_audio is False  # No audio track
        
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)

