"""
属性测试: 视频时长提取准确性

Feature: video-timestamp-fix, Property 1: 视频时长提取准确性
验证: 需求 1.1, 6.1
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


# Feature: video-timestamp-fix, Property 1: 视频时长提取准确性
@pytest.mark.asyncio
@settings(max_examples=100, deadline=None)
@given(
    duration_seconds=st.integers(min_value=1, max_value=3),  # Short videos for reasonable test time
    width=st.sampled_from([640]),
    height=st.sampled_from([480]),
)
async def test_video_duration_extraction_accuracy_property(
    duration_seconds: int, width: int, height: int
):
    """
    属性: 对于任何视频文件，当使用 ffprobe 提取元数据时，
    提取的时长应该与视频的实际时长匹配（误差在 0.1 秒以内）
    
    验证: 需求 1.1, 6.1
    """
    # Create a test video with known duration using ffmpeg
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
        temp_video_path = temp_video.name
    
    try:
        # Generate a test video with specific duration
        # Using testsrc to generate a test pattern video
        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration_seconds}:size={width}x{height}:rate=10",  # Reduced frame rate
            "-f", "lavfi",
            "-i", f"sine=frequency=1000:duration={duration_seconds}",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264",
            "-preset", "ultrafast",  # Faster encoding
            "-c:a", "aac",
            "-y",
            temp_video_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, timeout=60)
        
        # Skip if ffmpeg fails (e.g., missing codecs)
        if result.returncode != 0:
            pytest.skip(f"Failed to create test video: {result.stderr.decode()}")
        
        # Create VideoProcessor instance (without dependencies for metadata extraction)
        processor = VideoProcessor(
            vision_client=None,
            audio_processor=None,
            storage=None
        )
        
        # Extract metadata
        metadata = await processor._extract_metadata(temp_video_path)
        
        # Verify duration accuracy (within 0.1 seconds)
        assert abs(metadata.duration - duration_seconds) < 0.1, \
            f"Duration mismatch: expected {duration_seconds}s, got {metadata.duration}s"
        
        # Verify other metadata
        assert metadata.width == width
        assert metadata.height == height
        assert metadata.resolution == f"{width}x{height}"
        assert metadata.has_audio is True  # We added audio track
        
    finally:
        # Clean up
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)


@pytest.mark.asyncio
async def test_video_duration_extraction_edge_cases():
    """
    测试边界情况：非常短的视频和没有音频的视频
    """
    # Test very short video (< 1 second)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
        temp_video_path = temp_video.name
    
    try:
        # Generate a 0.5 second video without audio
        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", "testsrc=duration=0.5:size=640x480:rate=30",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264",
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
        
        # Verify short duration
        assert abs(metadata.duration - 0.5) < 0.1
        assert metadata.has_audio is False  # No audio track
        
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
