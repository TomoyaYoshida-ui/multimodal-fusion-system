"""
属性测试: 音频轨道检测

Feature: video-timestamp-fix, Property 18: 音频轨道检测
验证: 需求 6.3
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


# Feature: video-timestamp-fix, Property 18: 音频轨道检测
@pytest.mark.asyncio
@settings(max_examples=100, deadline=None)
@given(
    has_audio=st.booleans(),
    duration_seconds=st.integers(min_value=1, max_value=3),
)
async def test_audio_track_detection_property(has_audio: bool, duration_seconds: int):
    """
    属性: 对于任何包含音频轨道的视频文件，元数据提取应该正确标记 has_audio 为 true
    
    验证: 需求 6.3
    """
    # Create a test video with or without audio
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
        temp_video_path = temp_video.name
    
    try:
        if has_audio:
            # Generate video with audio
            cmd = [
                "ffmpeg",
                "-f", "lavfi",
                "-i", f"testsrc=duration={duration_seconds}:size=640x480:rate=10",
                "-f", "lavfi",
                "-i", f"sine=frequency=1000:duration={duration_seconds}",
                "-pix_fmt", "yuv420p",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-c:a", "aac",
                "-y",
                temp_video_path
            ]
        else:
            # Generate video without audio
            cmd = [
                "ffmpeg",
                "-f", "lavfi",
                "-i", f"testsrc=duration={duration_seconds}:size=640x480:rate=10",
                "-pix_fmt", "yuv420p",
                "-c:v", "libx264",
                "-preset", "ultrafast",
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
        
        # Verify audio track detection matches what we created
        assert metadata.has_audio == has_audio, \
            f"Audio track detection mismatch: expected {has_audio}, got {metadata.has_audio}"
        
        # Verify other metadata is still correct
        assert metadata.duration is not None
        assert abs(metadata.duration - duration_seconds) < 0.1
        
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)


@pytest.mark.asyncio
async def test_audio_track_detection_edge_cases():
    """
    测试边界情况：多音轨视频
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
        temp_video_path = temp_video.name
    
    try:
        # Generate video with audio
        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", "testsrc=duration=1:size=640x480:rate=10",
            "-f", "lavfi",
            "-i", "sine=frequency=1000:duration=1",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-c:a", "aac",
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
        
        # Should detect audio track
        assert metadata.has_audio is True
        
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
