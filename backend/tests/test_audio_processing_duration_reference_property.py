"""
属性测试: 音频处理时长参考

Feature: video-timestamp-fix, Property 19: 音频处理时长参考
验证: 需求 6.4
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


# Feature: video-timestamp-fix, Property 19: 音频处理时长参考
@pytest.mark.asyncio
@settings(max_examples=100, deadline=None)
@given(
    duration_seconds=st.integers(min_value=1, max_value=5),
)
async def test_audio_processing_duration_reference_property(duration_seconds: int):
    """
    属性: 对于任何从视频提取的音频轨道，提取的音频时长应该与视频的总时长匹配（误差在 0.2 秒以内）
    
    验证: 需求 6.4
    """
    # Create a test video with audio
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
        temp_video_path = temp_video.name
    
    try:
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
        
        result = subprocess.run(cmd, capture_output=True, timeout=60)
        
        if result.returncode != 0:
            pytest.skip(f"Failed to create test video: {result.stderr.decode()}")
        
        # Create VideoProcessor
        processor = VideoProcessor(
            vision_client=None,
            audio_processor=None,
            storage=None
        )
        
        # Extract video metadata
        video_metadata = await processor._extract_metadata(temp_video_path)
        
        # Verify video has audio
        if not video_metadata.has_audio:
            pytest.skip("Video should have audio track")
        
        # Extract audio track
        audio_path = await processor._extract_audio_track(temp_video_path)
        
        try:
            # Get audio duration using ffprobe
            cmd = [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                audio_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            
            import json
            audio_data = json.loads(result.stdout)
            audio_duration = float(audio_data.get("format", {}).get("duration", 0))
            
            # Verify audio duration matches video duration (within 0.2 seconds)
            # This validates that the extracted audio can be used as a reference for the video duration
            assert abs(audio_duration - video_metadata.duration) < 0.2, \
                f"Audio duration ({audio_duration}s) should match video duration ({video_metadata.duration}s)"
            
            # Also verify both match the expected duration
            assert abs(video_metadata.duration - duration_seconds) < 0.2
            assert abs(audio_duration - duration_seconds) < 0.2
            
        finally:
            # Clean up extracted audio
            if os.path.exists(audio_path):
                os.remove(audio_path)
        
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)


@pytest.mark.asyncio
async def test_audio_extraction_preserves_duration():
    """
    测试音频提取保持时长准确性
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
        temp_video_path = temp_video.name
    
    try:
        # Generate 3-second video with audio
        duration = 3
        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration}:size=640x480:rate=10",
            "-f", "lavfi",
            "-i", f"sine=frequency=1000:duration={duration}",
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
        
        video_metadata = await processor._extract_metadata(temp_video_path)
        audio_path = await processor._extract_audio_track(temp_video_path)
        
        try:
            # Verify audio extraction
            assert os.path.exists(audio_path)
            assert os.path.getsize(audio_path) > 0
            
            # Get audio duration
            cmd = [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                audio_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            
            import json
            audio_data = json.loads(result.stdout)
            audio_duration = float(audio_data.get("format", {}).get("duration", 0))
            
            # Verify durations match
            assert abs(audio_duration - video_metadata.duration) < 0.2
            assert abs(audio_duration - duration) < 0.2
            
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)
        
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
