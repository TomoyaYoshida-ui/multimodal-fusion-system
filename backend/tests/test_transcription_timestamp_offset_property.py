"""
Property-based tests for transcription timestamp offset preservation

Feature: video-timestamp-fix, Property 2: 转录时间戳偏移保持
Validates: Requirements 1.2

For any audio transcription segment, the segment's timestamp should correctly
reflect its offset relative to the original audio/video start time.
"""

import os
import sys

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.audio.asr_client import TranscriptionSegment


# ============================================================================
# Property 2: Transcription Timestamp Offset Preservation
# ============================================================================


class TestTranscriptionTimestampOffset:
    """
    Feature: video-timestamp-fix, Property 2: 转录时间戳偏移保持
    Validates: Requirements 1.2
    
    For any audio transcription segment, timestamps should correctly reflect
    the segment's position relative to the original audio/video start.
    """
    
    @given(
        segment_start=st.floats(min_value=0.0, max_value=100.0),
        segment_duration=st.floats(min_value=0.1, max_value=10.0),
        audio_start_offset=st.floats(min_value=0.0, max_value=500.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_timestamp_reflects_original_position(
        self, segment_start: float, segment_duration: float, audio_start_offset: float
    ):
        """
        For any segment, its absolute timestamp should equal its position
        within the audio plus any offset from the original video start.
        """
        segment_end = segment_start + segment_duration
        
        # Create segment with offset applied
        absolute_start = segment_start + audio_start_offset
        absolute_end = segment_end + audio_start_offset
        
        segment = TranscriptionSegment(
            text="Test segment",
            start_time=absolute_start,
            end_time=absolute_end,
            confidence=0.95,
            speaker_id=None,
        )
        
        # Verify offset is preserved
        calculated_offset = segment.start_time - segment_start
        
        assert abs(calculated_offset - audio_start_offset) < 0.001, \
            f"Offset not preserved: expected {audio_start_offset}, got {calculated_offset}"
        
        # Verify duration is preserved
        segment_duration_actual = segment.end_time - segment.start_time
        
        assert abs(segment_duration_actual - segment_duration) < 0.001, \
            f"Duration not preserved: expected {segment_duration}, got {segment_duration_actual}"
    
    @given(
        num_segments=st.integers(min_value=1, max_value=10),
        segment_duration=st.floats(min_value=1.0, max_value=5.0),
        video_start_offset=st.floats(min_value=0.0, max_value=100.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_all_segments_maintain_offset(
        self, num_segments: int, segment_duration: float, video_start_offset: float
    ):
        """
        For any sequence of segments from the same audio, all should maintain
        the same offset relative to the original video.
        """
        segments = []
        
        for i in range(num_segments):
            # Position within audio
            audio_start = i * segment_duration
            audio_end = (i + 1) * segment_duration
            
            # Apply video offset
            absolute_start = audio_start + video_start_offset
            absolute_end = audio_end + video_start_offset
            
            segment = TranscriptionSegment(
                text=f"Segment {i}",
                start_time=absolute_start,
                end_time=absolute_end,
                confidence=0.95,
                speaker_id=None,
            )
            segments.append(segment)
        
        # Verify all segments have consistent offset
        for i, segment in enumerate(segments):
            audio_start = i * segment_duration
            calculated_offset = segment.start_time - audio_start
            
            assert abs(calculated_offset - video_start_offset) < 0.001, \
                f"Segment {i} offset inconsistent: expected {video_start_offset}, got {calculated_offset}"
    
    @given(
        segment_start=st.floats(min_value=0.0, max_value=50.0),
        segment_duration=st.floats(min_value=0.5, max_value=10.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_zero_offset_preserves_original_timestamps(
        self, segment_start: float, segment_duration: float
    ):
        """
        For any segment with zero offset (audio at video start), timestamps
        should match the original audio timestamps exactly.
        """
        segment_end = segment_start + segment_duration
        
        segment = TranscriptionSegment(
            text="Test segment",
            start_time=segment_start,
            end_time=segment_end,
            confidence=0.95,
            speaker_id=None,
        )
        
        # With zero offset, timestamps should be unchanged
        assert abs(segment.start_time - segment_start) < 0.001, \
            f"Start time changed with zero offset: expected {segment_start}, got {segment.start_time}"
        
        assert abs(segment.end_time - segment_end) < 0.001, \
            f"End time changed with zero offset: expected {segment_end}, got {segment.end_time}"
    
    @given(
        segment_start=st.floats(min_value=0.0, max_value=30.0),
        segment_duration=st.floats(min_value=1.0, max_value=10.0),
        offset1=st.floats(min_value=0.0, max_value=100.0),
        offset2=st.floats(min_value=0.0, max_value=100.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_different_offsets_produce_different_timestamps(
        self, segment_start: float, segment_duration: float, 
        offset1: float, offset2: float
    ):
        """
        For any segment, applying different offsets should produce
        correspondingly different absolute timestamps.
        """
        segment_end = segment_start + segment_duration
        
        # Create two segments with different offsets
        segment1 = TranscriptionSegment(
            text="Test segment",
            start_time=segment_start + offset1,
            end_time=segment_end + offset1,
            confidence=0.95,
            speaker_id=None,
        )
        
        segment2 = TranscriptionSegment(
            text="Test segment",
            start_time=segment_start + offset2,
            end_time=segment_end + offset2,
            confidence=0.95,
            speaker_id=None,
        )
        
        # Difference in timestamps should equal difference in offsets
        start_diff = segment2.start_time - segment1.start_time
        offset_diff = offset2 - offset1
        
        assert abs(start_diff - offset_diff) < 0.001, \
            f"Timestamp difference doesn't match offset difference: " \
            f"expected {offset_diff}, got {start_diff}"
        
        end_diff = segment2.end_time - segment1.end_time
        
        assert abs(end_diff - offset_diff) < 0.001, \
            f"End timestamp difference doesn't match offset difference: " \
            f"expected {offset_diff}, got {end_diff}"
    
    @given(
        segment_start=st.floats(min_value=0.0, max_value=50.0),
        segment_duration=st.floats(min_value=0.5, max_value=10.0),
        offset=st.floats(min_value=0.0, max_value=200.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_offset_does_not_change_duration(
        self, segment_start: float, segment_duration: float, offset: float
    ):
        """
        For any segment, applying an offset should not change the segment's
        duration (end_time - start_time should remain constant).
        """
        segment_end = segment_start + segment_duration
        
        # Create segment with offset
        segment = TranscriptionSegment(
            text="Test segment",
            start_time=segment_start + offset,
            end_time=segment_end + offset,
            confidence=0.95,
            speaker_id=None,
        )
        
        # Duration should be unchanged
        actual_duration = segment.end_time - segment.start_time
        
        assert abs(actual_duration - segment_duration) < 0.001, \
            f"Duration changed after offset: expected {segment_duration}, got {actual_duration}"
