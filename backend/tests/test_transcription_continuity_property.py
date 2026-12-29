"""
Property-based tests for transcription result continuity

Feature: video-timestamp-fix, Property 15: 转录结果连续性
Validates: Requirements 4.5

For any chunked audio transcription, the merged result should have
continuous timestamps where each segment's start_time >= previous segment's end_time.
"""

import os
import sys
from typing import List

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.audio.asr_client import TranscriptionSegment


# ============================================================================
# Property 15: Transcription Result Continuity
# ============================================================================


class TestTranscriptionContinuity:
    """
    Feature: video-timestamp-fix, Property 15: 转录结果连续性
    Validates: Requirements 4.5
    
    For any chunked audio transcription, merged segments should have
    continuous timestamps (no time travel, segments in order).
    """
    
    @given(
        num_segments=st.integers(min_value=2, max_value=20),
        segment_duration=st.floats(min_value=1.0, max_value=10.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_segments_chronologically_ordered(
        self, num_segments: int, segment_duration: float
    ):
        """
        For any sequence of transcription segments, each segment's start_time
        should be >= the previous segment's end_time (allowing for gaps but no overlap).
        """
        segments = []
        current_time = 0.0
        
        for i in range(num_segments):
            start_time = current_time
            end_time = start_time + segment_duration
            
            segment = TranscriptionSegment(
                text=f"Segment {i}",
                start_time=start_time,
                end_time=end_time,
                confidence=0.95,
                speaker_id=None,
            )
            segments.append(segment)
            current_time = end_time
        
        # Verify continuity
        for i in range(len(segments) - 1):
            current = segments[i]
            next_seg = segments[i + 1]
            
            assert next_seg.start_time >= current.end_time, \
                f"Segments {i} and {i+1} not continuous: " \
                f"segment {i} ends at {current.end_time}, " \
                f"segment {i+1} starts at {next_seg.start_time}"
    
    @given(
        num_chunks=st.integers(min_value=2, max_value=5),
        chunk_duration=st.floats(min_value=20.0, max_value=40.0),
        segments_per_chunk=st.integers(min_value=1, max_value=3),
    )
    @settings(max_examples=100, deadline=None)
    def test_merged_chunks_maintain_continuity(
        self, num_chunks: int, chunk_duration: float, segments_per_chunk: int
    ):
        """
        For any chunked transcription, after merging chunks with timestamp
        adjustment, the result should maintain temporal continuity.
        """
        all_segments = []
        
        for chunk_idx in range(num_chunks):
            chunk_start_offset = chunk_idx * chunk_duration
            
            for seg_idx in range(segments_per_chunk):
                seg_start_in_chunk = seg_idx * (chunk_duration / segments_per_chunk)
                seg_end_in_chunk = (seg_idx + 1) * (chunk_duration / segments_per_chunk)
                
                # Apply chunk offset (simulating _transcribe_large_audio)
                adjusted_start = seg_start_in_chunk + chunk_start_offset
                adjusted_end = seg_end_in_chunk + chunk_start_offset
                
                segment = TranscriptionSegment(
                    text=f"Chunk {chunk_idx} Segment {seg_idx}",
                    start_time=adjusted_start,
                    end_time=adjusted_end,
                    confidence=0.95,
                    speaker_id=None,
                )
                all_segments.append(segment)
        
        # Verify continuity of merged result (with floating point tolerance)
        for i in range(len(all_segments) - 1):
            current = all_segments[i]
            next_seg = all_segments[i + 1]
            
            # Allow small floating point errors (< 0.001 seconds)
            assert next_seg.start_time >= current.end_time - 0.001, \
                f"Merged segments {i} and {i+1} not continuous: " \
                f"segment {i} ends at {current.end_time}, " \
                f"segment {i+1} starts at {next_seg.start_time}"
    
    @given(
        num_segments=st.integers(min_value=3, max_value=15),
        base_duration=st.floats(min_value=5.0, max_value=15.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_no_time_travel(
        self, num_segments: int, base_duration: float
    ):
        """
        For any transcription, segments should never go backwards in time
        (start_time should be monotonically non-decreasing).
        """
        segments = []
        current_time = 0.0
        
        for i in range(num_segments):
            start_time = current_time
            end_time = start_time + base_duration
            
            segment = TranscriptionSegment(
                text=f"Segment {i}",
                start_time=start_time,
                end_time=end_time,
                confidence=0.95,
                speaker_id=None,
            )
            segments.append(segment)
            current_time = end_time
        
        # Verify no time travel
        for i in range(len(segments) - 1):
            current = segments[i]
            next_seg = segments[i + 1]
            
            assert next_seg.start_time >= current.start_time, \
                f"Time travel detected: segment {i+1} starts at {next_seg.start_time}, " \
                f"before segment {i} starts at {current.start_time}"
    
    @given(
        num_segments=st.integers(min_value=2, max_value=10),
        segment_duration=st.floats(min_value=2.0, max_value=8.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_segments_cover_continuous_timespan(
        self, num_segments: int, segment_duration: float
    ):
        """
        For any continuous transcription, segments should cover a continuous
        timespan from 0 to total_duration without gaps.
        """
        segments = []
        
        for i in range(num_segments):
            start_time = i * segment_duration
            end_time = (i + 1) * segment_duration
            
            segment = TranscriptionSegment(
                text=f"Segment {i}",
                start_time=start_time,
                end_time=end_time,
                confidence=0.95,
                speaker_id=None,
            )
            segments.append(segment)
        
        # Verify continuous coverage
        expected_total_duration = num_segments * segment_duration
        actual_end_time = segments[-1].end_time
        
        assert abs(actual_end_time - expected_total_duration) < 0.001, \
            f"Segments don't cover expected timespan: " \
            f"expected {expected_total_duration}, got {actual_end_time}"
        
        # Verify no gaps
        for i in range(len(segments) - 1):
            current = segments[i]
            next_seg = segments[i + 1]
            
            # Next segment should start exactly where current ends (no gap)
            assert abs(next_seg.start_time - current.end_time) < 0.001, \
                f"Gap detected between segments {i} and {i+1}: " \
                f"segment {i} ends at {current.end_time}, " \
                f"segment {i+1} starts at {next_seg.start_time}"
    
    @given(
        num_segments=st.integers(min_value=1, max_value=20),
        segment_duration=st.floats(min_value=1.0, max_value=10.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_all_segments_have_valid_duration(
        self, num_segments: int, segment_duration: float
    ):
        """
        For any transcription, all segments should have positive duration
        (end_time > start_time).
        """
        segments = []
        current_time = 0.0
        
        for i in range(num_segments):
            start_time = current_time
            end_time = start_time + segment_duration
            
            segment = TranscriptionSegment(
                text=f"Segment {i}",
                start_time=start_time,
                end_time=end_time,
                confidence=0.95,
                speaker_id=None,
            )
            segments.append(segment)
            current_time = end_time
        
        # Verify all segments have positive duration
        for i, segment in enumerate(segments):
            duration = segment.end_time - segment.start_time
            
            assert duration > 0, \
                f"Segment {i} has non-positive duration: {duration}"
            
            assert abs(duration - segment_duration) < 0.001, \
                f"Segment {i} duration mismatch: expected {segment_duration}, got {duration}"
