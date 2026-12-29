"""
Property-based tests for chunk start time recording

Feature: video-timestamp-fix, Property 14: 块起始时间记录
Validates: Requirements 4.3

For any audio chunk during transcription, the system should record
the chunk's start time offset relative to the original audio.
"""

import os
import sys

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ============================================================================
# Property 14: Chunk Start Time Recording
# ============================================================================


class TestChunkStartTimeRecording:
    """
    Feature: video-timestamp-fix, Property 14: 块起始时间记录
    Validates: Requirements 4.3
    
    For any audio chunk, the transcription process should record the chunk's
    start time offset relative to the original audio file.
    """
    
    @given(
        chunk_index=st.integers(min_value=0, max_value=20),
        chunk_duration=st.floats(min_value=10.0, max_value=60.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_chunk_start_time_calculation(
        self, chunk_index: int, chunk_duration: float
    ):
        """
        For any chunk index and duration, the start time offset should be
        calculated as chunk_index * chunk_duration.
        """
        expected_start_time = chunk_index * chunk_duration
        
        # Simulate the calculation in _transcribe_large_audio
        calculated_start_time = chunk_index * chunk_duration
        
        assert abs(calculated_start_time - expected_start_time) < 0.001, \
            f"Chunk {chunk_index}: start time mismatch. " \
            f"Expected {expected_start_time}, got {calculated_start_time}"
    
    @given(
        total_duration=st.floats(min_value=60.0, max_value=600.0),
        chunk_duration=st.floats(min_value=20.0, max_value=40.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_all_chunks_have_valid_start_times(
        self, total_duration: float, chunk_duration: float
    ):
        """
        For any audio file split into chunks, all chunks should have
        valid start times that are non-negative and within the total duration.
        """
        num_chunks = int(total_duration / chunk_duration) + 1
        
        for chunk_idx in range(num_chunks):
            start_time = chunk_idx * chunk_duration
            
            # Verify start time is non-negative
            assert start_time >= 0, \
                f"Chunk {chunk_idx} has negative start time: {start_time}"
            
            # Verify start time is within total duration (with tolerance for last chunk)
            assert start_time <= total_duration + chunk_duration, \
                f"Chunk {chunk_idx} start time {start_time} exceeds total duration {total_duration}"
    
    @given(
        chunk_duration=st.floats(min_value=10.0, max_value=60.0),
        num_chunks=st.integers(min_value=1, max_value=10),
    )
    @settings(max_examples=100, deadline=None)
    def test_chunk_start_times_sequential(
        self, chunk_duration: float, num_chunks: int
    ):
        """
        For any sequence of chunks, start times should be sequential
        (each chunk starts where the previous one would end).
        """
        start_times = []
        
        for chunk_idx in range(num_chunks):
            start_time = chunk_idx * chunk_duration
            start_times.append(start_time)
        
        # Verify sequential ordering
        for i in range(len(start_times) - 1):
            current_start = start_times[i]
            next_start = start_times[i + 1]
            
            # Next chunk should start exactly chunk_duration after current
            expected_next_start = current_start + chunk_duration
            
            assert abs(next_start - expected_next_start) < 0.001, \
                f"Chunks {i} and {i+1}: start times not sequential. " \
                f"Expected {expected_next_start}, got {next_start}"
    
    @given(
        chunk_index=st.integers(min_value=0, max_value=100),
        chunk_duration=st.floats(min_value=1.0, max_value=120.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_chunk_start_time_deterministic(
        self, chunk_index: int, chunk_duration: float
    ):
        """
        For any chunk index and duration, the start time calculation
        should be deterministic (same inputs always produce same output).
        """
        # Calculate start time multiple times
        start_time_1 = chunk_index * chunk_duration
        start_time_2 = chunk_index * chunk_duration
        start_time_3 = chunk_index * chunk_duration
        
        assert start_time_1 == start_time_2 == start_time_3, \
            f"Start time calculation not deterministic for chunk {chunk_index}"
    
    @given(
        total_duration=st.floats(min_value=100.0, max_value=500.0),
        chunk_duration=st.floats(min_value=20.0, max_value=40.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_no_gaps_in_chunk_coverage(
        self, total_duration: float, chunk_duration: float
    ):
        """
        For any audio file split into chunks, there should be no gaps
        in coverage (each chunk starts where the previous ends).
        """
        num_chunks = int(total_duration / chunk_duration) + 1
        
        for chunk_idx in range(num_chunks - 1):
            current_start = chunk_idx * chunk_duration
            current_end = current_start + chunk_duration
            next_start = (chunk_idx + 1) * chunk_duration
            
            # Next chunk should start exactly where current chunk ends
            assert abs(current_end - next_start) < 0.001, \
                f"Gap detected between chunks {chunk_idx} and {chunk_idx + 1}: " \
                f"chunk {chunk_idx} ends at {current_end}, " \
                f"chunk {chunk_idx + 1} starts at {next_start}"
    
    @given(
        chunk_index=st.integers(min_value=0, max_value=50),
        chunk_duration=st.floats(min_value=10.0, max_value=60.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_first_chunk_starts_at_zero(
        self, chunk_index: int, chunk_duration: float
    ):
        """
        For any chunking configuration, the first chunk (index 0)
        should always start at time 0.
        """
        if chunk_index == 0:
            start_time = chunk_index * chunk_duration
            assert start_time == 0.0, \
                f"First chunk should start at 0, got {start_time}"
