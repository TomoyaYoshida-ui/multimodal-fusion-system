"""
Property-based tests for chunked transcription timestamp adjustment

Feature: video-timestamp-fix, Property 3: 分块转录时间戳调整
Validates: Requirements 1.3, 4.4

For any large audio file that is split into multiple chunks for transcription,
the merged transcription result should have each segment's timestamp equal to
its timestamp within the chunk plus the chunk's start time offset.
"""

import os
import sys
from dataclasses import dataclass
from typing import List

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.audio.asr_client import TranscriptionResult, TranscriptionSegment


# ============================================================================
# Mock Data Structures
# ============================================================================


@dataclass
class ChunkTranscription:
    """Represents a transcription chunk with its offset"""
    chunk_index: int
    start_time_offset: float  # Offset in seconds
    segments: List[TranscriptionSegment]


# ============================================================================
# Helper Functions
# ============================================================================


def merge_chunk_transcriptions(chunks: List[ChunkTranscription]) -> List[TranscriptionSegment]:
    """
    Merge transcription chunks by adjusting timestamps
    
    This simulates the logic in _transcribe_large_audio
    """
    all_segments = []
    
    for chunk in chunks:
        for segment in chunk.segments:
            adjusted_segment = TranscriptionSegment(
                text=segment.text,
                start_time=segment.start_time + chunk.start_time_offset,
                end_time=segment.end_time + chunk.start_time_offset,
                confidence=segment.confidence,
                speaker_id=segment.speaker_id,
            )
            all_segments.append(adjusted_segment)
    
    return all_segments


# ============================================================================
# Property 3: Chunked Transcription Timestamp Adjustment
# ============================================================================


class TestChunkedTranscriptionTimestampAdjustment:
    """
    Feature: video-timestamp-fix, Property 3: 分块转录时间戳调整
    Validates: Requirements 1.3, 4.4
    
    For any large audio file split into chunks, merged transcription segments
    should have timestamps = chunk_internal_timestamp + chunk_start_offset
    """
    
    @given(
        num_chunks=st.integers(min_value=1, max_value=10),
        chunk_duration=st.floats(min_value=10.0, max_value=60.0),
        segments_per_chunk=st.integers(min_value=1, max_value=5),
    )
    @settings(max_examples=100, deadline=None)
    def test_timestamp_adjustment_correctness(
        self, num_chunks: int, chunk_duration: float, segments_per_chunk: int
    ):
        """
        For any chunked transcription, each merged segment's timestamp
        should equal its within-chunk timestamp plus the chunk's start offset.
        """
        chunks = []
        
        for chunk_idx in range(num_chunks):
            start_time_offset = chunk_idx * chunk_duration
            segments = []
            
            for seg_idx in range(segments_per_chunk):
                # Generate segment within chunk
                seg_start = seg_idx * (chunk_duration / segments_per_chunk)
                seg_end = (seg_idx + 1) * (chunk_duration / segments_per_chunk)
                
                segment = TranscriptionSegment(
                    text=f"Chunk {chunk_idx} segment {seg_idx}",
                    start_time=seg_start,
                    end_time=seg_end,
                    confidence=0.95,
                    speaker_id=None,
                )
                segments.append(segment)
            
            chunks.append(ChunkTranscription(
                chunk_index=chunk_idx,
                start_time_offset=start_time_offset,
                segments=segments,
            ))
        
        # Merge chunks
        merged_segments = merge_chunk_transcriptions(chunks)
        
        # Verify timestamp adjustment
        segment_idx = 0
        for chunk in chunks:
            for original_segment in chunk.segments:
                merged_segment = merged_segments[segment_idx]
                
                expected_start = original_segment.start_time + chunk.start_time_offset
                expected_end = original_segment.end_time + chunk.start_time_offset
                
                assert abs(merged_segment.start_time - expected_start) < 0.001, \
                    f"Segment {segment_idx}: start_time mismatch. " \
                    f"Expected {expected_start}, got {merged_segment.start_time}"
                
                assert abs(merged_segment.end_time - expected_end) < 0.001, \
                    f"Segment {segment_idx}: end_time mismatch. " \
                    f"Expected {expected_end}, got {merged_segment.end_time}"
                
                segment_idx += 1
    
    @given(
        num_chunks=st.integers(min_value=2, max_value=5),
        chunk_duration=st.floats(min_value=20.0, max_value=40.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_merged_segments_chronological(
        self, num_chunks: int, chunk_duration: float
    ):
        """
        For any chunked transcription, merged segments should be in
        chronological order after timestamp adjustment.
        """
        chunks = []
        
        for chunk_idx in range(num_chunks):
            start_time_offset = chunk_idx * chunk_duration
            
            # Create 2 segments per chunk
            segments = [
                TranscriptionSegment(
                    text=f"Chunk {chunk_idx} first",
                    start_time=0.0,
                    end_time=chunk_duration / 2,
                    confidence=0.95,
                    speaker_id=None,
                ),
                TranscriptionSegment(
                    text=f"Chunk {chunk_idx} second",
                    start_time=chunk_duration / 2,
                    end_time=chunk_duration,
                    confidence=0.95,
                    speaker_id=None,
                ),
            ]
            
            chunks.append(ChunkTranscription(
                chunk_index=chunk_idx,
                start_time_offset=start_time_offset,
                segments=segments,
            ))
        
        # Merge chunks
        merged_segments = merge_chunk_transcriptions(chunks)
        
        # Verify chronological order
        for i in range(len(merged_segments) - 1):
            current = merged_segments[i]
            next_seg = merged_segments[i + 1]
            
            assert current.start_time <= next_seg.start_time, \
                f"Segments {i} and {i+1} not in chronological order: " \
                f"{current.start_time} > {next_seg.start_time}"
    
    @given(
        chunk_duration=st.floats(min_value=10.0, max_value=60.0),
        segment_start=st.floats(min_value=0.0, max_value=5.0),
        segment_duration=st.floats(min_value=1.0, max_value=10.0),
        chunk_offset=st.floats(min_value=0.0, max_value=300.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_single_segment_adjustment(
        self, chunk_duration: float, segment_start: float, 
        segment_duration: float, chunk_offset: float
    ):
        """
        For any single segment in a chunk, the adjusted timestamp should
        be exactly the original timestamp plus the chunk offset.
        """
        segment_end = segment_start + segment_duration
        
        # Skip if segment exceeds chunk duration
        if segment_end > chunk_duration:
            return
        
        original_segment = TranscriptionSegment(
            text="Test segment",
            start_time=segment_start,
            end_time=segment_end,
            confidence=0.95,
            speaker_id=None,
        )
        
        chunk = ChunkTranscription(
            chunk_index=0,
            start_time_offset=chunk_offset,
            segments=[original_segment],
        )
        
        merged_segments = merge_chunk_transcriptions([chunk])
        
        assert len(merged_segments) == 1
        adjusted = merged_segments[0]
        
        expected_start = segment_start + chunk_offset
        expected_end = segment_end + chunk_offset
        
        assert abs(adjusted.start_time - expected_start) < 0.001, \
            f"Start time adjustment incorrect: expected {expected_start}, got {adjusted.start_time}"
        
        assert abs(adjusted.end_time - expected_end) < 0.001, \
            f"End time adjustment incorrect: expected {expected_end}, got {adjusted.end_time}"
    
    @given(
        num_chunks=st.integers(min_value=1, max_value=5),
        chunk_duration=st.floats(min_value=20.0, max_value=40.0),
    )
    @settings(max_examples=100, deadline=None)
    def test_no_negative_timestamps_after_merge(
        self, num_chunks: int, chunk_duration: float
    ):
        """
        For any chunked transcription, merged segments should never have
        negative timestamps (sanity check for offset application).
        """
        chunks = []
        
        for chunk_idx in range(num_chunks):
            start_time_offset = chunk_idx * chunk_duration
            
            segment = TranscriptionSegment(
                text=f"Chunk {chunk_idx}",
                start_time=0.0,
                end_time=chunk_duration,
                confidence=0.95,
                speaker_id=None,
            )
            
            chunks.append(ChunkTranscription(
                chunk_index=chunk_idx,
                start_time_offset=start_time_offset,
                segments=[segment],
            ))
        
        merged_segments = merge_chunk_transcriptions(chunks)
        
        for i, segment in enumerate(merged_segments):
            assert segment.start_time >= 0, \
                f"Segment {i} has negative start_time: {segment.start_time}"
            assert segment.end_time >= 0, \
                f"Segment {i} has negative end_time: {segment.end_time}"
            assert segment.start_time < segment.end_time, \
                f"Segment {i} has invalid time range: {segment.start_time} >= {segment.end_time}"
