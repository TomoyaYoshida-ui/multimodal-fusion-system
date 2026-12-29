"""
Property test for search result time accuracy

Feature: video-timestamp-fix, Property 10: 搜索结果时间准确性
Validates: Requirements 3.2
"""

import sys
import os

# Add backend directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from hypothesis import given, strategies as st, settings
from services.search.search_service import SearchResult, FileMetadata
from services.vector.vector_store import VectorMetadata


@given(
    start_time=st.floats(min_value=0.0, max_value=3600.0),
    end_time=st.floats(min_value=0.0, max_value=3600.0),
)
@settings(max_examples=100)
def test_search_result_time_accuracy(start_time: float, end_time: float):
    """
    Property 10: 搜索结果时间准确性
    
    For any search result from a video file, the displayed time position
    should match the Chunk's start_time and end_time.
    
    Validates: Requirements 3.2
    """
    # Ensure start_time < end_time
    if start_time >= end_time:
        start_time, end_time = end_time, start_time
        if start_time == end_time:
            end_time = start_time + 1.0
    
    # Create a search result with temporal metadata
    metadata = VectorMetadata(
        chunk_id="test-chunk",
        file_id="test-file",
        database_id="test-db",
        chunk_index=0,
        modality="video",
        start_time=start_time,
        end_time=end_time,
    )
    
    result = SearchResult(
        chunk_id="test-chunk",
        file_id="test-file",
        content="test content",
        score=0.9,
        metadata=metadata,
        file_metadata=FileMetadata(
            file_id="test-file",
            filename="test.mp4",
            file_type="video",
        ),
        modality="video",
        start_time=start_time,
        end_time=end_time,
    )
    
    # Property: The result's start_time and end_time should match the metadata
    assert result.start_time == start_time, \
        f"Result start_time {result.start_time} does not match expected {start_time}"
    assert result.end_time == end_time, \
        f"Result end_time {result.end_time} does not match expected {end_time}"
    
    # Property: The result should be convertible to dict with temporal fields
    result_dict = result.to_dict()
    assert "start_time" in result_dict, "start_time missing from result dict"
    assert "end_time" in result_dict, "end_time missing from result dict"
    assert result_dict["start_time"] == start_time
    assert result_dict["end_time"] == end_time


@given(
    start_time=st.floats(min_value=0.0, max_value=3600.0),
    end_time=st.floats(min_value=0.0, max_value=3600.0),
)
@settings(max_examples=100)
def test_audio_search_result_time_accuracy(start_time: float, end_time: float):
    """
    Property 10: 搜索结果时间准确性 (Audio variant)
    
    For any search result from an audio file, the displayed time position
    should match the Chunk's start_time and end_time.
    
    Validates: Requirements 3.2
    """
    # Ensure start_time < end_time
    if start_time >= end_time:
        start_time, end_time = end_time, start_time
        if start_time == end_time:
            end_time = start_time + 1.0
    
    # Create a search result with temporal metadata for audio
    metadata = VectorMetadata(
        chunk_id="test-chunk",
        file_id="test-file",
        database_id="test-db",
        chunk_index=0,
        modality="audio",
        start_time=start_time,
        end_time=end_time,
    )
    
    result = SearchResult(
        chunk_id="test-chunk",
        file_id="test-file",
        content="test audio transcription",
        score=0.85,
        metadata=metadata,
        file_metadata=FileMetadata(
            file_id="test-file",
            filename="test.mp3",
            file_type="audio",
        ),
        modality="audio",
        start_time=start_time,
        end_time=end_time,
    )
    
    # Property: The result's temporal fields should be accurate
    assert result.start_time == start_time
    assert result.end_time == end_time
    assert result.modality == "audio"
    
    # Property: Audio results should include temporal metadata in dict
    result_dict = result.to_dict()
    assert result_dict["modality"] == "audio"
    assert result_dict["start_time"] == start_time
    assert result_dict["end_time"] == end_time
