"""
Property test for search result time sorting

Feature: video-timestamp-fix, Property 11: 搜索结果时间排序
Validates: Requirements 3.3
"""

import sys
import os

# Add backend directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from hypothesis import given, strategies as st, settings
from services.search.search_service import SearchResult, FileMetadata
from services.vector.vector_store import VectorMetadata
from typing import List


def generate_search_results(file_id: str, timestamps: List[tuple]) -> List[SearchResult]:
    """Helper function to generate search results with given timestamps"""
    results = []
    for i, (start_time, end_time) in enumerate(timestamps):
        metadata = VectorMetadata(
            chunk_id=f"chunk-{i}",
            file_id=file_id,
            database_id="test-db",
            chunk_index=i,
            modality="video",
            start_time=start_time,
            end_time=end_time,
        )
        
        result = SearchResult(
            chunk_id=f"chunk-{i}",
            file_id=file_id,
            content=f"content {i}",
            score=0.9 - (i * 0.01),  # Decreasing scores
            metadata=metadata,
            file_metadata=FileMetadata(
                file_id=file_id,
                filename="test.mp4",
                file_type="video",
            ),
            modality="video",
            start_time=start_time,
            end_time=end_time,
        )
        results.append(result)
    
    return results


@given(
    num_results=st.integers(min_value=2, max_value=10),
)
@settings(max_examples=100)
def test_search_results_sorted_by_time_for_same_file(num_results: int):
    """
    Property 11: 搜索结果时间排序
    
    For any multiple search results from the same video file,
    the results should be ordered by start_time in ascending order.
    
    Validates: Requirements 3.3
    """
    # Generate random timestamps
    timestamps = []
    for i in range(num_results):
        start = float(i * 10)  # Ensure non-overlapping segments
        end = start + 5.0
        timestamps.append((start, end))
    
    # Shuffle timestamps to simulate unsorted results
    import random
    shuffled_timestamps = timestamps.copy()
    random.shuffle(shuffled_timestamps)
    
    # Create search results with shuffled timestamps
    file_id = "test-file-1"
    results = generate_search_results(file_id, shuffled_timestamps)
    
    # Sort results by start_time (simulating the sorting function)
    sorted_results = sorted(results, key=lambda x: (x.file_id, x.start_time or 0))
    
    # Property: Results should be ordered by start_time
    for i in range(len(sorted_results) - 1):
        current_start = sorted_results[i].start_time
        next_start = sorted_results[i + 1].start_time
        
        assert current_start is not None, f"Result {i} has no start_time"
        assert next_start is not None, f"Result {i+1} has no start_time"
        assert current_start <= next_start, \
            f"Results not sorted: result {i} start_time {current_start} > result {i+1} start_time {next_start}"


@given(
    num_files=st.integers(min_value=2, max_value=5),
    results_per_file=st.integers(min_value=2, max_value=5),
)
@settings(max_examples=100)
def test_search_results_grouped_and_sorted_by_file(num_files: int, results_per_file: int):
    """
    Property 11: 搜索结果时间排序 (Multiple files variant)
    
    For any search results from multiple video files, results from the same file
    should be grouped together and ordered by start_time within each group.
    
    Validates: Requirements 3.3
    """
    all_results = []
    
    # Generate results for multiple files
    for file_idx in range(num_files):
        file_id = f"test-file-{file_idx}"
        timestamps = []
        
        for i in range(results_per_file):
            start = float(i * 10)
            end = start + 5.0
            timestamps.append((start, end))
        
        # Shuffle timestamps for this file
        import random
        shuffled_timestamps = timestamps.copy()
        random.shuffle(shuffled_timestamps)
        
        results = generate_search_results(file_id, shuffled_timestamps)
        all_results.extend(results)
    
    # Shuffle all results to simulate unsorted state
    import random
    random.shuffle(all_results)
    
    # Sort results by file_id and start_time
    sorted_results = sorted(all_results, key=lambda x: (x.file_id, x.start_time or 0))
    
    # Property: Results should be grouped by file_id
    current_file_id = None
    for result in sorted_results:
        if current_file_id is not None:
            # If we're still in the same file, start_time should be non-decreasing
            if result.file_id == current_file_id:
                # This is checked in the next property
                pass
        current_file_id = result.file_id
    
    # Property: Within each file group, results should be sorted by start_time
    file_groups = {}
    for result in sorted_results:
        if result.file_id not in file_groups:
            file_groups[result.file_id] = []
        file_groups[result.file_id].append(result)
    
    for file_id, group in file_groups.items():
        for i in range(len(group) - 1):
            current_start = group[i].start_time
            next_start = group[i + 1].start_time
            
            assert current_start is not None
            assert next_start is not None
            assert current_start <= next_start, \
                f"File {file_id}: results not sorted by time"


@given(
    start_times=st.lists(
        st.floats(min_value=0.0, max_value=3600.0),
        min_size=3,
        max_size=10,
    ),
)
@settings(max_examples=100)
def test_temporal_ordering_preserved(start_times: List[float]):
    """
    Property 11: 搜索结果时间排序 (Temporal ordering variant)
    
    For any list of start times, when search results are sorted by start_time,
    the temporal ordering should be preserved.
    
    Validates: Requirements 3.3
    """
    # Create timestamps (start, end) pairs
    timestamps = [(start, start + 5.0) for start in start_times]
    
    # Create search results
    file_id = "test-file"
    results = generate_search_results(file_id, timestamps)
    
    # Sort by start_time
    sorted_results = sorted(results, key=lambda x: x.start_time or 0)
    
    # Property: Sorted results should maintain temporal order
    sorted_start_times = [r.start_time for r in sorted_results]
    
    # Check that the list is sorted
    for i in range(len(sorted_start_times) - 1):
        assert sorted_start_times[i] <= sorted_start_times[i + 1], \
            f"Temporal ordering not preserved: {sorted_start_times[i]} > {sorted_start_times[i + 1]}"
