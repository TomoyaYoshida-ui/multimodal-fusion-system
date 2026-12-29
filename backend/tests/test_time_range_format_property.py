"""
Property test for time range formatting

Feature: video-timestamp-fix, Property 12: 时间范围格式
Validates: Requirements 3.4
"""

import sys
import os

# Add backend directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from hypothesis import given, strategies as st, settings
from utils.timestamp_utils import TimestampFormatter
import re


@given(
    start_ms=st.integers(min_value=0, max_value=3600000),
    end_ms=st.integers(min_value=0, max_value=3600000),
)
@settings(max_examples=100)
def test_time_range_format(start_ms: int, end_ms: int):
    """
    Property 12: 时间范围格式
    
    For any time range, the formatting function should return a string
    in the format "start_time - end_time".
    
    Validates: Requirements 3.4
    """
    # Ensure start_ms <= end_ms
    if start_ms > end_ms:
        start_ms, end_ms = end_ms, start_ms
    
    # Format the time range
    formatted = TimestampFormatter.format_time_range(start_ms, end_ms)
    
    # Property: The result should contain " - " separator
    assert " - " in formatted, \
        f"Formatted time range '{formatted}' does not contain ' - ' separator"
    
    # Property: The result should have two time components
    parts = formatted.split(" - ")
    assert len(parts) == 2, \
        f"Formatted time range '{formatted}' does not have exactly 2 parts"
    
    start_str, end_str = parts
    
    # Property: Each part should be a valid time format (MM:SS or HH:MM:SS)
    time_pattern = re.compile(r'^(\d{2}:\d{2}:\d{2}|\d{2}:\d{2})$')
    assert time_pattern.match(start_str), \
        f"Start time '{start_str}' is not in valid format (MM:SS or HH:MM:SS)"
    assert time_pattern.match(end_str), \
        f"End time '{end_str}' is not in valid format (MM:SS or HH:MM:SS)"


@given(
    start_seconds=st.integers(min_value=0, max_value=3600),
    duration=st.integers(min_value=1, max_value=300),
)
@settings(max_examples=100)
def test_time_range_format_consistency(start_seconds: int, duration: int):
    """
    Property 12: 时间范围格式 (Consistency variant)
    
    For any time range, formatting should be consistent with individual
    timestamp formatting.
    
    Validates: Requirements 3.4
    """
    start_ms = start_seconds * 1000
    end_ms = (start_seconds + duration) * 1000
    
    # Format the time range
    range_formatted = TimestampFormatter.format_time_range(start_ms, end_ms)
    
    # Format individual timestamps
    start_formatted = TimestampFormatter.format_timestamp(start_ms)
    end_formatted = TimestampFormatter.format_timestamp(end_ms)
    
    # Property: Range format should match individual formats
    expected = f"{start_formatted} - {end_formatted}"
    assert range_formatted == expected, \
        f"Range format '{range_formatted}' does not match expected '{expected}'"


@given(
    milliseconds=st.integers(min_value=0, max_value=86400000),  # Up to 24 hours
)
@settings(max_examples=100)
def test_timestamp_format_structure(milliseconds: int):
    """
    Property 12: 时间范围格式 (Timestamp format variant)
    
    For any timestamp, the formatted string should follow the correct
    structure (HH:MM:SS for >= 1 hour, MM:SS for < 1 hour).
    
    Validates: Requirements 3.4
    """
    formatted = TimestampFormatter.format_timestamp(milliseconds)
    
    total_seconds = milliseconds // 1000
    hours = total_seconds // 3600
    
    # Property: Format should match expected structure based on duration
    if hours > 0:
        # Should be HH:MM:SS format
        pattern = re.compile(r'^\d{2}:\d{2}:\d{2}$')
        assert pattern.match(formatted), \
            f"Timestamp '{formatted}' for {hours}h should be in HH:MM:SS format"
        
        # Verify the components
        parts = formatted.split(':')
        assert len(parts) == 3, f"HH:MM:SS format should have 3 parts"
        h, m, s = map(int, parts)
        assert h == hours, f"Hours mismatch: expected {hours}, got {h}"
    else:
        # Should be MM:SS format
        pattern = re.compile(r'^\d{2}:\d{2}$')
        assert pattern.match(formatted), \
            f"Timestamp '{formatted}' for < 1h should be in MM:SS format"
        
        # Verify the components
        parts = formatted.split(':')
        assert len(parts) == 2, f"MM:SS format should have 2 parts"


@given(
    start_ms=st.integers(min_value=0, max_value=3600000),
    end_ms=st.integers(min_value=0, max_value=3600000),
)
@settings(max_examples=100)
def test_time_range_format_roundtrip_parseable(start_ms: int, end_ms: int):
    """
    Property 12: 时间范围格式 (Parseability variant)
    
    For any time range, the formatted string should be human-readable
    and contain valid time components.
    
    Validates: Requirements 3.4
    """
    # Ensure start_ms <= end_ms
    if start_ms > end_ms:
        start_ms, end_ms = end_ms, start_ms
    
    # Format the time range
    formatted = TimestampFormatter.format_time_range(start_ms, end_ms)
    
    # Property: Should be able to extract time components
    parts = formatted.split(" - ")
    assert len(parts) == 2
    
    start_str, end_str = parts
    
    # Parse start time
    start_components = start_str.split(':')
    assert all(c.isdigit() for c in start_components), \
        f"Start time components should be numeric: {start_components}"
    
    # Parse end time
    end_components = end_str.split(':')
    assert all(c.isdigit() for c in end_components), \
        f"End time components should be numeric: {end_components}"
    
    # Property: Time components should be in valid ranges
    if len(start_components) == 3:  # HH:MM:SS
        h, m, s = map(int, start_components)
        assert 0 <= h <= 23, f"Hours should be 0-23, got {h}"
        assert 0 <= m <= 59, f"Minutes should be 0-59, got {m}"
        assert 0 <= s <= 59, f"Seconds should be 0-59, got {s}"
    elif len(start_components) == 2:  # MM:SS
        m, s = map(int, start_components)
        assert 0 <= m <= 59, f"Minutes should be 0-59, got {m}"
        assert 0 <= s <= 59, f"Seconds should be 0-59, got {s}"
