"""
属性测试: 时间戳格式化

Feature: video-timestamp-fix, Property 9: 时间戳格式化
验证: 需求 3.1, 5.3
"""

import re
import pytest
from hypothesis import given, strategies as st

from backend.utils.timestamp_utils import TimestampFormatter


# Feature: video-timestamp-fix, Property 9: 时间戳格式化
@given(milliseconds=st.integers(min_value=0, max_value=86400000))  # 0 to 24 hours
def test_timestamp_formatting_property(milliseconds: int):
    """
    属性: 对于任何毫秒时间戳，格式化函数应该返回正确的时间字符串格式（HH:MM:SS 或 MM:SS）
    
    验证: 需求 3.1, 5.3
    """
    formatted = TimestampFormatter.format_timestamp(milliseconds)
    
    # 验证格式是否正确
    total_seconds = milliseconds // 1000
    hours = total_seconds // 3600
    
    if hours > 0:
        # 应该是 HH:MM:SS 格式
        assert re.match(r'^\d{2}:\d{2}:\d{2}$', formatted), f"Expected HH:MM:SS format, got {formatted}"
        
        # 验证值的正确性
        parts = formatted.split(':')
        assert int(parts[0]) == hours
        assert int(parts[1]) == (total_seconds % 3600) // 60
        assert int(parts[2]) == total_seconds % 60
    else:
        # 应该是 MM:SS 格式
        assert re.match(r'^\d{2}:\d{2}$', formatted), f"Expected MM:SS format, got {formatted}"
        
        # 验证值的正确性
        parts = formatted.split(':')
        assert int(parts[0]) == (total_seconds % 3600) // 60
        assert int(parts[1]) == total_seconds % 60


@given(
    start_ms=st.integers(min_value=0, max_value=86400000),
    end_ms=st.integers(min_value=0, max_value=86400000)
)
def test_time_range_formatting_property(start_ms: int, end_ms: int):
    """
    属性: 对于任何时间范围，格式化函数应该返回 "开始时间 - 结束时间" 格式的字符串
    
    验证: 需求 3.1, 5.3
    """
    if start_ms > end_ms:
        start_ms, end_ms = end_ms, start_ms
    
    formatted_range = TimestampFormatter.format_time_range(start_ms, end_ms)
    
    # 验证格式包含 " - " 分隔符
    assert " - " in formatted_range, f"Expected ' - ' separator in {formatted_range}"
    
    # 验证两个时间戳都被正确格式化
    start_str, end_str = formatted_range.split(" - ")
    
    # 验证开始时间格式
    assert re.match(r'^\d{2}:\d{2}(:\d{2})?$', start_str), f"Invalid start time format: {start_str}"
    
    # 验证结束时间格式
    assert re.match(r'^\d{2}:\d{2}(:\d{2})?$', end_str), f"Invalid end time format: {end_str}"
