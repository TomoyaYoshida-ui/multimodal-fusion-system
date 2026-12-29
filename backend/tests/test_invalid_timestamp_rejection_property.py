"""
属性测试: 无效时间戳拒绝

Feature: video-timestamp-fix, Property 8: 无效时间戳拒绝
验证: 需求 2.4, 7.1
"""

import pytest
from hypothesis import given, strategies as st

from backend.utils.timestamp_utils import TimestampValidator


# Feature: video-timestamp-fix, Property 8: 无效时间戳拒绝
@given(
    start_time=st.integers(min_value=-10000, max_value=100000),
    end_time=st.integers(min_value=-10000, max_value=100000)
)
def test_invalid_timestamp_rejection_property(start_time: int, end_time: int):
    """
    属性: 对于任何无效的时间戳（start_time >= end_time 或超出文件时长），
    系统应该拒绝创建 Temporal_Segment 并记录错误
    
    验证: 需求 2.4, 7.1
    """
    # 检查时间戳是否有效
    is_valid = start_time >= 0 and end_time >= 0 and start_time < end_time
    
    if is_valid:
        # 有效的时间戳应该通过验证
        assert TimestampValidator.validate_segment_timestamps(start_time, end_time) is True
    else:
        # 无效的时间戳应该抛出 ValueError
        with pytest.raises(ValueError) as exc_info:
            TimestampValidator.validate_segment_timestamps(start_time, end_time)
        
        error_msg = str(exc_info.value)
        
        # 验证错误消息包含相关信息
        if start_time < 0:
            assert "must be non-negative" in error_msg
        elif end_time < 0:
            assert "must be non-negative" in error_msg
        elif start_time >= end_time:
            assert "must be less than" in error_msg


@given(
    start_time=st.integers(min_value=0, max_value=100000),
    end_time=st.integers(min_value=0, max_value=100000),
    file_duration=st.integers(min_value=0, max_value=100000)
)
def test_timestamp_exceeding_duration_rejection_property(
    start_time: int,
    end_time: int,
    file_duration: int
):
    """
    属性: 对于任何超出文件时长的时间戳，系统应该拒绝并抛出错误
    
    验证: 需求 2.4, 7.1
    """
    # 检查时间戳是否有效
    is_valid = start_time < end_time and end_time <= file_duration
    
    if is_valid:
        # 有效的时间戳应该通过验证
        assert TimestampValidator.validate_segment_timestamps(
            start_time, end_time, file_duration
        ) is True
    else:
        # 无效的时间戳应该抛出 ValueError
        with pytest.raises(ValueError) as exc_info:
            TimestampValidator.validate_segment_timestamps(
                start_time, end_time, file_duration
            )
        
        error_msg = str(exc_info.value)
        
        # 验证错误消息包含相关信息
        if start_time >= end_time:
            assert "must be less than" in error_msg
        elif end_time > file_duration:
            assert "exceeds file duration" in error_msg


@given(
    chunk_start=st.integers(min_value=-1000, max_value=100000),
    chunk_end=st.integers(min_value=-1000, max_value=100000),
    segment_start=st.integers(min_value=0, max_value=100000),
    segment_end=st.integers(min_value=0, max_value=100000)
)
def test_invalid_chunk_timestamp_rejection_property(
    chunk_start: int,
    chunk_end: int,
    segment_start: int,
    segment_end: int
):
    """
    属性: 对于任何无效的 Chunk 时间戳，系统应该拒绝并抛出错误
    
    验证: 需求 2.4, 7.1
    """
    # 首先确保 segment 时间戳有效
    if segment_start >= segment_end:
        return  # 跳过无效的 segment
    
    # 检查 chunk 时间戳是否有效
    is_valid = (
        chunk_start >= 0 and
        chunk_end >= 0 and
        chunk_start < chunk_end and
        chunk_start >= segment_start and
        chunk_end <= segment_end
    )
    
    if is_valid:
        # 有效的时间戳应该通过验证
        assert TimestampValidator.validate_chunk_timestamps(
            chunk_start, chunk_end, segment_start, segment_end
        ) is True
    else:
        # 无效的时间戳应该抛出 ValueError
        with pytest.raises(ValueError) as exc_info:
            TimestampValidator.validate_chunk_timestamps(
                chunk_start, chunk_end, segment_start, segment_end
            )
        
        # 验证错误消息存在
        assert len(str(exc_info.value)) > 0
