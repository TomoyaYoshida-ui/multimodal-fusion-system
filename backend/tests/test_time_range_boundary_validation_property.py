"""
属性测试: 时间范围边界验证

Feature: video-timestamp-fix, Property 7: 时间范围边界验证
验证: 需求 2.2
"""

import pytest
from hypothesis import given, strategies as st, assume

from backend.utils.timestamp_utils import TimestampValidator


# Feature: video-timestamp-fix, Property 7: 时间范围边界验证
@given(
    start_time=st.integers(min_value=0, max_value=1000000),
    end_time=st.integers(min_value=0, max_value=1000000),
    file_duration=st.integers(min_value=0, max_value=1000000)
)
def test_time_range_boundary_validation_property(start_time: int, end_time: int, file_duration: int):
    """
    属性: 对于任何属于某个文件的 Temporal_Segment 集合，
    所有片段的 end_time 不应超过文件的总时长（以毫秒为单位）
    
    验证: 需求 2.2
    """
    # 确保 start_time < end_time
    assume(start_time < end_time)
    
    if end_time <= file_duration:
        # 如果 end_time 在文件时长范围内，验证应该通过
        assert TimestampValidator.validate_segment_timestamps(
            start_time, end_time, file_duration
        ) is True
    else:
        # 如果 end_time 超过文件时长，验证应该失败
        with pytest.raises(ValueError) as exc_info:
            TimestampValidator.validate_segment_timestamps(
                start_time, end_time, file_duration
            )
        
        assert "exceeds file duration" in str(exc_info.value)


@given(
    segments_data=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=100000),  # start_time
            st.integers(min_value=0, max_value=100000)   # end_time
        ),
        min_size=1,
        max_size=10
    ),
    file_duration=st.integers(min_value=0, max_value=100000)
)
def test_segments_continuity_validation_property(segments_data, file_duration: int):
    """
    属性: 对于任何属于某个文件的多个 Temporal_Segment，
    验证它们的时间范围不超过文件的总时长
    
    验证: 需求 2.2
    """
    # 创建模拟的 segment 对象
    class MockSegment:
        def __init__(self, start_time, end_time):
            self.start_time = start_time
            self.end_time = end_time
    
    # 过滤出有效的片段（start_time < end_time）
    valid_segments_data = [(s, e) for s, e in segments_data if s < e]
    
    if not valid_segments_data:
        return  # 跳过没有有效片段的情况
    
    segments = [MockSegment(s, e) for s, e in valid_segments_data]
    
    # 检查是否所有片段都在文件时长范围内
    all_within_duration = all(seg.end_time <= file_duration for seg in segments)
    
    if all_within_duration:
        # 如果所有片段都在范围内，验证应该通过
        assert TimestampValidator.validate_segments_continuity(segments, file_duration) is True
    else:
        # 如果有片段超出范围，验证应该失败
        with pytest.raises(ValueError) as exc_info:
            TimestampValidator.validate_segments_continuity(segments, file_duration)
        
        assert "exceeds file duration" in str(exc_info.value)
