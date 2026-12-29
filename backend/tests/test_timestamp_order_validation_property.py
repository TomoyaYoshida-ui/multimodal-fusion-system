"""
属性测试: 时间戳顺序验证

Feature: video-timestamp-fix, Property 6: 时间戳顺序验证
验证: 需求 2.1
"""

import pytest
from hypothesis import given, strategies as st

from backend.utils.timestamp_utils import TimestampValidator


# Feature: video-timestamp-fix, Property 6: 时间戳顺序验证
@given(
    start_time=st.integers(min_value=0, max_value=1000000),
    end_time=st.integers(min_value=0, max_value=1000000)
)
def test_timestamp_order_validation_property(start_time: int, end_time: int):
    """
    属性: 对于任何 Temporal_Segment 或 Chunk，其 start_time 必须小于 end_time
    
    验证: 需求 2.1
    """
    if start_time < end_time:
        # 有效的时间戳应该通过验证
        assert TimestampValidator.validate_segment_timestamps(start_time, end_time) is True
    else:
        # 无效的时间戳（start_time >= end_time）应该抛出 ValueError
        with pytest.raises(ValueError) as exc_info:
            TimestampValidator.validate_segment_timestamps(start_time, end_time)
        
        assert "must be less than" in str(exc_info.value)
