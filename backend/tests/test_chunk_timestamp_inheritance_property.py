"""
属性测试: Chunk 时间戳继承

Feature: video-timestamp-fix, Property 5: Chunk 时间戳继承
验证: 需求 1.5, 2.3
"""

import pytest
from hypothesis import given, strategies as st, assume

from backend.utils.timestamp_utils import TimestampValidator


# Feature: video-timestamp-fix, Property 5: Chunk 时间戳继承
@given(
    segment_start=st.integers(min_value=0, max_value=100000),
    segment_duration=st.integers(min_value=100, max_value=10000),
    chunk_start_offset=st.integers(min_value=0, max_value=10000),
    chunk_duration=st.integers(min_value=10, max_value=5000)
)
def test_chunk_timestamp_inheritance_property(
    segment_start: int,
    segment_duration: int,
    chunk_start_offset: int,
    chunk_duration: int
):
    """
    属性: 对于任何从 Temporal_Segment 创建的 Chunk，
    Chunk 的 start_time 和 end_time 应该在 Segment 的时间范围内
    
    验证: 需求 1.5, 2.3
    """
    # 构建有效的 segment 时间戳
    segment_end = segment_start + segment_duration
    
    # 构建 chunk 时间戳
    chunk_start = segment_start + chunk_start_offset
    chunk_end = chunk_start + chunk_duration
    
    # 检查 chunk 是否在 segment 范围内
    chunk_within_segment = (
        chunk_start >= segment_start and
        chunk_end <= segment_end
    )
    
    if chunk_within_segment:
        # 如果 chunk 在 segment 范围内，验证应该通过
        assert TimestampValidator.validate_chunk_timestamps(
            chunk_start, chunk_end, segment_start, segment_end
        ) is True
    else:
        # 如果 chunk 不在 segment 范围内，验证应该失败
        with pytest.raises(ValueError) as exc_info:
            TimestampValidator.validate_chunk_timestamps(
                chunk_start, chunk_end, segment_start, segment_end
            )
        
        # 验证错误消息包含相关信息
        error_msg = str(exc_info.value)
        assert ("before segment_start_ms" in error_msg or 
                "after segment_end_ms" in error_msg)


@given(
    segment_start=st.integers(min_value=0, max_value=100000),
    segment_duration=st.integers(min_value=1000, max_value=10000),
    chunk_offset=st.integers(min_value=0, max_value=10000),
    chunk_duration=st.integers(min_value=100, max_value=5000)
)
def test_chunk_within_segment_bounds_property(
    segment_start: int,
    segment_duration: int,
    chunk_offset: int,
    chunk_duration: int
):
    """
    属性: 对于任何在 Segment 内创建的 Chunk，
    其时间戳应该正确继承并保持在 Segment 的边界内
    
    验证: 需求 1.5, 2.3
    """
    segment_end = segment_start + segment_duration
    chunk_start = segment_start + chunk_offset
    chunk_end = chunk_start + chunk_duration
    
    # 如果 chunk 完全在 segment 内
    if chunk_end <= segment_end:
        # 验证应该通过
        assert TimestampValidator.validate_chunk_timestamps(
            chunk_start, chunk_end, segment_start, segment_end
        ) is True
    else:
        # 如果 chunk 超出 segment 边界，验证应该失败
        with pytest.raises(ValueError) as exc_info:
            TimestampValidator.validate_chunk_timestamps(
                chunk_start, chunk_end, segment_start, segment_end
            )
        
        assert "after segment_end_ms" in str(exc_info.value)
