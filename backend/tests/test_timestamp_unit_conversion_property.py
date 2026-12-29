"""
属性测试: 时间戳单位转换

Feature: video-timestamp-fix, Property 4: 时间戳单位一致性
Feature: video-timestamp-fix, Property 16: ASR 时间戳转换
验证: 需求 1.4, 5.1, 5.2
"""

import pytest
from hypothesis import given, strategies as st

from backend.utils.timestamp_utils import TimestampFormatter


# Feature: video-timestamp-fix, Property 4: 时间戳单位一致性
# Feature: video-timestamp-fix, Property 16: ASR 时间戳转换
@given(seconds=st.floats(min_value=0.0, max_value=86400.0, allow_nan=False, allow_infinity=False))
def test_seconds_to_milliseconds_conversion_property(seconds: float):
    """
    属性: 对于任何 ASR 客户端返回的转录片段（时间戳以秒为单位），
    系统应该将其转换为毫秒后再存储到数据库
    
    验证: 需求 1.4, 5.1, 5.2
    """
    milliseconds = TimestampFormatter.seconds_to_milliseconds(seconds)
    
    # 验证转换结果是整数
    assert isinstance(milliseconds, int), f"Expected int, got {type(milliseconds)}"
    
    # 验证转换的正确性（使用 round 而不是 int 截断）
    expected_ms = round(seconds * 1000)
    assert milliseconds == expected_ms, f"Expected {expected_ms}, got {milliseconds}"
    
    # 验证反向转换的一致性（在合理的精度范围内）
    converted_back = TimestampFormatter.milliseconds_to_seconds(milliseconds)
    assert abs(converted_back - seconds) < 0.001, f"Round-trip conversion error too large: {seconds} -> {milliseconds} -> {converted_back}"


@given(milliseconds=st.integers(min_value=0, max_value=86400000))
def test_milliseconds_to_seconds_conversion_property(milliseconds: int):
    """
    属性: 对于任何存储到数据库的 Temporal_Segment，其 start_time 和 end_time 字段
    应该是以毫秒为单位的整数，且准确反映视频时间线
    
    验证: 需求 1.4, 5.1
    """
    seconds = TimestampFormatter.milliseconds_to_seconds(milliseconds)
    
    # 验证转换结果是浮点数
    assert isinstance(seconds, float), f"Expected float, got {type(seconds)}"
    
    # 验证转换的正确性
    expected_seconds = milliseconds / 1000.0
    assert abs(seconds - expected_seconds) < 0.0001, f"Expected {expected_seconds}, got {seconds}"
    
    # 验证反向转换的一致性
    converted_back = TimestampFormatter.seconds_to_milliseconds(seconds)
    assert converted_back == milliseconds, f"Round-trip conversion failed: {milliseconds} -> {seconds} -> {converted_back}"


@given(
    milliseconds=st.integers(min_value=0, max_value=86400000)
)
def test_timestamp_unit_consistency_property(milliseconds: int):
    """
    属性: 时间戳单位转换应该保持一致性，毫秒 -> 秒 -> 毫秒应该返回原值
    
    验证: 需求 1.4, 5.1, 5.2
    """
    # 毫秒 -> 秒
    seconds = TimestampFormatter.milliseconds_to_seconds(milliseconds)
    
    # 秒 -> 毫秒
    converted_back = TimestampFormatter.seconds_to_milliseconds(seconds)
    
    # 验证往返转换保持一致
    assert converted_back == milliseconds, f"Round-trip conversion failed: {milliseconds} -> {seconds} -> {converted_back}"
